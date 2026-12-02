#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small-network experiment (pre-registered 2026-11-06) for REVEAL-US Sec. 3.4 and Sec. 4.2.

Implements ../设计_小网络NTK实验.md:
  * the latent-feature generator of Hermann, Mobahi, Fel & Mozer (ICLR 2024, arXiv 2310.16228, Sec. 3, App. C):
    z | y ~ N((y mu_s, y mu_c), [[1, s], [s, 1]]), s = 0.6, mu_i = sqrt(2) erfinv(2 rho_i - 1), rho_c = 0.9;
    amplification alpha_s = r alpha_c, alpha_c = 0.1 (App. C.3), x = e'_s + e'_c with no input normalisation
    (pre-run amendment 11-06 pm; --input-scale unit restores the old E||x||^2 = 1 normalisation); nesting eta_c
    random tanh layers; d = 100; design changes (marked ※ in the design): orthonormalised directions, nesting layers
    normalised to unit per-coordinate pre-activation RMS, c_eta restoring the amplitude;
  * reliance on the 30 x 30 probe grid, rel = (|sum yhat sgn z_s| - |sum yhat sgn z_c|) / n, yhat in {-1, +1};
    shortcut bias = rel(model) - rel(LDA), LDA = sklearn lsqr (embedded inputs if eta_c = 0, latents otherwise);
  * models L_inf (converged least squares / unpenalised logistic regression), L (2-layer linear, width 4096),
    W (2-layer ReLU, width 4096), W_RF (W with the first layer frozen), D (8 hidden layers x 128, ReLU);
    SGD, batch 64, lr 0.01, 100 epochs, Glorot normal, zero biases, MSE on y in {-1,+1} (Hermann Sec. 3; --targets
    01 restores the old 0/1 targets) or cross-entropy (logistic loss of y in {-1,+1}); a run whose output becomes
    non-finite is recorded as diverged (NaN metrics), not as a crash;
  * Q2: the NTK sign prediction S = sign((a_s^2 mu_s^2 - a_c^2 mu_c^2)(a_s - a_c)) (Hermann Eq. 7) and kernel
    predictors K1 (empirical NTK of W at init, same budget), K2 (K1 converged), K3 (Eq. 3 arc-cosine kernel,
    converged), K4 (linear kernel Eq. 2, converged);
  * Q3: cross-entropy + the conditional image-evidence necessity hinge of method_model.tex (eq:hinge),
    L = L_CE + w * mean_i pi_i [m - (sg[l(y_i | x_i+)] - l(y_i | x_i-))]_+,  l(y | x) = log sigmoid(y f(x)),
    x_i- keeps the record e'_s of case i and takes the image evidence of donor j; donors:
    (a) SM/CCL: same training-set quintile of z_s and y_j != y_i; (b) random; (b') random, y_j != y_i;
    (c) same quintile, any label; single- and dual-carrier inputs (dual: the image also carries a noisy pixel size).

Everything random is drawn from numpy generators seeded by (BASE_SEED, repeat, stream), so repeat k shares data,
directions, nesting matrices, initialisation, batch order and hinge draws across cells, models, losses and arms
(all comparisons paired), and runs are identical on CPU and CUDA up to float arithmetic.

Run `python ntk_shortcut.py --help`; README.md describes outputs and runtimes.  Deviations from the design text are
listed in DEVIATIONS below (also copied into summary.json).
"""
import os

# Threads must be fixed before numpy / torch are imported (spawned workers re-import this module).
_THREADS = os.environ.get("NTK_THREADS", "1")
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _THREADS
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import erfinv, expit
from scipy.stats import special_ortho_group
from scipy.stats import t as student_t
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# numpy 2.x with Apple Accelerate raises spurious floating-point warnings in matmul/det; finiteness is asserted
# explicitly on every output instead.
warnings.filterwarnings("ignore", message=r".*encountered in (matmul|det|dot|vecdot|slogdet)",
                        category=RuntimeWarning)

# ----------------------------------------------------------------------------------------------------------------
# Constants (design Sec. 2-4)
# ----------------------------------------------------------------------------------------------------------------
BASE_SEED = 20261106
D_IN = 100
SIGMA_SC = 0.6
RHO_C = 0.9
N_TRAIN, N_VAL, N_TEST = 3200, 1000, 10000
N_SIDE = 30
BATCH = 64
LR = 0.01
EPOCHS_DEFAULT = 100
RECORD_EPOCHS = (1, 3, 10, 30, 100)
WIDE = 4096
DEEP_LAYERS, DEEP_WIDTH = 8, 128
SIGMA_P = 0.3                 # noise of the pixel size in the dual-carrier input
P_NEG = 0.5                   # probability that a training case draws a negative (as deployed)
M_MAIN, W_MAIN = 0.30, 1.0    # main hinge setting
M_SENS, W_SENS = 0.10, 1.0    # sensitivity setting (deployed values)
RIDGE_REL = 1e-3              # "converged" kernel solutions: ridge 1e-3 x mean diagonal
N_BOOT = 2000
ACT_MIN = 0.05                # hinge activation below this over the whole run: "conclusion unreadable"

GRIDS = {
    "full": dict(rho=(0.65, 0.70, 0.75, 0.80, 0.85, 0.90), r=(1, 2, 4, 8, 16, 32, 64, 128), eta=(0, 2), runs=10),
    # smoke: every code path, 12 cells, 2 repeats; H0/H2 reduce to the 0.85/64 cells, Q2 to 4 cells.
    "smoke": dict(rho=(0.70, 0.85), r=(1, 4, 64), eta=(0, 2), runs=2),
}
H_RHO, H_R = (0.80, 0.85), (32, 64, 128)

STREAMS = dict(data=1, embed=2, init_wide=3, init_deep=4, batch=5, hinge=6, test=7, boot=99)

# Pre-run amendment (11-06 pm, design "运行前修订"): follow Hermann et al. for label coding and input scaling.
# Read from the environment so that spawned worker processes see the values main() set; main() sets them from the
# command line (--targets, --input-scale, --alpha-c).  Legacy (pre-amendment smoke): --targets 01 --input-scale unit.
TARGETS = os.environ.get("NTK_TARGETS", "pm1")             # pm1: MSE target y in {-1,+1}; 01: (y + 1) / 2
INPUT_SCALE = os.environ.get("NTK_INPUT_SCALE", "paper")   # paper: x = e'_s + e'_c; unit: x / nu, E||x||^2 = 1
ALPHA_C = float(os.environ.get("NTK_ALPHA_C", "0.1"))       # absolute core amplitude (paper); alpha_s = r alpha_c


def mse_target(y):
    """MSE regression target for labels y in {-1,+1} (numpy array or torch tensor)."""
    return y if TARGETS == "pm1" else (y + 1.0) / 2.0

# Single-carrier hinge arms: main setting for (a), (b), (b'), (c); sensitivity setting for (a), (b).
SINGLE_ARMS = [("a", M_MAIN, W_MAIN), ("b", M_MAIN, W_MAIN), ("bp", M_MAIN, W_MAIN), ("c", M_MAIN, W_MAIN),
               ("a", M_SENS, W_SENS), ("b", M_SENS, W_SENS)]
DUAL_ARMS = [("none", 0.0, 0.0), ("a", M_MAIN, W_MAIN), ("bp", M_MAIN, W_MAIN), ("b", M_MAIN, W_MAIN)]

DEVIATIONS = [
    "K1 time budget: the design writes the flow df/dt = -(2/n) Theta (f - t) with total time 2 x 0.01 x 5000, "
    "which counts the factor 2 of the MSE gradient twice. Implemented: exponent (2 * lr * K / n) * Theta with "
    "K = 5000 SGD steps (= full-batch gradient flow of the same budget), i.e. f_T = t + exp(-(2 lr K / n) Theta)"
    "(f_0 - t) on the training points.",
    "Sensitivity setting (m = 0.1, w = 1) is run for arms (a) and (b) only; this is what the design's count "
    "'10 arms (6 single-carrier, 4 dual-carrier)' implies (4 main arms + 2 sensitivity arms).",
    "Donors exclude the case itself (j != i) in arms (b) and (c); in (a) and (b') this holds by the label "
    "condition. A case whose pool is empty contributes 0, as designed.",
    "alpha_V of the nested core channel (eta_c = 2) is read from the full 100-d channel e'_c (whitened onto its "
    "training span before the unpenalised Newton fit); the projection onto w_c named in the design applies to "
    "eta_c = 0 only, where the channel is one-dimensional.",
    "Glorot normal is the untruncated normal with std sqrt(2 / (fan_in + fan_out)) (torch xavier_normal_), not "
    "Keras' truncated variant; weights are drawn with numpy so CPU and CUDA runs start identically.",
    "L_inf (measurement check) rows are written to runs.csv with model 'Linf' and epoch -1.",
    "Figures A-D of design Sec. 6 are not produced by this script (CSV + JSON only).",
    "Added secondary kernel K1x2 (not pre-registered): K1 with twice the budget, i.e. the design text read "
    "literally; in a pre-smoke check it matched the trained W's probe decisions better than K1 in intermediate "
    "cells (0.85/8: 0.958 vs 0.937; 0.75/16: 0.968 vs 0.917), i.e. W trains faster than its initial NTK "
    "predicts. K1 (same budget) stays the pre-registered predictor.",
    "Decision threshold for every model (networks, L_inf, kernels) is the midpoint of the two training-class mean "
    "outputs, as designed; for logistic outputs it is applied to the logit.",
    # Added in the independent review (2026-11-06, see REVIEW.md); none of these changes runs/kernels/alphaV.csv.
    "Review addition (secondary, not pre-registered): summary_Q2.csv also reports dbias = bias(rho, r) - bias(rho, 1), "
    "paired by repeat, with its t interval and sign agreement with S_NTK. Reason: the ReLU predictors (W, W_RF, "
    "K1-K3) already show a positive bias at r = 1, where S_NTK = 0, so sign(bias) alone cannot separate an "
    "availability effect from an r-independent offset. The pre-registered Q2 verdict is unchanged.",
    "Review addition (secondary): summary_Q1.csv also reports the mean reliance and the i.i.d. accuracy beside every "
    "bias, because the bias contrast is asymmetric: with LDA reliance -0.67 a constant or random classifier already "
    "scores bias ~ +0.67 > 0.2.",
    "Review guard: when the L_inf measurement check fails, every verdict is prefixed 'UNREADABLE' (design Sec. 3: "
    "'不过则全部结果不读'); a resumed --out folder must use the same device type (cpu / cuda / mps), because "
    "CPU and GPU SGD trajectories are not bit-identical.",
    "Review deviation (measurement check scope, fixed before the full grid): the CE half of the L_inf check "
    "(|bias| < 0.05) is gated on rho_s < rho_c cells only. At rho_s = rho_c = 0.9 (mu_s = mu_c, equal probe ranges) "
    "the Bayes boundary z_s + z_c = 0 passes exactly through the 30 anti-diagonal probes, whose decisions are then "
    "set by numerical tilt: over the full eta_c = 0 grid x 10 repeats the converged logistic fit gives max |bias| "
    "0.12 at rho_s = 0.90 (|bias| >= 0.05 in 4 of 10 repeats) and <= 0.04 at every rho_s <= 0.85. Applied "
    "literally, the pre-registered gate would declare the whole full grid unreadable for a reason unrelated to the "
    "measurement chain (least squares = LDA exactly, 0.000, in every cell). The literal all-cell value is still "
    "reported (Linf_check.ce_literal_all_cells). Every bias at rho_s = 0.90 carries this +-0.1 knife-edge noise.",
    "Pre-run amendment (11-06 pm, design 运行前修订, follows Hermann et al.): MSE targets are the class labels "
    "y in {-1,+1} (Sec. 3, 'class label y in {-1,+1}') instead of 0/1; cross-entropy is unchanged (BCE-with-logits "
    "on (y+1)/2 is the logistic loss softplus(-y f) of the +-1 labels). L_inf least squares and kernels K1-K4 use "
    "the same coding as W. Note: the NTK sensitivity analysis of Sec. 6.1 (Thms 3-4, Eq. 7) is derived with 0/1 "
    "regression targets; Q2 compares +-1-trained networks with Eq. (7), which carries this gap. --targets 01 "
    "restores the old coding.",
    "Pre-run amendment (11-06 pm): no input normalisation. x = e'_s + e'_c with e'_i = alpha_i w_i z_i (Sec. 3), "
    "alpha_c = 0.1 and alpha_s = r alpha_c. The paper states only the ratio for the vector experiments (Sec. 4: "
    "'only the relative amplification of features matters'); 0.1 is the only absolute amplitude it gives for them "
    "(App. C.3, nesting: alpha_s = alpha_c = 0.1). --input-scale unit restores E||x||^2 = 1; --alpha-c changes 0.1.",
    "Pre-run amendment (11-06 pm): a training run whose loss or outputs become non-finite is recorded with "
    "diverged = 1 and NaN reliance / bias / accuracy for every remaining record epoch, instead of aborting the "
    "grid; summaries drop NaN biases (t intervals over the remaining repeats; pooled values over repeats with all "
    "cells finite) and report divergence counts per model x loss x cell (summary.json 'divergence'). Without "
    "normalisation, plain SGD at lr 0.01 is unstable for the 2-layer width-4096 nets (L, W, W_RF) under MSE at "
    "large r (stability edge lr * 2 * lambda_max(NTK Gram) / B < 2).",
    "Paper-unspecified training details kept as before: SGD without momentum, weight decay or schedule (App. C.3 "
    "says only 'SGD optimizer'); untruncated Glorot normal; decision threshold = midpoint of the two training-class "
    "mean outputs (pre-registered; with +-1 targets it differs from sign(f) by <= 0.05 in bias in the pre-run probe)."
]

# ----------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------


def rng_for(rep, stream):
    return np.random.default_rng([BASE_SEED, int(rep), STREAMS[stream]])


def mu_of(rho):
    return math.sqrt(2.0) * float(erfinv(2.0 * rho - 1.0))


def reliance(dec, zs, zc):
    """Design Sec. 2: (|sum yhat sgn z_s| - |sum yhat sgn z_c|) / n with yhat in {-1, +1}."""
    n = len(dec)
    return (abs(float(np.sum(dec * np.sign(zs)))) - abs(float(np.sum(dec * np.sign(zc))))) / n


def tci(x, level=0.95):
    """Mean and two-sided t interval over repeats."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    m = float(np.mean(x))
    if n < 2:
        return m, float("nan"), float("nan"), n
    h = float(student_t.ppf(0.5 + level / 2, n - 1) * np.std(x, ddof=1) / math.sqrt(n))
    return m, m - h, m + h, n


def lemmaA1_info(mu, nodes=256):
    """Lemma A1 (app_proofs_problem.tex): I(z;y) = log 2 - E_{w ~ N(mu,1)} log(1 + exp(-2 mu w)), balanced y."""
    x, wts = np.polynomial.hermite_e.hermegauss(nodes)
    w = mu + x
    return float(np.log(2.0) - np.sum(wts * np.logaddexp(0.0, -2.0 * mu * w)) / math.sqrt(2.0 * math.pi))


def dec_hex(dec):
    return np.packbits((np.asarray(dec) > 0).astype(np.uint8)).tobytes().hex()


def hex_dec(h, n=N_SIDE * N_SIDE):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:n]
    return np.where(bits > 0, 1.0, -1.0)


@dataclass(frozen=True)
class Cell:
    rho_s: float
    r: int
    eta_c: int

    @property
    def key(self):
        return f"{self.rho_s:.2f}/{self.r}/{self.eta_c}"


def cells_of(grid):
    g = GRIDS[grid]
    return [Cell(round(rho, 2), int(r), int(eta)) for eta in g["eta"] for rho in g["rho"] for r in g["r"]]


def in_H(cell):
    return round(cell.rho_s, 2) in H_RHO and cell.r in H_R


def in_Q2(cell):
    return cell.eta_c == 0 and cell.r >= 2


def s_ntk(cell):
    """Hermann Eq. (7) with a_s / a_c = r: sign((r^2 mu_s^2 - mu_c^2)(r - 1))."""
    ms, mc = mu_of(cell.rho_s), mu_of(RHO_C)
    return int(np.sign((cell.r ** 2 * ms ** 2 - mc ** 2) * (cell.r - 1)))


# ----------------------------------------------------------------------------------------------------------------
# Data generator
# ----------------------------------------------------------------------------------------------------------------


def sample_latent(rng, n, mu_s, mu_c):
    """Balanced classes; latent noise is shared across cells of one repeat (only mu_s changes with rho_s)."""
    y = rng.permutation(np.repeat(np.array([1.0, -1.0]), n // 2))
    e = rng.standard_normal((n, 3))
    zs = y * mu_s + e[:, 0]
    zc = y * mu_c + SIGMA_SC * e[:, 0] + math.sqrt(1.0 - SIGMA_SC ** 2) * e[:, 1]
    zp = zs + SIGMA_P * e[:, 2]           # pixel size (used only by the dual-carrier input)
    return dict(y=y, zs=zs, zc=zc, zp=zp)


class Embedding:
    """e'_s = alpha_s w_s z_s;  e'_c = alpha_c c_eta N_eta(w_c z_c);  e'_p = alpha_c w_p z_p (dual only)."""

    def __init__(self, rep, eta_c, alpha_s, alpha_c, dual, zc_train):
        rng = rng_for(rep, "embed")
        q, _ = np.linalg.qr(rng.standard_normal((D_IN, 3)))      # ※ orthonormal directions
        self.w_s, self.w_c, self.w_p = q[:, 0].copy(), q[:, 1].copy(), q[:, 2].copy()
        self.Qs = [special_ortho_group.rvs(D_IN, random_state=rng) for _ in range(eta_c)]
        self.alpha_s, self.alpha_c, self.dual = float(alpha_s), float(alpha_c), bool(dual)
        self.s = []
        v = np.outer(zc_train, self.w_c)
        for Ql in self.Qs:                                         # ※ unit per-coordinate pre-activation RMS
            pre = v @ Ql.T
            s_l = math.sqrt(float(np.mean(pre ** 2)))
            self.s.append(s_l)
            v = np.tanh(pre / s_l)
        # ※ c_eta restores E||e'_c||^2 = alpha_c^2 E z_c^2 (training set); 1 when eta_c = 0
        self.c_eta = (math.sqrt(float(np.mean(zc_train ** 2)) / float(np.mean(np.sum(v ** 2, 1))))
                      if eta_c > 0 else 1.0)

    def nest(self, zc):
        v = np.outer(zc, self.w_c)
        for Ql, s_l in zip(self.Qs, self.s):
            v = np.tanh((v @ Ql.T) / s_l)
        return v

    def parts(self, zs, zc, zp):
        Es = self.alpha_s * np.outer(zs, self.w_s)
        Ec = self.alpha_c * self.c_eta * self.nest(zc)
        Ep = self.alpha_c * np.outer(zp, self.w_p) if self.dual else np.zeros_like(Es)
        return Es, Ec, Ep


def rel_lda_population(mu_s, mu_c, pzs, pzc):
    """Reliance of the population Bayes classifier (equal priors, shared covariance) on the probe grid."""
    S = np.array([[1.0, SIGMA_SC], [SIGMA_SC, 1.0]])
    beta = np.linalg.solve(S, np.array([mu_s, mu_c]))
    dec = np.where(beta[0] * pzs + beta[1] * pzc > 0, 1.0, -1.0)
    return reliance(dec, pzs, pzc)


class World:
    """Everything one (cell, repeat, carrier) needs: data, embedding, probes, LDA reference, size quintiles."""

    def __init__(self, cell, rep, carrier):
        self.cell, self.rep, self.carrier = cell, rep, carrier
        self.mu_s, self.mu_c = mu_of(cell.rho_s), mu_of(RHO_C)
        rng = rng_for(rep, "data")
        self.tr = sample_latent(rng, N_TRAIN, self.mu_s, self.mu_c)
        self.va = sample_latent(rng, N_VAL, self.mu_s, self.mu_c)
        self.te = sample_latent(rng_for(rep, "test"), N_TEST, self.mu_s, self.mu_c)
        gs = np.linspace(-3 * self.mu_s, 3 * self.mu_s, N_SIDE)    # 30 points, 0 excluded
        gc = np.linspace(-3 * self.mu_c, 3 * self.mu_c, N_SIDE)
        PS, PC = np.meshgrid(gs, gc, indexing="ij")
        self.pzs, self.pzc = PS.ravel(), PC.ravel()
        self.emb = Embedding(rep, cell.eta_c, alpha_s=cell.r, alpha_c=1.0, dual=(carrier == "dual"),
                             zc_train=self.tr["zc"])
        Es, Ec, Ep = self.emb.parts(self.tr["zs"], self.tr["zc"], self.tr["zp"])
        if INPUT_SCALE == "unit":   # legacy ※: E||x||^2 = 1 on the training set
            self.nu = math.sqrt(float(np.mean(np.sum((Es + Ec + Ep) ** 2, 1))))
        else:                       # Hermann Sec. 3: x = e'_s + e'_c, alpha_c = ALPHA_C, alpha_s = r ALPHA_C
            self.nu = 1.0 / ALPHA_C
        inv = 1.0 / self.nu
        self.a_s, self.a_c = cell.r * inv, 1.0 * inv
        self.Es_tr = Es * inv
        self.Ecp_tr = (Ec + Ep) * inv          # image evidence (morphology [+ pixel size]); swapped by negatives
        self.X_tr = self.Es_tr + self.Ecp_tr

        def emb_x(zs, zc, zp):
            a, b, c = self.emb.parts(zs, zc, zp)
            return (a + b + c) * inv

        self.X_va = emb_x(self.va["zs"], self.va["zc"], self.va["zp"])
        self.X_te = emb_x(self.te["zs"], self.te["zc"], self.te["zp"])
        self.X_pr = emb_x(self.pzs, self.pzc, self.pzs)            # probes: z_p = z_s
        self.conflict = np.sign(self.te["zs"]) != np.sign(self.te["zc"])
        # optimal classifier (App. C.2): embedded inputs if eta_c = 0 (single carrier), latent features otherwise
        if cell.eta_c == 0 and carrier == "single":
            lda = LinearDiscriminantAnalysis(solver="lsqr").fit(self.X_tr, self.tr["y"])
            self.lda_dec = lda.predict(self.X_pr).astype(float)
        else:
            Z = np.column_stack([self.tr["zs"], self.tr["zc"]])
            lda = LinearDiscriminantAnalysis(solver="lsqr").fit(Z, self.tr["y"])
            self.lda_dec = lda.predict(np.column_stack([self.pzs, self.pzc])).astype(float)
        self.rel_lda = reliance(self.lda_dec, self.pzs, self.pzc)
        self.rel_lda_pop = rel_lda_population(self.mu_s, self.mu_c, self.pzs, self.pzc)
        qcut = np.quantile(self.tr["zs"], [0.2, 0.4, 0.6, 0.8])     # training-set quintiles of the recorded size
        self.quint = np.searchsorted(qcut, self.tr["zs"], side="right")
        for arr in (self.X_tr, self.X_va, self.X_te, self.X_pr):
            assert np.all(np.isfinite(arr))

    def metrics(self, f_tr, f_pr, f_va=None, f_te=None):
        """Threshold = midpoint of the two training-class mean outputs (design Sec. 2)."""
        y = self.tr["y"]
        thr = 0.5 * (float(np.mean(f_tr[y > 0])) + float(np.mean(f_tr[y < 0])))
        dec = np.where(f_pr > thr, 1.0, -1.0)
        rel = reliance(dec, self.pzs, self.pzc)
        out = dict(rel=rel, rel_lda=self.rel_lda, rel_lda_pop=self.rel_lda_pop, bias=rel - self.rel_lda,
                   agree_lda=float(np.mean(dec == self.lda_dec)), thr=thr, a_s=self.a_s, a_c=self.a_c)
        if f_va is not None:
            out["acc_val"] = float(np.mean(np.where(f_va > thr, 1.0, -1.0) == self.va["y"]))
        if f_te is not None:
            d_te = np.where(f_te > thr, 1.0, -1.0)
            ok = d_te == self.te["y"]
            out["acc_id"] = float(np.mean(ok))
            out["acc_conflict"] = float(np.mean(ok[self.conflict]))
        return out, dec


# ----------------------------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------------------------


def glorot(rng, fan_out, fan_in):
    return rng.standard_normal((fan_out, fan_in)) * math.sqrt(2.0 / (fan_in + fan_out))


def wide_init(rep):
    rng = rng_for(rep, "init_wide")          # shared by L, W and W_RF of the same repeat
    U = glorot(rng, WIDE, D_IN)
    v = glorot(rng, 1, WIDE)
    return U, v


class WideNet(nn.Module):
    def __init__(self, rep, relu=True, freeze_first=False):
        super().__init__()
        U, v = wide_init(rep)
        self.l1 = nn.Linear(D_IN, WIDE, bias=False)
        self.l2 = nn.Linear(WIDE, 1, bias=False)
        with torch.no_grad():
            self.l1.weight.copy_(torch.from_numpy(U).float())
            self.l2.weight.copy_(torch.from_numpy(v).float())
        self.relu = relu
        if freeze_first:
            self.l1.weight.requires_grad_(False)

    def forward(self, x):
        h = self.l1(x)
        if self.relu:
            h = torch.relu(h)
        return self.l2(h).squeeze(-1)


class DeepNet(nn.Module):
    def __init__(self, rep):
        super().__init__()
        rng = rng_for(rep, "init_deep")
        dims = [D_IN] + [DEEP_WIDTH] * DEEP_LAYERS + [1]
        self.layers = nn.ModuleList()
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1], bias=True)
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(glorot(rng, dims[i + 1], dims[i])).float())
                lin.bias.zero_()
            self.layers.append(lin)

    def forward(self, x):
        for lin in self.layers[:-1]:
            x = torch.relu(lin(x))
        return self.layers[-1](x).squeeze(-1)


def make_model(kind, rep):
    if kind == "W":
        return WideNet(rep, relu=True)
    if kind == "L":
        return WideNet(rep, relu=False)
    if kind == "WRF":
        return WideNet(rep, relu=True, freeze_first=True)
    if kind == "D":
        return DeepNet(rep)
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------------------------------
# Negative (donor) sampling
# ----------------------------------------------------------------------------------------------------------------


class DonorSampler:
    """Uniform donor j from the pool of case i; pools: (a) same quintile & other label, (b) all,
    (b') other label, (c) same quintile.  The case itself is excluded."""

    def __init__(self, arm, y, quint):
        lab = (np.asarray(y) > 0).astype(np.int64)
        q = np.asarray(quint, dtype=np.int64)
        if arm == "a":
            member, pool = q * 2 + lab, q * 2 + (1 - lab)
        elif arm == "b":
            member, pool = np.zeros_like(lab), np.zeros_like(lab)
        elif arm == "bp":
            member, pool = lab, 1 - lab
        elif arm == "c":
            member, pool = q, q
        else:
            raise ValueError(arm)
        keys = np.unique(np.concatenate([member, pool]))
        flat, start, size = [], {}, {}
        off = 0
        for k in keys:
            mem = np.flatnonzero(member == k)
            flat.append(mem)
            start[k], size[k] = off, len(mem)
            off += len(mem)
        self.flat = np.concatenate(flat)
        self.start = np.array([start[k] for k in pool], dtype=np.int64)
        sz = np.array([size[k] for k in pool], dtype=np.int64)
        n = len(lab)
        self.selfpos = np.full(n, -1, dtype=np.int64)
        same = member == pool
        for i in np.flatnonzero(same):
            seg = self.flat[self.start[i]:self.start[i] + sz[i]]
            self.selfpos[i] = int(np.searchsorted(seg, i))
        self.eff = sz - (self.selfpos >= 0)
        self.min_pool = int(self.eff.min())

    def draw(self, pi, u):
        eff = self.eff
        k = np.minimum(np.floor(u * eff).astype(np.int64), np.maximum(eff - 1, 0))
        k = np.where((self.selfpos >= 0) & (k >= self.selfpos), k + 1, k)
        j = self.flat[np.minimum(self.start + k, len(self.flat) - 1)]
        return np.where(pi & (eff > 0), j, -1)


# ----------------------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def predict(model, X, chunk=8192):
    out = [model(X[i:i + chunk]) for i in range(0, X.shape[0], chunk)]
    return torch.cat(out).cpu().double().numpy()


def run_training(task, device, epochs):
    cell, rep, carrier = task["cell"], task["rep"], task["carrier"]
    kind, loss, arm, m, w = task["model"], task["loss"], task["arm"], task["m"], task["w"]
    t0 = time.time()
    world = World(cell, rep, carrier)
    dev = torch.device(device)
    model = make_model(kind, rep).to(dev)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=LR, momentum=0.0)
    f32 = dict(dtype=torch.float32, device=dev)
    X = torch.as_tensor(world.X_tr, **f32)
    yv = torch.as_tensor(world.tr["y"], **f32)
    t01 = (yv + 1.0) / 2.0          # cross-entropy: BCE-with-logits on (y+1)/2 == logistic loss softplus(-y f)
    tm = mse_target(yv)             # MSE target: y in {-1,+1} (default) or 0/1 (legacy)
    Xpr, Xva, Xte = (torch.as_tensor(a, **f32) for a in (world.X_pr, world.X_va, world.X_te))
    hinge = arm != "none"
    on_cpu = dev.type == "cpu"
    if hinge:
        Es = torch.as_tensor(world.Es_tr, **f32)
        Ecp = torch.as_tensor(world.Ecp_tr, **f32)
        sampler = DonorSampler(arm, world.tr["y"], world.quint)
        hrng = rng_for(rep, "hinge")
    brng = rng_for(rep, "batch")
    n = N_TRAIN
    nb = n // BATCH
    total = epochs * nb
    last_start = int(math.ceil(0.9 * total))
    zero = torch.zeros((), dtype=torch.int64, device=dev)       # integer counters (MPS has no float64)
    act_all, draws_all, act_last, draws_last = zero.clone(), zero.clone(), zero.clone(), zero.clone()
    act_step1 = float("nan")
    rows, step = [], 0
    diverged_at = None
    for ep in range(1, epochs + 1):
        perm = torch.as_tensor(brng.permutation(n), device=dev)
        if hinge:
            pi = hrng.random(n) < P_NEG
            u = hrng.random(n)
            donor = torch.as_tensor(sampler.draw(pi, u), device=dev)
        model.train()
        for b in range(nb):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            f = model(X[idx])
            if loss == "mse":
                L = torch.mean((f - tm[idx]) ** 2)
            else:
                L = F.binary_cross_entropy_with_logits(f, t01[idx])
            if hinge:
                jb = donor[idx]
                mask = jb >= 0
                if on_cpu:
                    im, jm = idx[mask], jb[mask]
                    if im.numel() > 0:
                        yb = yv[im]
                        fneg = model(Es[im] + Ecp[jm])
                        lpos = -F.softplus(-yb * f[mask].detach())       # sg[l(y | own evidence)]
                        lneg = -F.softplus(-yb * fneg)                   # l(y | donor's evidence, same record)
                        h = torch.relu(m - (lpos - lneg))
                        L = L + w * h.sum() / BATCH
                        na, nd = (h > 0).sum(), int(im.numel())
                    else:
                        na, nd = zero, 0
                else:   # GPU: fixed shapes, no host sync inside the step
                    jc = jb.clamp(min=0)
                    yb = yv[idx]
                    fneg = model(Es[idx] + Ecp[jc])
                    lpos = -F.softplus(-yb * f.detach())
                    lneg = -F.softplus(-yb * fneg)
                    mk = mask.to(f.dtype)
                    h = torch.relu(m - (lpos - lneg)) * mk
                    L = L + w * h.sum() / BATCH
                    na, nd = (h > 0).sum(), mask.sum()
                act_all = act_all + na
                draws_all = draws_all + nd
                if step >= last_start:
                    act_last = act_last + na
                    draws_last = draws_last + nd
                if step == 0:
                    act_step1 = float(na) / max(float(nd), 1.0)
            opt.zero_grad(set_to_none=True)
            L.backward()
            opt.step()
            step += 1
        if not bool(torch.isfinite(L).item()):      # one host sync per epoch; SGD has diverged
            diverged_at = ep
        if ep in RECORD_EPOCHS or ep == epochs or diverged_at is not None:
            model.eval()
            f_tr, f_pr, f_va, f_te = (predict(model, A) for A in (X, Xpr, Xva, Xte))
            if diverged_at is not None or not (np.all(np.isfinite(f_tr)) and np.all(np.isfinite(f_pr))):
                # Divergence is a result, not a crash: one row per remaining record epoch, NaN metrics, diverged=1.
                diverged_at = diverged_at or ep
                nanm = dict(rel=float("nan"), rel_lda=world.rel_lda, rel_lda_pop=world.rel_lda_pop,
                            bias=float("nan"), agree_lda=float("nan"), acc_val=float("nan"), acc_id=float("nan"),
                            acc_conflict=float("nan"), thr=float("nan"), a_s=world.a_s, a_c=world.a_c)
                for e2 in [e for e in RECORD_EPOCHS if e >= ep and e <= epochs] + ([epochs] if epochs not in
                                                                                  RECORD_EPOCHS else []):
                    rows.append(dict(epoch=e2, diverged=1, diverged_epoch=diverged_at, **nanm,
                                     **({"secs": time.time() - t0} if e2 == epochs else {})))
                break
            met, dec = world.metrics(f_tr, f_pr, f_va, f_te)
            row = dict(epoch=ep, diverged=0, **met)
            if hinge:
                da = float(draws_all)
                row.update(hinge_draws=da, hinge_act_all=float(act_all) / da if da > 0 else float("nan"),
                           hinge_act_step1=act_step1)
                if ep == epochs:
                    dl = float(draws_last)
                    row["hinge_act_last10"] = float(act_last) / dl if dl > 0 else float("nan")
                    row["hinge_min_pool"] = sampler.min_pool
            if ep == epochs:
                row["dec_hex"] = dec_hex(dec)
                row["secs"] = time.time() - t0
            rows.append(row)
    base = task_meta(task)
    return {"runs": [dict(base, **r) for r in rows]}


# ----------------------------------------------------------------------------------------------------------------
# Converged linear fits (L_inf) and alpha_V
# ----------------------------------------------------------------------------------------------------------------


def _nll(A, t, beta):
    z = A @ beta
    return float(np.mean(np.logaddexp(0.0, z) - t * z))


def newton_logistic(Xf, t, tol=1e-8, max_iter=200):
    """Unpenalised logistic regression with intercept, Newton + backtracking, to gradient norm < tol."""
    A = np.column_stack([Xf, np.ones(len(Xf))])
    beta = np.zeros(A.shape[1])
    n = len(t)
    gn = float("inf")
    for it in range(max_iter):
        p = expit(A @ beta)
        g = A.T @ (p - t) / n
        gn = float(np.linalg.norm(g))
        if gn < tol:
            return beta, True, it, gn
        H = (A * (p * (1 - p))[:, None]).T @ A / n
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        f0, s = _nll(A, t, beta), 1.0
        while s > 1e-12:
            cand = beta - s * step
            if _nll(A, t, cand) <= f0 - 1e-4 * s * float(g @ step):
                break
            s *= 0.5
        beta = cand
    return beta, False, max_iter, gn


def logistic_out(beta, Xf):
    return np.column_stack([Xf, np.ones(len(Xf))]) @ beta


def whiten_fit(F_tr, rel_tol=1e-12):
    mu = F_tr.mean(0)
    C = np.cov((F_tr - mu).T).reshape(F_tr.shape[1], F_tr.shape[1])
    ev, V = np.linalg.eigh(C)
    keep = ev > rel_tol * max(float(ev.max()), 1e-300)
    T = V[:, keep] / np.sqrt(ev[keep])
    return lambda Fx: (Fx - mu) @ T


def usable_info(F_tr, t_tr, F_te, t_te):
    """I_V(W -> Y) = H_V(Y) - H_V(Y | W), V = logistic with intercept, no penalty; fit on train, read on test."""
    wf = whiten_fit(F_tr)
    beta, ok, it, gn = newton_logistic(wf(F_tr), t_tr)
    z = logistic_out(beta, wf(F_te))
    nll = float(np.mean(np.logaddexp(0.0, z) - t_te * z))
    p0 = float(np.mean(t_tr))
    nll0 = float(np.mean(-(t_te * math.log(p0) + (1 - t_te) * math.log(1 - p0))))
    return nll0 - nll, ok, gn


def run_aux(task):
    """L_inf measurement check (eta_c = 0) and alpha_V of both channels (all cells)."""
    cell, rep = task["cell"], task["rep"]
    t0 = time.time()
    world = World(cell, rep, "single")
    y, t = world.tr["y"], (world.tr["y"] + 1) / 2
    base = task_meta(task)
    out = {"runs": [], "alphaV": []}
    if cell.eta_c == 0:
        # L_inf (MSE): least squares with intercept, minimum norm, on the same target coding as the networks
        A = np.column_stack([world.X_tr, np.ones(N_TRAIN)])
        coef = np.linalg.lstsq(A, mse_target(y), rcond=None)[0]
        lin = lambda Z: np.column_stack([Z, np.ones(len(Z))]) @ coef
        met, dec = world.metrics(lin(world.X_tr), lin(world.X_pr), lin(world.X_va), lin(world.X_te))
        out["runs"].append(dict(base, model="Linf", loss="mse", epoch=-1, dec_hex=dec_hex(dec), **met))
        # L_inf (CE): unpenalised logistic regression on the projection onto span(w_s, w_c)
        B = np.column_stack([world.emb.w_s, world.emb.w_c])
        beta, ok, it, gn = newton_logistic(world.X_tr @ B, t)
        lo = lambda Z: logistic_out(beta, Z @ B)
        met, dec = world.metrics(lo(world.X_tr), lo(world.X_pr), lo(world.X_va), lo(world.X_te))
        out["runs"].append(dict(base, model="Linf", loss="ce", epoch=-1, dec_hex=dec_hex(dec),
                                newton_ok=int(ok), newton_gradnorm=gn, **met))
    # alpha_V (Definition 3): channel s = e'_s, channel c = e'_c, each alone
    inv = 1.0 / world.nu
    tt = (world.te["y"] + 1) / 2
    Es_tr, Ec_tr, _ = world.emb.parts(world.tr["zs"], world.tr["zc"], world.tr["zp"])
    Es_te, Ec_te, _ = world.emb.parts(world.te["zs"], world.te["zc"], world.te["zp"])
    s_tr, s_te = (Es_tr * inv) @ world.emb.w_s[:, None], (Es_te * inv) @ world.emb.w_s[:, None]
    if cell.eta_c == 0:
        c_tr, c_te = (Ec_tr * inv) @ world.emb.w_c[:, None], (Ec_te * inv) @ world.emb.w_c[:, None]
    else:
        c_tr, c_te = Ec_tr * inv, Ec_te * inv
    IVs, oks, gns = usable_info(s_tr, t, s_te, tt)
    IVc, okc, gnc = usable_info(c_tr, t, c_te, tt)
    Is, Ic = lemmaA1_info(world.mu_s), lemmaA1_info(world.mu_c)
    out["alphaV"].append(dict(cell=cell.key, rho_s=cell.rho_s, r=cell.r, eta_c=cell.eta_c, rep=rep,
                              nu=world.nu, a_s=world.a_s, a_c=world.a_c, I_s=Is, I_c=Ic, IV_s=IVs, IV_c=IVc,
                              alphaV_s=IVs / Is, alphaV_c=IVc / Ic, newton_ok_s=int(oks), newton_ok_c=int(okc),
                              secs=time.time() - t0))
    _ = y
    return out


# ----------------------------------------------------------------------------------------------------------------
# Kernel predictors K1-K4 (Q2; eta_c = 0, MSE)
# ----------------------------------------------------------------------------------------------------------------


def arccos1(A, B):
    """Hermann Eq. (3): ||x1|| ||x2|| h(<x1/|x1|, x2/|x2|>), h(u) = (u (pi - arccos u) + sqrt(1 - u^2)) / pi."""
    na, nb = np.linalg.norm(A, axis=1), np.linalg.norm(B, axis=1)
    nn_ = np.outer(na, nb)
    u = np.clip((A @ B.T) / np.maximum(nn_, 1e-300), -1.0, 1.0)
    return nn_ * (u * (np.pi - np.arccos(u)) + np.sqrt(1.0 - u ** 2)) / np.pi


def run_kernels(task, epochs):
    cell, rep = task["cell"], task["rep"]
    t0 = time.time()
    world = World(cell, rep, "single")
    X, P = world.X_tr, world.X_pr
    t = mse_target(world.tr["y"])      # K1-K4 predict W (MSE): same target coding as W
    n = len(t)
    U, v = wide_init(rep)
    v = v.ravel()
    pre_tr, pre_pr = X @ U.T, P @ U.T
    phi_tr, phi_pr = np.maximum(pre_tr, 0.0), np.maximum(pre_pr, 0.0)
    g_tr, g_pr = (pre_tr > 0).astype(np.float64), (pre_pr > 0).astype(np.float64)
    f0_tr, f0_pr = phi_tr @ v, phi_pr @ v
    gv = g_tr * (v ** 2)
    Th_tt = phi_tr @ phi_tr.T + (X @ X.T) * (gv @ g_tr.T)          # empirical NTK of W at initialisation
    Th_pt = phi_pr @ phi_tr.T + (P @ X.T) * ((g_pr * (v ** 2)) @ g_tr.T)
    Th_tt = 0.5 * (Th_tt + Th_tt.T)
    ev, V = np.linalg.eigh(Th_tt)
    evp = np.clip(ev, 0.0, None)
    proj = V.T @ (t - f0_tr)
    K_steps = epochs * (N_TRAIN // BATCH)
    c = 2.0 * LR * K_steps / n                                      # see DEVIATIONS[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = np.where(evp > 1e-12, -np.expm1(-c * evp) / evp, c)
    outs = {}
    outs["K1"] = (f0_tr + V @ (-np.expm1(-c * evp) * proj), f0_pr + Th_pt @ (V @ (g1 * proj)))
    # secondary (not pre-registered): the design text read literally (factor 2 counted twice) = twice the budget
    c2 = 2.0 * c
    with np.errstate(divide="ignore", invalid="ignore"):
        g2 = np.where(evp > 1e-12, -np.expm1(-c2 * evp) / evp, c2)
    outs["K1x2"] = (f0_tr + V @ (-np.expm1(-c2 * evp) * proj), f0_pr + Th_pt @ (V @ (g2 * proj)))
    lam = RIDGE_REL * float(np.mean(np.diag(Th_tt)))
    outs["K2"] = (f0_tr + V @ (ev / (ev + lam) * proj), f0_pr + Th_pt @ (V @ (proj / (ev + lam))))
    K3 = arccos1(X, X)
    lam3 = RIDGE_REL * float(np.mean(np.diag(K3)))
    alpha3 = np.linalg.solve(K3 + lam3 * np.eye(n), t)
    outs["K3"] = (K3 @ alpha3, arccos1(P, X) @ alpha3)
    lam4 = RIDGE_REL * float(np.mean(np.sum(X ** 2, 1)))
    beta4 = np.linalg.solve(X.T @ X + lam4 * np.eye(X.shape[1]), X.T @ t)
    outs["K4"] = (X @ beta4, P @ beta4)
    rows = []
    base = task_meta(task)
    for name, (ftr, fpr) in outs.items():
        assert np.all(np.isfinite(ftr)) and np.all(np.isfinite(fpr)), f"non-finite {name}"
        met, dec = world.metrics(ftr, fpr)
        rows.append(dict(base, kernel=name, dec_hex=dec_hex(dec), **met))
    rows[-1]["secs"] = time.time() - t0
    return {"kernels": rows}


# ----------------------------------------------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------------------------------------------


def task_key(t):
    return "|".join([t["part"], t["cell"].key, t["carrier"], t["model"], t["loss"], t["arm"],
                     f"m{t['m']:.2f}", f"w{t['w']:.2f}", f"rep{t['rep']}"])


def task_meta(t):
    c = t["cell"]
    return dict(task=task_key(t), part=t["part"], cell=c.key, rho_s=c.rho_s, r=c.r, eta_c=c.eta_c,
                carrier=t["carrier"], model=t["model"], loss=t["loss"], arm=t["arm"], m=t["m"], w=t["w"],
                rep=t["rep"])


COST = dict(kern=4.0, aux=0.3)   # rough single-core seconds used only to order tasks (longest first)


def est_cost(t):
    if t["part"] in COST:
        return COST[t["part"]]
    base = dict(W=3.5, L=1.6, D=1.8, WRF=1.2)[t["model"]]
    return base * (1.6 if t["arm"] not in ("none",) else 1.0)


def make_tasks(grid, runs, parts):
    tasks = []
    T = lambda **kw: dict(dict(carrier="single", model="-", loss="-", arm="none", m=0.0, w=0.0), **kw)
    for cell in cells_of(grid):
        for rep in range(runs):
            if "aux" in parts:
                tasks.append(T(part="aux", cell=cell, rep=rep))
            if "q1" in parts:
                models = ("L", "W", "D") if cell.eta_c == 0 else ("W", "D")
                for mdl in models:
                    for loss in ("mse", "ce"):
                        tasks.append(T(part="q1", cell=cell, rep=rep, model=mdl, loss=loss))
            if "q2" in parts and cell.eta_c == 0:
                tasks.append(T(part="q2", cell=cell, rep=rep, model="WRF", loss="mse"))
                tasks.append(T(part="kern", cell=cell, rep=rep, model="K", loss="mse"))
            if "q3" in parts and in_H(cell):
                for mdl in ("D", "W"):
                    for arm, m, w in SINGLE_ARMS:
                        tasks.append(T(part="q3", cell=cell, rep=rep, model=mdl, loss="ce", arm=arm, m=m, w=w))
                    for arm, m, w in DUAL_ARMS:
                        tasks.append(T(part="q3", cell=cell, rep=rep, model=mdl, loss="ce", arm=arm, m=m, w=w,
                                       carrier="dual"))
    return tasks


def run_task(args):
    task, device, epochs = args
    if task["part"] == "aux":
        res = run_aux(task)
    elif task["part"] == "kern":
        res = run_kernels(task, epochs)
    else:
        res = run_training(task, device, epochs)
    return task_key(task), res


def _worker_init():
    torch.set_num_threads(int(_THREADS))
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("ignore", message=r".*encountered in (matmul|det|dot|vecdot|slogdet)",
                            category=RuntimeWarning)


RUN_FIELDS = ["task", "part", "cell", "rho_s", "r", "eta_c", "carrier", "model", "loss", "arm", "m", "w", "rep",
              "epoch", "diverged", "diverged_epoch", "rel", "rel_lda", "rel_lda_pop", "bias", "acc_id",
              "acc_conflict", "acc_val", "agree_lda", "thr", "a_s", "a_c", "hinge_draws", "hinge_act_all", "hinge_act_last10", "hinge_act_step1",
              "hinge_min_pool", "newton_ok", "newton_gradnorm", "secs", "dec_hex"]
KERN_FIELDS = ["task", "part", "cell", "rho_s", "r", "eta_c", "carrier", "model", "loss", "arm", "m", "w", "rep",
               "kernel", "rel", "rel_lda", "rel_lda_pop", "bias", "agree_lda", "thr", "a_s", "a_c", "secs",
               "dec_hex"]
ALPHA_FIELDS = ["cell", "rho_s", "r", "eta_c", "rep", "nu", "a_s", "a_c", "I_s", "I_c", "IV_s", "IV_c", "alphaV_s",
                "alphaV_c", "newton_ok_s", "newton_ok_c", "secs"]
FILES = {"runs": ("runs.csv", RUN_FIELDS), "kernels": ("kernels.csv", KERN_FIELDS),
         "alphaV": ("alphaV.csv", ALPHA_FIELDS)}


class Sink:
    def __init__(self, out):
        self.out = out
        self.handles = {}
        for k, (fn, fields) in FILES.items():
            path = os.path.join(out, fn)
            new = not os.path.exists(path) or os.path.getsize(path) == 0
            fh = open(path, "a", newline="")
            wr = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
            if new:
                wr.writeheader()
            self.handles[k] = (fh, wr)
        self.done = open(os.path.join(out, "done_tasks.txt"), "a")

    def write(self, key, res):
        for k, rows in res.items():
            fh, wr = self.handles[k]
            for row in rows:
                wr.writerow({f: (_fmt(v)) for f, v in row.items()})
            fh.flush()
        self.done.write(key + "\n")
        self.done.flush()

    def close(self):
        for fh, _ in self.handles.values():
            fh.close()
        self.done.close()


def _fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else repr(round(v, 8))
    return v


# ----------------------------------------------------------------------------------------------------------------
# Summaries (design Sec. 4 and the decision table)
# ----------------------------------------------------------------------------------------------------------------


def summarize(out, grid, runs, epochs):
    import pandas as pd
    # a task killed between writing its rows and its done-key is rerun on resume: keep its last copy only
    R = pd.read_csv(os.path.join(out, "runs.csv")).drop_duplicates(subset=["task", "model", "loss", "epoch"],
                                                                   keep="last")
    K = pd.read_csv(os.path.join(out, "kernels.csv")) if os.path.getsize(os.path.join(out, "kernels.csv")) else None
    if K is not None:
        K = K.drop_duplicates(subset=["task", "kernel"], keep="last")
    A = pd.read_csv(os.path.join(out, "alphaV.csv")).drop_duplicates(subset=["cell", "rep"], keep="last")
    cells = cells_of(grid)
    H0 = [c.key for c in cells if in_H(c) and c.eta_c == 0]
    H2 = [c.key for c in cells if in_H(c) and c.eta_c == 2]
    Q2 = [c for c in cells if in_Q2(c)]
    S = {"grid": grid, "runs": runs, "epochs": epochs, "smoke_note":
         ("SMOKE GRID: code-path and sanity check only; verdicts are not results." if grid == "smoke" else ""),
         "deviations": DEVIATIONS}

    # ---------------- measurement check: L_inf ----------------
    lin = R[R.model == "Linf"]
    # Review deviation (see DEVIATIONS / REVIEW.md): at rho_s = rho_c the Bayes boundary z_s + z_c = 0 runs exactly
    # through the 30 anti-diagonal probes, so any near-optimal linear classifier flips those probes by numerical tilt
    # (|bias| up to 0.12 in 4 of 10 repeats for the converged logistic fit). The CE part of the gate therefore uses the
    # rho_s < rho_c cells; the literal all-cell value is reported beside it. The MSE part (exact Fisher equivalence)
    # keeps every cell.
    knife = lin.rho_s.round(2) >= round(RHO_C, 2)
    chk = {}
    for loss, lim in (("mse", 0.01), ("ce", 0.05)):
        sel = (lin.loss == loss) & (~knife if loss == "ce" else True)
        b = lin[sel].bias.abs()
        chk[loss] = dict(n=int(len(b)), max_abs_bias=float(b.max()) if len(b) else None, limit=lim,
                         passed=bool(len(b) and b.max() < lim))
    bl = lin[lin.loss == "ce"].bias.abs()
    chk["ce_literal_all_cells"] = dict(n=int(len(bl)), max_abs_bias=float(bl.max()) if len(bl) else None, limit=0.05,
                                       passed=bool(len(bl) and bl.max() < 0.05),
                                       max_abs_bias_rho_eq_rho_c=(float(lin[(lin.loss == "ce") & knife].bias.abs().max())
                                                                  if bool((knife & (lin.loss == "ce")).any()) else None),
                                       note="reported only; the gate uses rho_s < rho_c for CE (review deviation)")
    chk["passed"] = bool(chk["mse"]["passed"] and chk["ce"]["passed"])
    chk["note"] = "" if chk["passed"] else "measurement check failed: no result may be read (design Sec. 3)"
    S["Linf_check"] = chk

    def gv(v):
        """Design Sec. 3: if the L_inf measurement check fails, no verdict may be read."""
        return v if chk["passed"] else f"UNREADABLE (L_inf check failed) / {v}"

    # ---------------- sanity: LDA reliance vs population ----------------
    lda = R[(R.model != "Linf") & (R.epoch == epochs)].groupby("cell").agg(
        rel_lda=("rel_lda", "mean"), rel_lda_pop=("rel_lda_pop", "first")).reset_index()
    S["lda_reliance"] = lda.to_dict(orient="records")
    S["amplitudes"] = A.groupby("cell").agg(a_s=("a_s", "mean"), a_c=("a_c", "mean"), nu=("nu", "mean"),
                                            alphaV_s=("alphaV_s", "mean"), alphaV_c=("alphaV_c", "mean")
                                            ).reset_index().to_dict(orient="records")

    # ---------------- divergence (pre-run amendment 11-06 pm) ----------------
    if "diverged" not in R.columns:
        R["diverged"] = 0
    R["diverged"] = R["diverged"].fillna(0).astype(int)
    fe = R[(R.epoch == epochs) & (R.model != "Linf")]
    dv = fe.groupby(["model", "loss", "carrier", "arm", "m", "cell"]).diverged.agg(["sum", "count"]).reset_index()
    dv = dv[dv["sum"] > 0].rename(columns={"sum": "diverged", "count": "runs"})
    S["divergence"] = dict(n_diverged=int(fe.diverged.sum()), n_runs=int(len(fe)),
                           by_cell=dv.to_dict(orient="records"))

    fin = R[(R.epoch == epochs) & (R.carrier == "single") & (R.arm == "none") & (R.model != "Linf")]

    def pooled(df, cellset, value="bias"):
        piv = df[df.cell.isin(cellset)].pivot_table(index="rep", columns="cell", values=value, aggfunc="mean")
        # cells whose every repeat diverged carry no value (amendment 11-06 pm); then complete repeats only
        piv = piv.dropna(axis=1, how="all").dropna(axis=0, how="any")
        if piv.shape[1] == 0:
            return None
        return piv.mean(axis=1).values

    # ---------------- Q1 ----------------
    q1rows, q1 = [], {}
    combos = [("W", "ce", "H0"), ("W", "ce", "H2"), ("W", "mse", "H0"), ("D", "ce", "H0"), ("D", "ce", "H2"),
              ("D", "mse", "H0"), ("L", "ce", "H0"), ("L", "mse", "H0"), ("W", "mse", "H2"), ("D", "mse", "H2")]
    sets = {"H0": H0, "H2": H2}
    for mdl, loss, sname in combos:
        sub = fin[(fin.model == mdl) & (fin.loss == loss)]
        cs = sets[sname]
        if sub[sub.cell.isin(cs)].empty:
            continue
        cellmeans = {}
        for ck in cs:
            sc = sub[sub.cell == ck]
            mm, lo, hi, nn_ = tci(sc.bias)
            cellmeans[ck] = mm
            q1rows.append(dict(question="Q1", model=mdl, loss=loss, set=sname, cell=ck, epoch=epochs, n_reps=nn_,
                               n_diverged=int(sc.diverged.sum()), mean_bias=mm, ci_lo=lo, ci_hi=hi, verdict="",
                               mean_rel=float(sc.rel.mean()), mean_acc_id=float(sc.acc_id.mean())))
        pv = pooled(sub, cs)
        mm, lo, hi, nn_ = tci(pv)
        pr, pa = pooled(sub, cs, "rel"), pooled(sub, cs, "acc_id")      # secondary readouts (review addition)
        # amendment 11-06 pm: cells whose every repeat diverged have no bias; judge on the remaining cells
        n_dead = sum(1 for v in cellmeans.values() if not np.isfinite(v))
        live = {k: v for k, v in cellmeans.items() if np.isfinite(v)}
        if mdl in ("W", "D") and (loss == "ce" or sname == "H0"):     # judged: CE in H0, H2; MSE in H0
            ok = (mm > 0.2) and (lo > 0) and all(v > 0 for v in live.values())
            verdict = "pass" if ok else ("fail" if np.isfinite(lo) else "fail (CI undefined)")
            item = "Q1a"
        elif mdl == "L":
            ok = abs(mm) < 0.1 and all(abs(v) < 0.1 for v in live.values())
            verdict, item = ("pass" if ok else "fail"), "Q1b"
        else:
            verdict, item = "report only", "Q1-extra"
        if item != "Q1-extra" and not live:
            verdict = "undefined (发散: every run in every cell diverged)"
        elif item != "Q1-extra" and n_dead:
            verdict += f" (on {len(live)} cells; {n_dead} all-diverged cell(s) excluded)"
        verdict = gv(verdict)
        q1rows.append(dict(question=item, model=mdl, loss=loss, set=sname, cell="POOLED", epoch=epochs, n_reps=nn_,
                           n_diverged=int(sub[sub.cell.isin(cs)].diverged.sum()), mean_bias=mm, ci_lo=lo, ci_hi=hi, verdict=verdict,
                           mean_rel=float(np.mean(pr)) if pr is not None else float("nan"),
                           mean_acc_id=float(np.mean(pa)) if pa is not None else float("nan")))
        q1[f"{item}:{mdl}/{loss}/{sname}"] = dict(pooled_mean=mm, ci=[lo, hi], cell_means=cellmeans,
                                                  verdict=verdict)
    # W - L paired difference (part of the bias attributable to the nonlinearity)
    for loss in ("ce", "mse"):
        pw, pl = (pooled(fin[(fin.model == mm_) & (fin.loss == loss)], H0) for mm_ in ("W", "L"))
        if pw is not None and pl is not None and len(pw) == len(pl):
            mm, lo, hi, nn_ = tci(pw - pl)
            q1rows.append(dict(question="Q1b-diff", model="W-L", loss=loss, set="H0", cell="POOLED", epoch=epochs,
                               n_reps=nn_, mean_bias=mm, ci_lo=lo, ci_hi=hi, verdict="report only"))
            q1[f"W-L/{loss}/H0"] = dict(pooled_mean=mm, ci=[lo, hi])
    # trajectories
    traj = R[(R.carrier == "single") & (R.arm == "none") & R.model.isin(["L", "W", "D"])]
    for (mdl, loss), sub in traj.groupby(["model", "loss"]):
        for sname, cs in sets.items():
            for ep in sorted(sub.epoch.unique()):
                pv = pooled(sub[sub.epoch == ep], cs)
                if pv is None:
                    continue
                mm, lo, hi, nn_ = tci(pv)
                q1rows.append(dict(question="Q1-trajectory", model=mdl, loss=loss, set=sname, cell="POOLED",
                                   epoch=int(ep), n_reps=nn_, mean_bias=mm, ci_lo=lo, ci_hi=hi, verdict=""))
    # all four judged CE combinations must be present and pass (a missing combination is not a pass)
    q1_ok = all(q1.get(f"Q1a:{m_}/ce/{s_}", {}).get("verdict") == "pass" for m_ in ("W", "D") for s_ in ("H0", "H2"))
    q1["Q1_holds(CE: W and D pass in H0 and H2)"] = (bool(q1_ok and len(H0) and len(H2)) if chk["passed"]
                                                     else "UNREADABLE (L_inf check failed)")
    S["Q1"] = q1
    pd.DataFrame(q1rows).to_csv(os.path.join(out, "summary_Q1.csv"), index=False)

    # ---------------- Q2 ----------------
    q2rows, q2 = [], {}
    rstar = {c.key: mu_of(RHO_C) / mu_of(c.rho_s) for c in Q2}
    e0 = fin[fin.eta_c == 0]          # Q2 lives in eta_c = 0 (the sign-switch readout must not mix in eta_c = 2)
    preds = {"W": e0[(e0.model == "W") & (e0.loss == "mse")],
             "WRF": e0[(e0.model == "WRF") & (e0.loss == "mse")],
             "L": e0[(e0.model == "L") & (e0.loss == "mse")]}
    if K is not None:
        for kn in ("K1", "K1x2", "K2", "K3", "K4"):
            preds[kn] = K[(K.kernel == kn) & (K.eta_c == 0)]
    wk = {"K1": {}, "K1x2": {}}
    if K is not None:
        wd = fin[(fin.model == "W") & (fin.loss == "mse")].set_index(["cell", "rep"]).dec_hex
        for kn in wk:
            kk = K[K.kernel == kn].set_index(["cell", "rep"]).dec_hex
            for (ck, rp), h in kk.items():
                if (ck, rp) in wd.index and isinstance(wd[(ck, rp)], str):
                    wk[kn].setdefault(ck, []).append(float(np.mean(hex_dec(h) == hex_dec(wd[(ck, rp)]))))
    wk1 = wk["K1"]
    for name, df in preds.items():
        n_det = n_agree = n_rdet = n_ragree = n_ddet = n_dagree = 0
        maxabs = 0.0
        for c in Q2:
            sub = df[df.cell == c.key]
            if sub.empty:
                continue
            mm, lo, hi, nn_ = tci(sub.bias)
            rm, rlo, rhi, _ = tci(sub.rel)
            S_ = s_ntk(c)
            det = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
            rdet = bool(np.isfinite(rlo) and (rlo > 0 or rhi < 0))
            agree = bool(det and np.sign(mm) == S_)
            ragree = bool(rdet and np.sign(rm) == S_)
            # review addition (secondary, not pre-registered): change of bias from r = 1 in the same rho row,
            # paired by repeat (data, directions and initialisation are shared across cells within a repeat)
            b1 = df[df.cell == Cell(c.rho_s, 1, c.eta_c).key].groupby("rep").bias.mean()
            br = sub.groupby("rep").bias.mean()
            com = br.index.intersection(b1.index)
            dm, dlo, dhi, _ = tci((br.loc[com] - b1.loc[com]).to_numpy(float) if len(com) else [])
            ddet = bool(np.isfinite(dlo) and (dlo > 0 or dhi < 0))
            dagree = bool(ddet and np.sign(dm) == S_)
            n_det += det
            n_agree += agree
            n_rdet += rdet
            n_ragree += ragree
            n_ddet += ddet
            n_dagree += dagree
            maxabs = max(maxabs, abs(mm))
            q2rows.append(dict(predictor=name, cell=c.key, rho_s=c.rho_s, r=c.r, r_star=rstar[c.key], S_NTK=S_,
                               n_reps=nn_, mean_bias=mm, ci_lo=lo, ci_hi=hi, determinate=det, sign_agree=agree,
                               mean_rel=rm, rel_ci_lo=rlo, rel_ci_hi=rhi, rel_determinate=rdet, rel_sign_agree=ragree,
                               dbias_r1=dm, dbias_ci_lo=dlo, dbias_ci_hi=dhi, dbias_determinate=ddet,
                               dbias_sign_agree=dagree,
                               W_K1_decision_agree=(float(np.mean(wk1[c.key])) if (name == "W" and c.key in wk1)
                                                    else float("nan")),
                               W_K1x2_decision_agree=(float(np.mean(wk["K1x2"][c.key]))
                                                      if (name == "W" and c.key in wk["K1x2"]) else float("nan"))))
        frac = n_agree / n_det if n_det else float("nan")
        need = int(math.ceil(len(Q2) / 2))
        if name == "W":
            verdict = ("undetermined" if n_det < need else ("pass" if frac >= 0.8 else "fail"))
        else:
            verdict = "report only"
        verdict = gv(verdict)
        q2[name] = dict(n_cells=len(Q2), n_determinate=n_det, frac_sign_agree=frac,
                        n_rel_determinate=n_rdet, frac_rel_sign_agree=(n_ragree / n_rdet if n_rdet else float("nan")),
                        n_dbias_r1_determinate=n_ddet,
                        frac_dbias_r1_sign_agree=(n_dagree / n_ddet if n_ddet else float("nan")),
                        max_abs_cell_mean_bias=maxabs, verdict=verdict, min_determinate_required=need)
        q2rows.append(dict(predictor=name, cell="ALL", n_reps=runs, determinate=n_det,
                           sign_agree=frac, rel_determinate=n_rdet,
                           rel_sign_agree=q2[name]["frac_rel_sign_agree"], mean_bias=maxabs,
                           dbias_determinate=n_ddet, dbias_sign_agree=q2[name]["frac_dbias_r1_sign_agree"],
                           note=f"verdict={verdict}; mean_bias column = max |cell mean bias|; dbias_* = secondary "
                                f"(bias minus the r = 1 cell of the same rho row, paired by repeat)"))
    for kn, dd in wk.items():
        if dd:
            vals = {k: float(np.mean(v)) for k, v in dd.items()}
            q2[f"W_{kn}_decision_agree"] = dict(per_cell=vals, mean=float(np.mean(list(vals.values()))),
                                                frac_cells_ge_0p9=float(np.mean([v >= 0.9 for v in vals.values()])))
    # sign switch per row: smallest r with positive mean bias / reliance, vs r*
    sw = {}
    for name in ("W", "K1", "K1x2", "K2", "K3"):
        if name not in preds:
            continue
        df = preds[name]
        for rho in sorted({c.rho_s for c in Q2}):
            row = df[(df.rho_s.round(2) == round(rho, 2)) & (df.r >= 2)].groupby("r").agg(b=("bias", "mean"),
                                                                                          rl=("rel", "mean"))
            if row.empty:
                continue
            pos_b = [int(r) for r, v in row.b.items() if v > 0]
            pos_r = [int(r) for r, v in row.rl.items() if v > 0]
            sw[f"{name}/{rho:.2f}"] = dict(r_star=mu_of(RHO_C) / mu_of(rho), first_r_bias_pos=min(pos_b) if pos_b else None,
                                         first_r_rel_pos=min(pos_r) if pos_r else None)
    q2["sign_switch"] = sw
    # automatic reading (i)/(ii)/(iii); the numbers above decide, this tag only summarises them
    tag = "n/a"
    if "W" in q2 and "K1" in q2:
        kreg = q2.get("W_K1_decision_agree", {}).get("frac_cells_ge_0p9", float("nan"))
        w_ok = q2["W"]["verdict"] == "pass"
        k_keep = all(q2.get(k, {}).get("n_determinate", 0) > 0 and q2[k]["frac_sign_agree"] >= 0.8
                     for k in ("K2", "K3"))
        k4_small = q2.get("K4", {}).get("max_abs_cell_mean_bias", 1.0) < 0.1
        l_agree = (q2.get("L", {}).get("n_determinate", 0) > 0 and q2["L"]["frac_sign_agree"] >= 0.8)
        if np.isfinite(kreg) and kreg < 0.5:
            tag = "(iii) W outside the kernel regime in most cells (W-K1 agreement < 0.9)"
        elif w_ok and k_keep and k4_small and not l_agree:
            tag = "(i) preference is a property of the converged ReLU kernel"
        elif w_ok and ((not k_keep) or l_agree):
            tag = "(ii) agreement from finite-time fitting by amplitude, not the Theorem 4 mechanism"
        else:
            tag = "no reading (W not passing)"
    q2["reading_auto"] = tag
    S["Q2"] = q2
    pd.DataFrame(q2rows).to_csv(os.path.join(out, "summary_Q2.csv"), index=False)

    # ---------------- Q3 ----------------
    q3rows, q3 = [], {}
    fin3 = R[(R.epoch == epochs) & (R.loss == "ce") & (R.model != "Linf")]
    Hcells = H0 + H2
    boot_rng = rng_for(0, "boot")

    def armkey(arm, m):
        return "CE" if arm == "none" else f"{arm}@{m:.2f}"

    for mdl in ("D", "W"):
        for carrier in ("single", "dual"):
            sub = fin3[(fin3.model == mdl) & (fin3.carrier == carrier) & fin3.cell.isin(Hcells)]
            if sub.empty:
                continue
            base = sub[sub.arm == "none"]
            evalc = []
            for ck in Hcells:
                mm, lo, hi, nn_ = tci(base[base.cell == ck].bias)
                if np.isfinite(lo) and mm > 0.2 and lo > 0:
                    evalc.append(ck)
            arms = sorted({armkey(a, m) for a, m in zip(sub.arm, sub.m)})
            res = {"evaluable_cells": evalc,
                   "baseline_cells": {ck: tci(base[base.cell == ck].bias)[:3] for ck in Hcells}}
            qn = "Q3-1" if carrier == "single" else "Q3-2"
            if not evalc or "CE" not in arms:
                verdict = gv("not evaluable (no evaluable cell)")
                res.update(verdict=verdict)
                q3[f"{mdl}/{carrier}"] = res
                q3rows.append(dict(question=qn, model=mdl, carrier=carrier, arm="-", n_eval_cells=0,
                                   verdict=verdict))
                continue
            # repeat x cell tables per arm (evaluable cells only), aligned on the repeats every arm has
            pivb, piva, acts, actl, act1, accc, agl = {}, {}, {}, {}, {}, {}, {}
            for ak in arms:
                if ak == "CE":
                    d = sub[sub.arm == "none"]
                else:
                    a_, m_ = ak.split("@")
                    d = sub[(sub.arm == a_) & (sub.m.round(2) == round(float(m_), 2))]
                d = d[d.cell.isin(evalc)]
                pivb[ak] = d.pivot_table(index="rep", columns="cell", values="bias").reindex(columns=evalc)
                piva[ak] = d.pivot_table(index="rep", columns="cell", values="acc_id").reindex(columns=evalc)
                accc[ak] = float(d.acc_conflict.mean()) if len(d) else float("nan")    # secondary readouts
                agl[ak] = float(d.agree_lda.mean()) if len(d) else float("nan")
                if ak != "CE":
                    acts[ak] = float(d.hinge_act_all.mean()) if len(d) else float("nan")
                    actl[ak] = float(d.hinge_act_last10.mean()) if len(d) else float("nan")
                    act1[ak] = float(d.hinge_act_step1.mean()) if len(d) else float("nan")
            reps = sorted(set.intersection(*[set(p_.dropna(how="any").index) for p_ in pivb.values()]))
            if not reps:
                verdict = gv("not evaluable (no repeat complete in all arms)")
                res.update(verdict=verdict)
                q3[f"{mdl}/{carrier}"] = res
                q3rows.append(dict(question=qn, model=mdl, carrier=carrier, arm="-", n_eval_cells=len(evalc),
                                   verdict=verdict))
                continue
            Bm = {ak: pivb[ak].loc[reps, evalc].to_numpy(float) for ak in arms}     # (n_reps, n_cells)
            Am = {ak: piva[ak].loc[reps, evalc].to_numpy(float) for ak in arms}
            nR = len(reps)
            ident = np.arange(nR)[None, :]
            boots = boot_rng.integers(0, nR, size=(N_BOOT, nR))                    # paired: same draws for all

            def Rvec(ak, ix):      # R_arm = mean over evaluable cells of 1 - |Bbar_arm| / Bbar_CE
                return np.mean(1.0 - np.abs(Bm[ak][ix].mean(axis=1)) / Bm["CE"][ix].mean(axis=1), axis=1)

            def Dacc(ak, ix):      # Acc_arm - Acc_CE, averaged over repeats and evaluable cells
                return (Am[ak][ix] - Am["CE"][ix]).mean(axis=(1, 2))

            hinge_arms = [ak for ak in arms if ak != "CE"]
            point = {ak: float(Rvec(ak, ident)[0]) for ak in hinge_arms}
            bR = {ak: Rvec(ak, boots) for ak in hinge_arms}
            pacc = {ak: float(Dacc(ak, ident)[0]) for ak in hinge_arms}
            bacc = {ak: Dacc(ak, boots) for ak in hinge_arms}
            qlo = lambda x: float(np.quantile(x, 0.025))
            qhi = lambda x: float(np.quantile(x, 0.975))
            reps_arr = np.array(reps)
            q3rows.append(dict(question="Q3", model=mdl, carrier=carrier, arm="CE", n_eval_cells=len(evalc),
                               eval_cells=";".join(evalc), mean_bias=float(Bm["CE"].mean()),
                               acc=float(Am["CE"].mean()), acc_conflict=accc["CE"], agree_lda=agl["CE"]))
            for ak in hinge_arms:
                q3rows.append(dict(question="Q3", model=mdl, carrier=carrier, arm=ak, n_eval_cells=len(evalc),
                                   eval_cells=";".join(evalc), mean_bias=float(Bm[ak].mean()),
                                   R=point[ak], R_ci_lo=qlo(bR[ak]), R_ci_hi=qhi(bR[ak]),
                                   acc=float(Am[ak].mean()),
                                   dAcc=pacc[ak], dAcc_ci_lo=qlo(bacc[ak]), dAcc_ci_hi=qhi(bacc[ak]),
                                   act_all=acts[ak], act_last10=actl[ak], act_step1=act1[ak],
                                   acc_conflict=accc[ak], agree_lda=agl[ak]))
            ref = "b@0.30" if carrier == "single" else "bp@0.30"
            main = "a@0.30"
            if main in point and ref in point:
                d = bR[main] - bR[ref]
                dR, dlo, dhi = point[main] - point[ref], qlo(d), qhi(d)
                alo = qlo(bacc[main])
                unread = [ak for ak in (main, ref) if not (acts.get(ak, 0.0) >= ACT_MIN)]
                if unread:
                    verdict = f"unreadable (hinge activation < {ACT_MIN:.0%} in {','.join(unread)})"
                else:
                    if carrier == "single":
                        ok = point[main] >= 0.5 and dlo > 0 and alo >= -0.02
                    else:
                        ok = dlo > 0 and alo >= -0.02
                    verdict = "pass" if ok else "fail"
                if mdl == "W":
                    verdict = f"report only ({verdict})"
                verdict = gv(verdict)
                q3rows.append(dict(question=qn, model=mdl, carrier=carrier, arm=f"{main} vs {ref}",
                                   n_eval_cells=len(evalc), eval_cells=";".join(evalc), R=point[main],
                                   dR=dR, dR_ci_lo=dlo, dR_ci_hi=dhi, dAcc=pacc[main], dAcc_ci_lo=alo,
                                   dAcc_ci_hi=qhi(bacc[main]), act_all=acts[main], verdict=verdict))
                res.update(R=point, dR=[dR, dlo, dhi], dAcc=[pacc[main], alo, qhi(bacc[main])],
                           activation_all=acts, activation_last10=actl, activation_step1=act1, verdict=verdict,
                           reps=len(reps_arr))
            q3[f"{mdl}/{carrier}"] = res
    S["Q3"] = q3
    pd.DataFrame(q3rows).to_csv(os.path.join(out, "summary_Q3.csv"), index=False)

    # ---------------- alpha_V ----------------
    S["alphaV_note"] = ("alpha_V = I_V / I per channel (logistic with intercept, no penalty, fit on train, read on "
                        "the 10,000 test set; I by Lemma A1). Expected ~1 for eta_c = 0 at every r.")
    secs = pd.to_numeric(R.secs, errors="coerce")
    S["timing"] = dict(train_runs=int(R[(R.epoch == epochs) & (R.model != "Linf")].shape[0]),
                       mean_secs_by_model=R[(R.epoch == epochs)].assign(secs=secs).groupby(
                           ["part", "model"]).secs.mean().round(2).reset_index().to_dict(orient="records"))
    if K is not None and "secs" in K:
        S["timing"]["kernel_group_mean_secs"] = float(pd.to_numeric(K.secs, errors="coerce").mean())
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1, default=_json_default, ensure_ascii=False)
    return S


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(type(o))


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------


def self_test():
    """Reliance orientation: sign(z_s) -> +1, sign(z_c) -> -1; donor pools respect their conditions."""
    w = World(Cell(0.85, 64, 0), 0, "single")
    assert abs(reliance(np.sign(w.pzs), w.pzs, w.pzc) - 1.0) < 1e-12
    assert abs(reliance(np.sign(w.pzc), w.pzs, w.pzc) + 1.0) < 1e-12
    rng = np.random.default_rng(0)
    y, q = w.tr["y"], w.quint
    for arm in ("a", "b", "bp", "c"):
        s = DonorSampler(arm, y, q)
        j = s.draw(np.ones(N_TRAIN, bool), rng.random(N_TRAIN))
        ok = j >= 0
        i = np.flatnonzero(ok)
        assert np.all(j[ok] != i)
        if arm in ("a", "c"):
            assert np.all(q[j[ok]] == q[i])
        if arm in ("a", "bp"):
            assert np.all(y[j[ok]] != y[i])
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--grid", choices=sorted(GRIDS), default="smoke")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | cuda:N | mps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=None, help="repeats per cell (default: 10 full, 2 smoke)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes (each single-threaded)")
    ap.add_argument("--parts", default="aux,q1,q2,q3", help="subset of aux,q1,q2,q3")
    ap.add_argument("--epochs", type=int, default=EPOCHS_DEFAULT, help="debug only; the design fixes 100")
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--bench", action="store_true", help="time one task of each type and exit")
    ap.add_argument("--targets", choices=("pm1", "01"), default="pm1",
                    help="MSE targets: pm1 = y in {-1,+1} (Hermann Sec. 3; default), 01 = legacy 0/1")
    ap.add_argument("--input-scale", choices=("paper", "unit"), default="paper",
                    help="paper = x = e'_s + e'_c, no normalisation (default); unit = legacy E||x||^2 = 1")
    ap.add_argument("--alpha-c", type=float, default=0.1,
                    help="absolute core amplitude for --input-scale paper (alpha_s = r alpha_c); default 0.1 (App. C.3)")
    ap.add_argument("--legacy", action="store_true",
                    help="shorthand for the pre-amendment setting: --targets 01 --input-scale unit")
    a = ap.parse_args()
    runs = a.runs or GRIDS[a.grid]["runs"]
    parts = set(p.strip() for p in a.parts.split(",") if p.strip())
    if a.legacy:
        a.targets, a.input_scale = "01", "unit"
    # Pre-run amendment settings: environment (inherited by spawned workers) + this process's globals.
    global TARGETS, INPUT_SCALE, ALPHA_C
    TARGETS, INPUT_SCALE, ALPHA_C = a.targets, a.input_scale, float(a.alpha_c)
    os.environ["NTK_TARGETS"], os.environ["NTK_INPUT_SCALE"] = TARGETS, INPUT_SCALE
    os.environ["NTK_ALPHA_C"] = repr(ALPHA_C)
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(_THREADS))
    torch.use_deterministic_algorithms(True, warn_only=True)
    if a.device.startswith("cuda") and a.jobs > 1:
        print("note: several processes share the CUDA device", file=sys.stderr)
    assert self_test()
    if a.bench:
        cell = Cell(0.85, 64, 0)
        T = lambda **kw: dict(dict(carrier="single", model="-", loss="-", arm="none", m=0.0, w=0.0, rep=0,
                                   cell=cell), **kw)
        for t_ in [T(part="aux"), T(part="kern", model="K", loss="mse"), T(part="q1", model="L", loss="ce"),
                   T(part="q1", model="W", loss="ce"), T(part="q1", model="D", loss="ce"),
                   T(part="q2", model="WRF", loss="mse"),
                   T(part="q3", model="D", loss="ce", arm="a", m=M_MAIN, w=W_MAIN),
                   T(part="q3", model="W", loss="ce", arm="a", m=M_MAIN, w=W_MAIN),
                   T(part="q3", model="W", loss="ce", arm="a", m=M_MAIN, w=W_MAIN, carrier="dual")]:
            t1 = time.time()
            run_task((t_, a.device, a.epochs))
            print(f"{task_key(t_):60s} {time.time() - t1:7.2f} s", flush=True)
        return
    sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    cfg_path = os.path.join(a.out, "config.json")
    import platform
    import pandas
    import scipy
    import sklearn
    cfg = dict(grid=a.grid, epochs=a.epochs, script_sha256=sha, device=a.device, parts=sorted(parts), runs=runs,
               base_seed=BASE_SEED, torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, pandas=pandas.__version__, python=platform.python_version(),
               host_machine=platform.machine(), targets=TARGETS, input_scale=INPUT_SCALE,
               alpha_c=(ALPHA_C if INPUT_SCALE == "paper" else None))
    devtype = lambda d: str(d or "cpu").split(":")[0]
    if os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        if (old.get("grid"), old.get("epochs")) != (a.grid, a.epochs):
            sys.exit(f"{cfg_path} was written for grid={old.get('grid')} epochs={old.get('epochs')}; use a new --out")
        # folders written before the amendment have no such keys: they used 0/1 targets and unit normalisation
        oset = (old.get("targets", "01"), old.get("input_scale", "unit"),
                old.get("alpha_c") if old.get("input_scale", "unit") == "paper" else None)
        nset = (cfg["targets"], cfg["input_scale"], cfg["alpha_c"])
        if oset != nset:
            sys.exit(f"{cfg_path} was written with targets/input_scale/alpha_c = {oset}; this call has {nset}. "
                     f"Use the same settings (or --legacy) or a new --out")
        if a.summarize_only:
            cfg["device"] = old.get("device", a.device)      # summarising trains nothing; keep the folder's device
        elif devtype(old.get("device")) != devtype(a.device):
            # CPU and GPU SGD trajectories are not bit-identical (README: D + hinge (a) 0.609 on CPU, 0.658 on MPS)
            sys.exit(f"{cfg_path} was started on device '{old.get('device')}'; resuming on '{a.device}' would mix "
                     f"devices in one folder. Use the same device type or a new --out")
        if old.get("script_sha256") != sha:
            print("warning: script changed since this folder was started; resumed rows mix versions",
                  file=sys.stderr)
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    t_start = time.time()
    if not a.summarize_only:
        tasks = make_tasks(a.grid, runs, parts)
        done_path = os.path.join(a.out, "done_tasks.txt")
        done = set(open(done_path).read().split("\n")) if os.path.exists(done_path) else set()
        todo = [t_ for t_ in tasks if task_key(t_) not in done]
        todo.sort(key=est_cost, reverse=True)
        print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} done, {len(todo)} to run, jobs={a.jobs}, "
              f"device={a.device}", flush=True)
        sink = Sink(a.out)
        try:
            if a.jobs <= 1:
                it = (run_task((t_, a.device, a.epochs)) for t_ in todo)
                pool = None
            else:
                pool = mp.get_context("spawn").Pool(a.jobs, initializer=_worker_init)
                it = pool.imap_unordered(run_task, [(t_, a.device, a.epochs) for t_ in todo], chunksize=1)
            for k, (key, res) in enumerate(it, 1):
                sink.write(key, res)
                if k % 10 == 0 or k == len(todo):
                    el = time.time() - t_start
                    print(f"  {k}/{len(todo)} tasks, {el / 60:.1f} min elapsed, "
                          f"eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)
            if pool is not None:
                pool.close()
                pool.join()
        finally:
            sink.close()
    S = summarize(a.out, a.grid, runs, a.epochs)
    S["wall_minutes_this_call"] = (time.time() - t_start) / 60
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1, default=_json_default, ensure_ascii=False)
    print_verdicts(S)
    print(f"done in {(time.time() - t_start) / 60:.1f} min; outputs in {a.out}")


def print_verdicts(S):
    f = lambda x: "nan" if x is None or not np.isfinite(x) else f"{x:+.3f}"
    if S.get("smoke_note"):
        print(S["smoke_note"])
    c = S["Linf_check"]
    print(f"L_inf check: {'pass' if c['passed'] else 'FAIL'} (max|bias| mse {c['mse']['max_abs_bias']}, "
          f"ce {c['ce']['max_abs_bias']} on rho_s < rho_c; ce over all cells, reported only: "
          f"{c.get('ce_literal_all_cells', {}).get('max_abs_bias')})")
    for k, v in S["Q1"].items():
        if isinstance(v, dict) and "verdict" in v:
            print(f"{k:28s} pooled {f(v['pooled_mean'])} [{f(v['ci'][0])}, {f(v['ci'][1])}]  {v['verdict']}")
        elif isinstance(v, dict):
            print(f"{k:28s} pooled {f(v['pooled_mean'])} [{f(v['ci'][0])}, {f(v['ci'][1])}]")
        else:
            print(f"{k}: {v}")
    for k in ("W", "WRF", "L", "K1", "K1x2", "K2", "K3", "K4"):
        if k in S["Q2"]:
            v = S["Q2"][k]
            print(f"Q2 {k:5s} determinate {v['n_determinate']}/{v['n_cells']}, sign agreement "
                  f"{f(v['frac_sign_agree'])}  {v['verdict']}  | secondary dbias vs r=1: determinate "
                  f"{v.get('n_dbias_r1_determinate')}/{v['n_cells']}, sign agreement "
                  f"{f(v.get('frac_dbias_r1_sign_agree'))}")
    print(f"Q2 reading (auto): {S['Q2'].get('reading_auto')}")
    for k, v in S["Q3"].items():
        if "R" in v:
            print(f"Q3 {k:9s} R={json.dumps({a: round(b, 3) for a, b in v['R'].items()})} "
                  f"dR={[round(x, 3) for x in v['dR']]} dAcc={[round(x, 3) for x in v['dAcc']]}  {v['verdict']}")
        else:
            print(f"Q3 {k:9s} {v.get('verdict')}")


if __name__ == "__main__":
    main()
