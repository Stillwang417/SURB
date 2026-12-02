#!/usr/bin/env python3
"""copula_1108: joint coverage of the licensed chain over the report fields (validation-only extension; CPU only).

The verifier g_cfb stored full, temperature-calibrated distributions for the category and the seven lexicon descriptors on every
out-of-fold training row and every validation row. From these alone this job builds an image-only set for each of the 8 report
fields such that all fields the reference states are covered at once with probability >= 1 - delta_J (corrected common-level
empirical copula: the max-rank rule of Messoudi et al. 2021 / Timans et al. 2025 with each per-field threshold read one order
statistic higher, which makes the joint guarantee exact), compares it with per-field sets, Bonferroni, the uncorrected rule and a
two-split copula, and applies a licence to stored decodes (a stated descriptor outside its set is replaced by the verifier's most
probable value inside the set). The frozen chain is untouched: its category set Gamma_delta lies inside the joint set's category
component, and the frozen numbers are reproduced first (V6) against constants copied from the 11-05 fig_data2.json.

Spec: 联合覆盖_copula_20261108/spec.md; pre-registration 预注册_联合覆盖_20261108.md (criteria C1-C5).
Test safety: every read goes through Guard (allow-list on the resolved path; any path containing test, heldout, breast,
eval_test, decode_full or /lexfix/ is refused; every sample id must belong to the split the file claims). No project module is
imported; only reeval_v2_new/clinical_report_parser_v2.py is executed from its source (read through the guard). torch is
imported lazily, only to read the chain's own tf_none/*.pt files (map_location='cpu'). CUDA_VISIBLE_DEVICES is forced empty.
Outputs are new files only (exclusive create); aggregates carry no sample or patient ids; per-case files stay in --out.

Modes:  --selftest   synthetic checks only (reads nothing)
        --inventory  V0 only: existence, line counts, head checks, id checks; prints a few lines; writes nothing
        --dry        V0 + V6 regression; writes dry_<tag>_* into --out
        (default)    full run: V0, V6 (stops on failure), VB (the exactness check C1b; stops on failure), V1-V5, criteria;
                     writes into --out and copies the aggregates to --mirror
        --strict-val no training file is opened: Design B only, licence sets by two-fold cross-calibration on validation
Exit codes: 0 ok, 2 guard violation, 3 input, regression or exactness-check failure, 4 output exists.
Environment: numpy is taken from $V/pydeps (COPULA_PYDEPS), as in every other job on the training server (they run with PYTHONPATH=$V/pydeps);
the job runs under python -I, which ignores PYTHONPATH, so the folder is put on sys.path here, before numpy is imported.
Revision 11-08 after review (before any run): see spec.md, "Revision R1".
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''           # CPU only, set before anything could import torch
import sys
# numpy 2.1.3 of the reveal env lives in $V/pydeps (setup/lce_job.sh:18, :40, boot2_job.sh:7 all run with PYTHONPATH=$V/pydeps).
# python -I ignores PYTHONPATH but not this variable; inserting at the front gives the PYTHONPATH position (before site-packages).
_PD = os.environ.get('COPULA_PYDEPS', (__import__('os').environ['SURB_ROOT'] + '/pydeps'))
if os.path.isdir(_PD) and _PD not in sys.path:
    sys.path.insert(0, _PD)
import argparse, hashlib, io, json, math, re, socket, time, types, warnings
from fractions import Fraction
import numpy as np

TAG = 'copula_1108'
ROOT_DEFAULT = __import__('os').environ['SURB_ROOT']
SEEDS = ('s42', 's1337', 's2024')
FIELDS = ('birads', 'margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo')
HEADS = {'birads': ['2', '3', '4a', '4b', '4c', '5'], 'margin': ['清', '不清'], 'shape': ['规则', '不规则'],
         'orientation': ['水平', '垂直'], 'calcification': ['无', '有'], 'posterior': ['无明显变化', '衰减', '增强'],
         'vascularity': ['无', '有'], 'echo': ['低回声', '无回声', '其他']}          # eyes_train.py:42-44 (order matters)
NVAL = [len(HEADS[f]) for f in FIELDS]                                               # [6, 2, 2, 2, 2, 3, 2, 3]
K8 = len(FIELDS)
DESC = FIELDS[1:]
LV = HEADS['birads']
ORD = LV + ['6']                                                                     # esd_lib.ORD
POS = np.arange(6)
COST = (POS[:, None] - POS[None, :]).astype(float) ** 2                              # eyes_guard.COST
DELTA_FROZEN = 0.1
BETA_CCD = 0.5
DELTAS = ('0.05', '0.1', '0.2')
PRIMARY = '0.1'
CONDS = ('none', 'swap', 'nometa', 'f_size')
JUDGED = ('none', 'swap', 'nometa')
QKEY = {'own': 'none', 'empty': 'nometa', 'swap': 'swap', 'f_size': 'f_size'}          # q6 keys of tf_none (fig_data2.py:29)
PARSER_SHA_1105 = '41f6b3056df777e37c5d87a98f07a53d21da51f26c46283a25f0ef86d6a75ef1'
FIG2_SHA_1105 = '525c60b964db033fd3abe45c8072f7d106063d5a071f73709183b6d7680a22c2'
RNG = {'boot': 20261108, 'boot_train': 20261109, 'boot_tie': 20261110, 'split': 1108, 'jitter': 7, 'jitter_B': 107, 'twosplit': 11,
       'xcal': 110811, 'selftest': 0}
C1A_MIN = 0.88                 # pre-registered: Design A, J1, dJ 0.1, joint coverage over the stated fields
C1B_MIN = 0.79                 # pre-registered: Design B2, dJ 0.2, mean patient-weighted coverage (exact bound 92/114 = 0.807)
TIE_EPS = 1e-12                # two-level bootstrap: breaks the ties that copies of one resampled row create (positive scores only)

# V6 reference values, copied by script from the 11-05 snapshot 服务器快照_1105/data/reveal_status/fig_data2.json (the file the
# paper cites); seed order s42, s1337, s2024. Pre-registered (blocking): coverage.all, chain_ccd, sm_desc_f1_seed. The others
# (per-class coverage is folded into V6a; chain_beta0, deployed and chain descriptor F1) are extra checks that only flag.
REF_1105 = json.loads('{"source":"服务器快照_1105/data/reveal_status/fig_data2.json sha256 525c60b964db033fd3abe45c8072f7d106063d5a071f73709183b6d7680a22c2","coverage":{"2":{"n":70,"coverage":0.786,"size_hist":[38,28,1,1,2,0]},"3":{"n":329,"coverage":0.967,"size_hist":[92,179,25,12,21,0]},"4a":{"n":17,"coverage":0.882,"size_hist":[0,2,3,4,8,0]},"4b":{"n":15,"coverage":1.0,"size_hist":[0,0,2,9,4,0]},"4c":{"n":4,"coverage":1.0,"size_hist":[0,0,2,1,1,0]},"5":{"n":6,"coverage":0.667,"size_hist":[0,0,1,2,3,0]},"all":{"n":441,"coverage":0.932,"size_hist":[130,209,34,29,39,0]}},"chain_ccd":{"none":{"kappa_seed":[0.6707,0.6836,0.6938]},"nometa":{"kappa_seed":[0.6554,0.6697,0.6845],"flips_seed":[0.89,1.34,0.89]},"swap":{"kappa_seed":[0.6554,0.6775,0.6845],"flips_seed":[1.34,0.89,1.34]}},"chain_beta0":{"none":{"kappa_seed":[0.6685,0.6804,0.6739]},"nometa":{"kappa_seed":[0.6493,0.6697,0.6845],"flips_seed":[1.57,1.12,1.12]},"swap":{"kappa_seed":[0.6494,0.6673,0.6769],"flips_seed":[1.79,1.12,1.57]}},"sm_desc_f1_seed":{"none":{"margin":[0.719,0.7904,0.7419],"shape":[0.74,0.7142,0.7272],"orientation":[0.7325,0.8281,0.7204],"calcification":[0.6527,0.6237,0.6476],"posterior":[0.3303,0.3801,0.4044],"vascularity":[0.8019,0.7856,0.7612],"echo":[0.4886,0.4554,0.4119]},"nometa":{"margin":[0.7733,0.8149,0.766],"shape":[0.7129,0.7524,0.7094],"orientation":[0.7788,0.8167,0.7204],"calcification":[0.6527,0.6476,0.6649],"posterior":[0.3303,0.4333,0.4044],"vascularity":[0.7817,0.7644,0.7092],"echo":[0.4877,0.4627,0.4185]},"swap":{"margin":[0.6702,0.7937,0.7021],"shape":[0.7227,0.6697,0.732],"orientation":[0.5908,0.4903,0.5967],"calcification":[0.6025,0.6237,0.6025],"posterior":[0.3303,0.3296,0.3292],"vascularity":[0.7937,0.8159,0.7449],"echo":[0.4868,0.4537,0.4217]}},"deployed_desc_f1_seed":{"none":{"margin":[0.7369,0.7772,0.747],"shape":[0.7005,0.7142,0.6605],"orientation":[0.8379,0.8055,0.79],"calcification":[0.4826,0.5463,0.4826],"posterior":[0.4044,0.3303,0.4044],"vascularity":[0.7904,0.7772,0.8095],"echo":[0.4527,0.4609,0.4604]},"nometa":{"margin":[0.7055,0.6385,0.6693],"shape":[0.5935,0.5663,0.5972],"orientation":[0.7326,0.5794,0.598],"calcification":[0.4826,0.5899,0.4826],"posterior":[0.3299,0.3276,0.3296],"vascularity":[0.6963,0.6416,0.6722],"echo":[0.4666,0.4118,0.4557]},"swap":{"margin":[0.4716,0.5142,0.498],"shape":[0.4716,0.4936,0.4957],"orientation":[0.4897,0.4874,0.4897],"calcification":[0.4826,0.5108,0.4826],"posterior":[0.3303,0.3303,0.3303],"vascularity":[0.498,0.4969,0.5003],"echo":[0.4687,0.4471,0.4649]}},"chain_desc_f1_seed":{"margin":[0.7578,0.7837,0.7699],"shape":[0.7096,0.74,0.7016],"orientation":[0.7683,0.7931,0.7828],"calcification":[0.4826,0.6805,0.6649],"posterior":[0.3303,0.3292,0.3303],"vascularity":[0.7849,0.7873,0.7675],"echo":[0.471,0.4856,0.4364]}}')


class Stop(Exception):
    def __init__(self, code, msg):
        super().__init__(msg); self.code = code; self.msg = msg


SUMMARY = []


def say(msg):
    line = f'[copula] {msg}'
    SUMMARY.append(line); print(line, flush=True)


# ====================================================================== guard: the only way this job reads a file
REL = {'man_train': 'reveal_etsp/verbal3_manifests/dropout/train.jsonl',
       'man_val': 'reveal_etsp/verbal3_manifests/dropout/val.jsonl',
       'parser': 'reeval_v2_new/clinical_report_parser_v2.py'}


def rel_tf(k):
    return f'reveal_esd/out/eyes/glasses_g_cfb{k}/trainfold_probs.jsonl'


def rel_va(k):
    return f'reveal_esd/out/eyes/glasses_g_cfb{k}/val_probs.jsonl'


def rel_metrics(k):
    return f'reveal_esd/out/eyes/glasses_g_cfb{k}/metrics.json'


def rel_gen(model, seed, cond):
    if model == 'sm':
        return f'reveal_esd_train/d256evcf3_{seed}/eval/gen_{cond}.jsonl'
    if model == 'deployed':
        return f'reveal_esd/out/motiv/gen_{cond}_{seed}.jsonl'
    if model == 'chain':
        return f'reveal_esd_train/lce_{seed}/eval/gen_{cond}.jsonl'
    raise ValueError(model)


def rel_tfdir(seed):
    return f'reveal_esd_train/lce_{seed}/eval/tf_none'


ALLOW_TRAIN = [r'reveal_etsp/verbal3_manifests/dropout/train\.jsonl',
               r'reveal_esd/out/eyes/glasses_g_cfb[0-4]/trainfold_probs\.jsonl']
ALLOW_VAL = [r'reveal_etsp/verbal3_manifests/dropout/val\.jsonl',
             r'reveal_esd/out/eyes/glasses_g_cfb[0-4]/val_probs\.jsonl',
             r'reveal_esd/out/eyes/glasses_g_cfb[0-4]/metrics\.json',
             r'reveal_esd_train/d256evcf3_s(42|1337|2024)/eval/gen_(none|swap|nometa|f_size)\.jsonl',
             r'reveal_esd/out/motiv/gen_(none|swap|nometa|f_size)_s(42|1337|2024)\.jsonl',
             r'reveal_esd_train/lce_s(42|1337|2024)/eval/gen_none\.jsonl',
             r'reveal_esd_train/lce_s(42|1337|2024)/eval/tf_none/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.pt',
             r'reeval_v2_new/clinical_report_parser_v2\.py']
ALLOW_DIRS = [r'reveal_esd_train/lce_s(42|1337|2024)/eval/tf_none']
FORBID = ('test', 'heldout', 'breast', 'eval_test', 'decode_full', '/lexfix/')


class Guard:
    """Allow-list on the resolved path (so a symlink into a forbidden folder is refused too) plus a substring ban.
    Every read is hashed; .pt files are aggregated per directory in the inventory."""

    def __init__(self, root, strict=False):
        self.root = os.path.realpath(root)
        pats = ALLOW_VAL + ([] if strict else ALLOW_TRAIN)
        self.files = [re.compile(re.escape(self.root) + '/' + p + r'\Z') for p in pats]
        self.dirs = [re.compile(re.escape(self.root) + '/' + p + r'\Z') for p in ALLOW_DIRS]
        self.inv = {}            # rel -> {'lines', 'bytes', 'sha256'}
        self.groups = {}         # reldir -> {'n', 'bytes', 'h': [(name, sha)]}
        self.symlinks = 0

    def path(self, rel):
        return os.path.join(self.root, rel)

    @staticmethod
    def show(rel):
        """a path for messages: a tf_none/<sample id>.pt name is a sample id, so only its folder is shown"""
        return os.path.dirname(rel) + '/(a .pt file)' if rel.endswith('.pt') else rel

    def _check(self, rel, pats, what):
        p = self.path(rel)
        if os.path.islink(p):
            self.symlinks += 1
        rp = os.path.realpath(p)
        low = rp.lower()
        bad = [f for f in FORBID if f in low]
        if bad:
            raise Stop(2, f'guard refused a {what} whose resolved path contains {bad[0]!r} (input {self.show(rel)})')
        if not any(c.match(rp) for c in pats):
            raise Stop(2, f'guard refused a {what} outside the allow-list (input {self.show(rel)})')
        return rp

    def exists(self, rel):
        return os.path.isfile(self.path(rel))

    def read(self, rel, group=None):
        rp = self._check(rel, self.files, 'file')
        try:
            with open(rp, 'rb') as f:
                data = f.read()
        except FileNotFoundError:
            raise Stop(3, f'missing input {self.show(rel)}') from None
        h = hashlib.sha256(data).hexdigest()
        if group is None:
            self.inv[rel] = {'lines': data.count(b'\n'), 'bytes': len(data), 'sha256': h}
        else:
            g = self.groups.setdefault(group, {'n': 0, 'bytes': 0, 'h': []})
            g['n'] += 1; g['bytes'] += len(data); g['h'].append((os.path.basename(rel), h))
        return data

    def text(self, rel):
        return self.read(rel).decode('utf-8')

    def jsonl(self, rel):
        out = []
        for line in io.StringIO(self.text(rel), newline=None):      # same line splitting as open(p, encoding='utf-8')
            if line.strip():
                out.append(json.loads(line))
        self.inv[rel]['records'] = len(out)
        return out

    def listdir(self, reldir):
        rp = self._check(reldir, self.dirs, 'directory')
        try:
            return sorted(n for n in os.listdir(rp) if n.endswith('.pt') and not n.startswith('.'))
        except FileNotFoundError:
            raise Stop(3, f'missing input folder {reldir}') from None

    def inventory_rows(self):
        rows = [(rel, v.get('records', v['lines']), v['bytes'], v['sha256']) for rel, v in sorted(self.inv.items())]
        for d, g in sorted(self.groups.items()):
            hh = hashlib.sha256(''.join(f'{a} {b}\n' for a, b in sorted(g['h'])).encode()).hexdigest()
            rows.append((d + '/*.pt', g['n'], g['bytes'], hh))
        return rows


# ====================================================================== labels (eyes_train.labels, eyes_guard.lab)
def head_label(parsed, head):
    """eyes_train.py:48-57 for one head: index in HEADS[head], or -1 (not stated or outside the head space)"""
    v = str(parsed.get(head)) if parsed.get(head) not in (None, '', []) else None
    cls = HEADS[head]
    if head == 'echo' and v is not None and v not in cls:
        v = '其他'
    if head == 'birads' and v == '6':
        v = '5'
    return cls.index(v) if v in cls else -1


def gen_code(parsed, head):
    """generated value: index, -1 not stated, -2 stated by the parser but outside the head space (shape 分叶)"""
    if parsed.get(head) in (None, '', []):
        return -1
    i = head_label(parsed, head)
    return i if i >= 0 else -2


def lab_frozen(parsed):
    """eyes_guard.lab: the frozen chain's category label (None if not in 2..6; 6 counts as 5)"""
    b = str(parsed.get('birads'))
    return None if b not in LV + ['6'] else min(LV.index(b) if b in LV else 5, 5)


def lv_gen(b):
    """fig_data2.lv"""
    s = re.sub(r'(bi-?rads|类|\s)', '', str(b or '').lower())
    return min(LV.index(s), 5) if s in LV else (5 if s == '6' else -1)


def load_parser(G):
    src = G.text(REL['parser'])
    mod = types.ModuleType('clinical_report_parser_v2')
    mod.__file__ = G.path(REL['parser'])
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)
    parse_report = mod.parse_report
    return lambda text: parse_report(text or '')                  # esd_lib.parse


# ====================================================================== constructions (reference implementation jointcp.py, folded in)
def kidx(n, level):
    """ceil((n + 1) * level) in exact arithmetic (level a Fraction)"""
    return math.ceil(Fraction(n + 1) * Fraction(level))


def kth_smallest(col, k):
    """k-th smallest (1-based) of a 1-d array, -inf/+inf outside 1..n"""
    if k > len(col):
        return math.inf
    if k < 1:
        return -math.inf
    return float(np.partition(np.asarray(col, float), k - 1)[k - 1])


def per_field_level(S, level):
    """thresholds at the ceil((n+1) level)-th smallest score of each column (unstated = -inf counts as the lowest)"""
    n, K = S.shape
    k = kidx(n, level)
    return np.array([kth_smallest(S[:, j], k) for j in range(K)]), k


def lower_ranks(S):
    """L[i, j] = 1 + #{m : S[m, j] < S[i, j]} (ties share the lowest rank; -inf entries get rank 1)"""
    n, K = S.shape
    L = np.empty((n, K), dtype=np.int64)
    for j in range(K):
        srt = np.sort(S[:, j])
        L[:, j] = 1 + np.searchsorted(srt, S[:, j], side='left')
    return L


def maxrank_khat(S, delta):
    """k_hat = the k*-th smallest of M_i = max_j L_ij, k* = ceil((n+1)(1-delta)); None if k* > n"""
    n, K = S.shape
    kstar = kidx(n, 1 - Fraction(delta))
    if n == 0 or kstar > n:
        return None, kstar
    M = lower_ranks(S).max(1)
    return int(np.partition(M, kstar - 1)[kstar - 1]), kstar


def maxrank_plus(S, delta):
    """corrected common-level copula: tau_j = the (k_hat + 1)-th smallest score of column j (exact joint coverage)"""
    kh, _ = maxrank_khat(S, delta)
    if kh is None:
        return np.full(S.shape[1], math.inf), None
    return np.array([kth_smallest(S[:, j], kh + 1) for j in range(S.shape[1])]), kh + 1


def maxrank_raw(S, delta, rng):
    """Messoudi et al. 2021 common-level empirical copula = Timans et al. 2025 Alg. 2: calibration-only ranks (jitter breaks
    ties), r_max = k*-th smallest row maximum, threshold = r_max-th smallest score per column. Not exact in finite samples."""
    n, K = S.shape
    kstar = kidx(n, 1 - Fraction(delta))
    J = S + 1e-9 * rng.random(S.shape)
    if n == 0 or kstar > n:
        return np.full(K, math.inf), None
    R = np.argsort(np.argsort(J, 0, kind='stable'), 0, kind='stable') + 1
    R = np.where(np.isneginf(S), 0, R)
    rmax = int(np.sort(R.max(1))[kstar - 1])
    return np.array([kth_smallest(S[:, j], rmax) for j in range(K)]), rmax


def twosplit(S, groups, delta, rng):
    """Sun & Yu 2024 style, split by group (patient): ECDFs of each column on half D1, the scalar max of the ECDF values
    calibrated by split conformal on D2. Exact (D2 is ordinary split conformal on a fixed score). Returns per-field
    score thresholds equivalent to the rule: covered iff F_j(s_j) <= q for every stated j."""
    up = np.unique(groups)
    perm = rng.permutation(up)
    in1 = np.isin(groups, perm[: len(up) // 2])
    S1, S2 = S[in1], S[~in1]
    n1, n2, K = len(S1), len(S2), S.shape[1]
    srt = [np.sort(S1[:, j]) for j in range(K)]
    U = np.stack([np.where(np.isneginf(S2[:, j]), -1.0, np.searchsorted(srt[j], S2[:, j], side='left') / (n1 + 1.0))
                  for j in range(K)], 1)
    V = U.max(1)
    k = kidx(n2, 1 - Fraction(delta))
    q = math.inf if (n2 == 0 or k > n2) else float(np.partition(V, k - 1)[k - 1])
    if not math.isfinite(q):
        return np.full(K, math.inf), q
    c = int(math.floor(q * (n1 + 1) + 1e-9))
    tau = np.array([(-math.inf if c < 0 else (math.inf if c + 1 > n1 else float(srt[j][c]))) for j in range(K)])
    return tau, q


def thresholds(method, S, delta, rng=None):
    """returns (tau, order-statistic index used per field or None)"""
    K = S.shape[1]
    d = Fraction(delta)
    if method == 'per_field':
        return per_field_level(S, 1 - d)
    if method == 'bonferroni':
        return per_field_level(S, 1 - d / K)
    if method == 'sidak':                 # used by the local synthetic tests only (not distribution-free)
        return per_field_level(S, (1 - float(d)) ** (1.0 / K))
    if method == 'raw_copula':
        return maxrank_raw(S, delta, rng)
    if method == 'copula':
        return maxrank_plus(S, delta)
    raise ValueError(method)


def lac_scores(P):
    """(n, C) -> score of every value: 0 for the mode (argmax, first on ties), 1 - p otherwise"""
    S = 1.0 - P
    S[np.arange(len(P)), P.argmax(1)] = 0.0
    return S


def nested_scores(P, force_mode):
    """eyes_guard.nested_scores, vectorised with the same additions in the same order (bitwise equal); with force_mode
    the mode's score is 0 (xi-tilde), so {y : xi-tilde <= t} = I_1 u {y : xi <= t} for t >= 0"""
    n, C = P.shape
    S = np.zeros((n, C))
    ar = np.arange(n)
    lo = P.argmax(1).copy(); hi = lo.copy(); m = P[ar, lo].copy()
    S[ar, lo] = 0.0 if force_mode else m
    for _ in range(C - 1):
        can_l = lo > 0; can_h = hi < C - 1
        pl = np.where(can_l, P[ar, np.maximum(lo - 1, 0)], -1.0)
        ph = np.where(can_h, P[ar, np.minimum(hi + 1, C - 1)], -1.0)
        left = can_l & (~can_h | (pl >= ph))
        lo = np.where(left, lo - 1, lo); hi = np.where(left, hi, hi + 1)
        add = np.where(left, P[ar, lo], P[ar, hi])
        m = m + add
        S[ar, np.where(left, lo, hi)] = m
    return S


def nested_scores_loop(pg):
    """eyes_guard.py:53-64 verbatim (selftest reference)"""
    n = len(pg); s = np.zeros((n, 6))
    for i in range(n):
        p = pg[i]; lo = hi = int(p.argmax()); m = p[lo]; s[i, lo] = m
        while lo > 0 or hi < 5:
            left = lo > 0 and (hi == 5 or p[lo - 1] >= p[hi + 1])
            if left:
                lo -= 1; m += p[lo]; s[i, lo] = m
            else:
                hi += 1; m += p[hi]; s[i, hi] = m
    return s


def conformal_q_frozen(scores, alpha):
    """eyes_guard.conformal_q (its own float formula, to reproduce the frozen threshold exactly)"""
    n = len(scores); k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else float(np.sort(scores)[k - 1])


def guard_sets_frozen(s, q, pg):
    """eyes_guard.guard_sets"""
    ins = s <= q + 1e-12
    ins[np.arange(len(pg)), pg.argmax(1)] = True
    return ins


def decide(P, ins=None):
    """eyes_guard.decide"""
    c = P @ COST
    if ins is not None:
        c = np.where(ins, c, np.inf)
    return c.argmin(1)


def make_sets(Sall, tau, nest_q=None, fields=None):
    """masks per field: {v : s_j(X, v) <= max(tau_j, 0) + 1e-12}; the category threshold is raised to nest_q (J1 nesting of
    Gamma_delta: on the mode-forced score Gamma_delta = {y : xi-tilde <= qhat}); fields = column index of each tau"""
    fields = list(range(len(tau))) if fields is None else fields
    out = {}
    for j, t in zip(fields, tau):
        t = max(float(t), 0.0)
        if j == 0 and nest_q is not None:
            t = max(t, float(nest_q))
        out[j] = Sall[j] <= t + 1e-12
    return out


def covered(masks, Y, fields):
    """joint coverage indicator over the stated fields, and eligibility (>= 1 stated field)"""
    n = len(Y); cov = np.ones(n, bool); elig = np.zeros(n, bool); ar = np.arange(n)
    for j in fields:
        st = Y[:, j] >= 0
        hit = masks[j][ar, np.where(st, Y[:, j], 0)]
        cov &= ~st | hit; elig |= st
    return cov, elig


def bits_of(masks, fields):
    return np.sum([np.log2(masks[j].sum(1)) for j in fields], 0)


def category_hull(masks_list):
    """smallest interval of categories containing the union of the given (n, 6) masks"""
    U = np.zeros_like(masks_list[0])
    for M in masks_list:
        U |= M
    idx = np.arange(U.shape[1])[None, :]
    lo = np.where(U, idx, 99).min(1); hi = np.where(U, idx, -1).max(1)
    return (idx >= lo[:, None]) & (idx <= hi[:, None])


def licence(G, masks, targets):
    """partial licence: a stated generated value outside its set becomes the target (the most probable value in the set). A
    value the parser states outside the head space (-2: shape 分叶) lies outside every Gamma_j(X), which is a subset of the head
    space, so it is licensed in the same way (review 11-08, must-fix 1, option A: Proposition (a), (b), (d) then hold as
    written). An unstated field (-1) stays unstated. G (n, 7) codes for fields 1..7; returns (licensed codes, out-of-set mask)."""
    L = G.copy(); oos = np.zeros(G.shape, bool); ar = np.arange(len(G))
    for c, j in enumerate(range(1, K8)):
        g = G[:, c]; st = g != -1
        ins = (g >= 0) & masks[j][ar, np.where(g >= 0, g, 0)]       # test g >= 0 first: -2 would index the last column
        bad = st & ~ins
        L[bad, c] = targets[j][bad]; oos[:, c] = bad
    return L, oos


# ====================================================================== statistics helpers
class Pat:
    """patient grouping for case-level arrays (validation: the manifest patient_id, 226 groups)"""

    def __init__(self, pids):
        self.up, self.inv = np.unique(np.asarray(pids), return_inverse=True)
        self.n = len(self.up)

    def sums(self, x):
        x = np.asarray(x, float)
        if x.ndim == 1:
            return np.bincount(self.inv, weights=x, minlength=self.n)
        return np.stack([np.bincount(self.inv, weights=x[:, c], minlength=self.n) for c in range(x.shape[1])], 1)


def boot_weights(rng, npat, B):
    return rng.multinomial(npat, np.full(npat, 1.0 / npat), size=B).astype(float)


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def ratio_boot(W, num_p, den_p):
    with np.errstate(invalid='ignore', divide='ignore'):
        return (W @ num_p) / (W @ den_p)


def rank_avg(x):
    """average ranks (1-based) with ties averaged (scipy-free Spearman)"""
    x = np.asarray(x, float); n = len(x)
    order = np.argsort(x, kind='mergesort'); xs = x[order]
    start = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]]); cnt = np.diff(np.r_[start, n])
    r = np.empty(n); r[order] = np.repeat(start + (cnt - 1) / 2.0 + 1.0, cnt)
    return r


def spearman(a, b):
    if len(a) < 3:
        return math.nan
    ra, rb = rank_avg(a), rank_avg(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def mf1(pairs):
    """fig_data2.mf1 verbatim: labels = reference values present; a None prediction counts as wrong"""
    labs = sorted({r for r, _ in pairs})
    f = []
    for L in labs:
        tp = sum(r == L and p == L for r, p in pairs); fp = sum(r != L and p == L for r, p in pairs); fn = sum(r == L and p != L for r, p in pairs)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else np.nan


def kappa7(pairs):
    """esd_lib.kappa verbatim (7 classes 2..6, weights (i - j)^2 / 36)"""
    k = len(ORD); O = np.zeros((k, k))
    for a, b in pairs:
        O[a, b] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)]); E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    return 1 - (W * O).sum() / (W * E).sum() if O.sum() and (W * E).sum() else float('nan')


def f1_from_conf(conf):
    """macro-F1 from confusion counts (..., C, C+1) (last column = unstated or out-of-head-space, always wrong); labels with
    no reference case are left out, as fig_data2.mf1 does"""
    C = conf.shape[-2]
    tp = np.stack([conf[..., c, c] for c in range(C)], -1)
    ref_n = conf.sum(-1)
    pred_n = np.stack([conf[..., :, c].sum(-1) for c in range(C)], -1)
    fn = ref_n - tp; fp = pred_n - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    present = ref_n > 0
    with np.errstate(invalid='ignore'):
        return np.where(present.any(-1), (f * present).sum(-1) / np.maximum(present.sum(-1), 1), np.nan)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if math.isnan(v):
            return None
        if math.isinf(v):
            return 'inf' if v > 0 else '-inf'
        return v
    return x


def fnum(x, d=3):
    return 'nan' if x is None or (isinstance(x, float) and not math.isfinite(x)) else f'{x:.{d}f}'


def fci(c, d=3):
    return '[' + ','.join(fnum(v, d) for v in c) + ']'


# ====================================================================== loading
def norm(p):
    """lce_pre.load_glasses: clip at 1e-6 and renormalise"""
    a = np.clip(np.asarray(p, float), 1e-6, 1)
    return a / a.sum()


def check_probs(q):
    pr = q.get('probs')
    if not isinstance(pr, dict):
        return False
    return all(isinstance(pr.get(f), list) and len(pr[f]) == n for f, n in zip(FIELDS, NVAL))


class Data:
    pass


def load_inputs(G, strict, need_pt=True, quick=False):
    """everything the job reads; raises Stop(2) on a foreign id, Stop(3) on missing or malformed required input"""
    D = Data(); D.strict = strict; D.missing = []; D.optional_missing = []
    parse = load_parser(G); D.parse = parse
    D.parser_sha = G.inv[REL['parser']]['sha256']
    # manifests
    rows_v = G.jsonl(REL['man_val'])
    D.val_all_ids = {str(r['sample_id']) for r in rows_v}
    D.va_list = [r for r in rows_v if r.get('image_path')]
    D.VA = {str(r['sample_id']): r for r in D.va_list}
    D.ref_va = {i: parse(r.get('reference_report')) for i, r in D.VA.items()}
    D.n_val_rows = len(rows_v)
    if not strict:
        rows_t = G.jsonl(REL['man_train'])
        D.train_all_ids = {str(r['sample_id']) for r in rows_t}
        if D.train_all_ids & D.val_all_ids:
            raise Stop(3, f'train and val manifests share {len(D.train_all_ids & D.val_all_ids)} sample ids')
        D.tr_list = [r for r in rows_t if r.get('image_path')]
        D.TR = {str(r['sample_id']): r for r in D.tr_list}
        D.ref_tr = {i: parse(r.get('reference_report')) for i, r in D.TR.items()}
        D.n_train_rows = len(rows_t)
    # verifier
    bad = {}; D.gtr = {}; D.gtr_fold = {}; D.dup_tf = 0; vv = {}; D.pvk = [dict() for _ in range(5)]
    for k in range(5):
        if not strict:
            rel = rel_tf(k)
            if not G.exists(rel):
                raise Stop(3, f'missing verifier file {rel} (GPU fallback, spec section 17)')
            foreign = 0
            for q in G.jsonl(rel):
                if not check_probs(q):
                    bad[rel] = bad.get(rel, 0) + 1; continue
                sid = str(q['sid'])
                if sid not in D.train_all_ids:
                    foreign += 1; continue
                if sid in D.gtr:
                    D.dup_tf += 1
                D.gtr[sid] = {f: norm(q['probs'][f]) for f in FIELDS}; D.gtr_fold[sid] = k
            if foreign:
                raise Stop(2, f'{rel}: {foreign} ids not in train.jsonl')
        rel = rel_va(k)
        if not G.exists(rel):
            raise Stop(3, f'missing verifier file {rel} (GPU fallback, spec section 17)')
        foreign = 0
        for q in G.jsonl(rel):
            if not check_probs(q):
                bad[rel] = bad.get(rel, 0) + 1; continue
            sid = str(q['sid'])
            if sid not in D.val_all_ids:
                foreign += 1; continue
            vv.setdefault(sid, []).append(q)
            D.pvk[k][sid] = {f: norm(q['probs'][f]) for f in FIELDS}
        if foreign:
            raise Stop(2, f'{rel}: {foreign} ids not in val.jsonl')
    if bad:
        raise Stop(3, 'verifier lines without full 8-head probs: ' + ', '.join(f'{os.path.dirname(r).split("/")[-1]}/{os.path.basename(r)} {n}' for r, n in sorted(bad.items()))
                   + ' (GPU fallback, spec section 17)')
    D.pva = {sid: {f: norm(np.mean([np.asarray(q['probs'][f], float) for q in L], 0)) for f in FIELDS} for sid, L in vv.items()}
    D.n_val_lines = {sid: len(L) for sid, L in vv.items()}
    D.metrics = {}
    for k in range(5):
        rel = rel_metrics(k)
        if G.exists(rel):
            try:
                D.metrics[k] = json.loads(G.text(rel))
            except ValueError:
                D.optional_missing.append(rel)
        else:
            D.optional_missing.append(rel)
    # decodes
    D.gen = {'sm': {}, 'deployed': {}, 'chain': {}}
    for model in ('sm', 'deployed', 'chain'):
        for s in SEEDS:
            for c in (('none',) if model == 'chain' else CONDS):
                rel = rel_gen(model, s, c)
                if not G.exists(rel):
                    (D.optional_missing if (c == 'f_size' or model == 'deployed') else D.missing).append(rel); continue
                d = {}
                for r in G.jsonl(rel):
                    d[str(r['sample_id'])] = r
                foreign = sum(1 for i in d if i not in D.val_all_ids)
                if foreign:
                    raise Stop(2, f'{rel}: {foreign} sample ids not in val.jsonl')
                D.gen[model].setdefault(s, {})[c] = d
    # chain tf_none
    D.tf = {}; D.tf_count = {}
    for s in SEEDS:
        reldir = rel_tfdir(s)
        if not os.path.isdir(G.path(reldir)):
            D.missing.append(reldir); continue
        names = G.listdir(reldir)
        D.tf_count[s] = len(names)
        if not names:
            D.missing.append(reldir); continue
        if not need_pt:
            continue
        torch = _torch()
        recs = {}
        for nm in names:
            data = G.read(reldir + '/' + nm, group=reldir)
            rec = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
            sid = str(rec['sample_id'])
            if sid not in D.val_all_ids:
                raise Stop(2, f'{reldir}: a .pt file whose sample id is not in val.jsonl')
            recs[sid] = ({c: np.asarray(v, float) for c, v in rec['q6'].items()}, dict(rec.get('verdict') or {}))
        D.tf[s] = recs
    if D.missing:
        raise Stop(3, f'{len(D.missing)} required inputs missing, first {D.missing[0]}')
    return D


def _torch():
    try:
        import torch
    except Exception as e:                       # pragma: no cover
        raise Stop(3, f'torch is needed to read the chain tf_none files: {e!r}'[:200])
    torch.set_num_threads(1)
    return torch


# ====================================================================== derived arrays
def prepare(D):
    """validation ids, labels, verifier arrays, scores; frozen Gamma_delta and training calibration rows"""
    D.vids = [i for i in sorted(D.VA) if i in D.pva]
    D.n_val_noprobs = len(D.VA) - len(D.vids)
    n = len(D.vids)
    D.Yv = np.array([[head_label(D.ref_va[i], f) for f in FIELDS] for i in D.vids], dtype=np.int64).reshape(n, K8)
    D.pidv = [str(D.VA[i].get('patient_id') or i) for i in D.vids]
    D.patv = Pat(D.pidv)
    D.Pv = [np.array([D.pva[i][f] for i in D.vids]) for f in FIELDS]
    D.SallV = [nested_scores(D.Pv[0], True)] + [lac_scores(D.Pv[j]) for j in range(1, K8)]
    D.Sv = calib_matrix(D.SallV, D.Yv)
    D.modes = [P.argmax(1) for P in D.Pv]
    D.ylab_frozen = [lab_frozen(D.ref_va[i]) for i in D.vids]
    if not D.strict:
        # p_tr of Eq. (ccd): eyes_guard.Ctx over the training list (rows with image), +1 per category
        ytr = [lab_frozen(D.parse(r.get('reference_report'))) for r in D.tr_list]
        ok = [y for y in ytr if y is not None]
        prior = np.bincount(np.array(ok, dtype=np.int64), minlength=6) + 1.0; D.prior = prior / prior.sum()
        # frozen threshold: training rows (held-out fold model) with a category, non-forced nested score
        T = [s for s in D.gtr if s in D.TR and lab_frozen(D.ref_tr[s]) is not None]
        st = nested_scores(np.array([D.gtr[s]['birads'] for s in T]), False); yt = np.array([lab_frozen(D.ref_tr[s]) for s in T])
        D.n_cal_frozen = len(T)
        D.qhat = conformal_q_frozen(st[np.arange(len(yt)), yt], DELTA_FROZEN)
        # Design A calibration rows: every out-of-fold training row in the training list
        D.cids = [s for s in D.gtr if s in D.TR]
        D.Ytr = np.array([[head_label(D.ref_tr[s], f) for f in FIELDS] for s in D.cids], dtype=np.int64).reshape(len(D.cids), K8)
        D.pid_tr = np.array([str(D.TR[s].get('patient_id') or s) for s in D.cids])
        D.fold_tr = np.array([D.gtr_fold[s] for s in D.cids])
        Ptr = [np.array([D.gtr[s][f] for s in D.cids]) for f in FIELDS]
        Sall_tr = [nested_scores(Ptr[0], True)] + [lac_scores(Ptr[j]) for j in range(1, K8)]
        D.Str = calib_matrix(Sall_tr, D.Ytr)
        # frozen Gamma_delta on validation (fig_data2.py:85-88) and the mode-forced form
        st_v = nested_scores(D.Pv[0], False)
        D.gamma = guard_sets_frozen(st_v, D.qhat, D.Pv[0])
        D.gamma_forced = D.SallV[0] <= D.qhat + 1e-12


def calib_matrix(Sall, Y):
    n = len(Y); S = np.full((n, K8), -np.inf); ar = np.arange(n)
    for j in range(K8):
        st = Y[:, j] >= 0
        S[st, j] = Sall[j][ar[st], Y[st, j]]
    return S


def gen_codes(D, model, s, c):
    """(present (n,), codes (n, 7)) aligned to D.vids; codes -1 unstated, -2 outside the head space (cached)"""
    cache = D.__dict__.setdefault('codes_cache', {})
    if (model, s, c) in cache:
        return cache[(model, s, c)]
    d = D.gen[model].get(s, {}).get(c)
    if d is None:
        cache[(model, s, c)] = None
        return None
    n = len(D.vids); pres = np.zeros(n, bool); G = np.full((n, K8 - 1), -1, np.int64)
    for ix, i in enumerate(D.vids):
        r = d.get(i)
        if r is None:
            continue
        pres[ix] = True
        txt = (r.get('generated_report') or r.get('findings', '')) if model == 'chain' else r.get('generated_report', '')
        p = D.parse(txt)
        G[ix] = [gen_code(p, f) for f in DESC]
    cache[(model, s, c)] = (pres, G)
    return pres, G


# ====================================================================== V0
def v0(D, G, res):
    stated = {'train': {}, 'val': {}}; oohs = {'train': {}, 'val': {}}
    for f_i, f in enumerate(FIELDS):
        stated['val'][f] = int((D.Yv[:, f_i] >= 0).sum())
        oohs['val'][f] = int(sum(1 for i in D.vids if D.ref_va[i].get(f) not in (None, '', []) and head_label(D.ref_va[i], f) < 0))
        if not D.strict:
            stated['train'][f] = int((D.Ytr[:, f_i] >= 0).sum())
            oohs['train'][f] = int(sum(1 for s in D.cids if D.ref_tr[s].get(f) not in (None, '', []) and head_label(D.ref_tr[s], f) < 0))
    res['stated'] = stated; res['out_of_head_space'] = oohs
    m = res['meta']
    m['inputs'] = {r: {'lines': a, 'bytes': b, 'sha256': h} for r, a, b, h in G.inventory_rows()}
    m['symlinked_inputs'] = G.symlinks
    m['parser_sha256'] = D.parser_sha; m['parser_same_as_1105'] = D.parser_sha == PARSER_SHA_1105
    m['n_val'] = len(D.vids); m['n_val_rows_manifest'] = D.n_val_rows; m['n_val_without_probs'] = D.n_val_noprobs
    m['n_val_patients'] = D.patv.n
    m['val_lines_per_case'] = sorted(set(D.n_val_lines.values()))
    m['optional_missing'] = D.optional_missing
    if not D.strict:
        m['n_cal_A'] = len(D.cids); m['n_cal_A_patients'] = int(len(np.unique(D.pid_tr))); m['n_cal_frozen'] = D.n_cal_frozen
        m['n_train_rows_manifest'] = D.n_train_rows; m['dup_trainfold_rows'] = D.dup_tf; m['qhat_frozen'] = D.qhat
        m['trainfold_rows_per_fold'] = [int((D.fold_tr == k).sum()) for k in range(5)]
    gc = {mo: {s: {c: len(v) for c, v in D.gen[mo].get(s, {}).items()} for s in SEEDS} for mo in D.gen}
    m['decodes'] = gc; m['tf_none'] = D.tf_count
    say(f'V0 inputs: val {len(D.vids)} cases ({D.patv.n} patients, {D.n_val_noprobs} without probs)'
        + ('' if D.strict else f' | calibration A {len(D.cids)} rows ({m["n_cal_A_patients"]} patients), frozen n_cal {D.n_cal_frozen}, dup {D.dup_tf}')
        + f' | parser {D.parser_sha[:8]} ({"= 11-05 copy" if m["parser_same_as_1105"] else "DIFFERS from 11-05 copy"}) | symlinks {G.symlinks}')
    say('V0 stated ' + ('val' if D.strict else 'train/val') + ': ' + ' '.join(
        f'{f[:5]} {"" if D.strict else str(stated["train"][f]) + "/"}{stated["val"][f]}' for f in FIELDS)
        + ' | outside head space val: ' + ' '.join(f'{f[:5]} {oohs["val"][f]}' for f in FIELDS if oohs['val'][f]))


# ====================================================================== V6 regression
def v6(D, ref, res):
    """returns True if every pre-registered check passes"""
    out = res['regression'] = {}
    ok_all = True
    if D.strict:
        out['note'] = 'strict mode: V6a, V6c, V6d need training files and are not run; C3 not checkable'
    else:
        # ---- V6a frozen Gamma_delta (fig_data2.py:200-206)
        y = D.ylab_frozen; sz = D.gamma.sum(1)
        ids = [ix for ix, v in enumerate(y) if v is not None]
        cov = round(float(np.mean([D.gamma[ix, y[ix]] for ix in ids])), 3) if ids else None
        hist = [int(sum(sz[ix] == j for ix in ids)) for j in range(1, 7)]
        msz = float(np.mean([sz[ix] for ix in ids])) if ids else math.nan
        r_all = ref['coverage']['all']; ref_msz = sum((j + 1) * h for j, h in enumerate(r_all['size_hist'])) / max(r_all['n'], 1)
        pa = cov == r_all['coverage'] and hist == r_all['size_hist'] and len(ids) == r_all['n'] and round(msz, 2) == round(ref_msz, 2)
        per = {}; pc_ok = True
        for k in range(6):
            idk = [ix for ix in ids if y[ix] == k]
            if not idk:
                continue
            e = {'n': len(idk), 'coverage': round(float(np.mean([D.gamma[ix, k] for ix in idk])), 3),
                 'size_hist': [int(sum(sz[ix] == j for ix in idk)) for j in range(1, 7)]}
            per[LV[k]] = e
            pc_ok &= (LV[k] in ref['coverage'] and e == ref['coverage'][LV[k]])
        pc_ok &= set(per) == {k for k in ref['coverage'] if k != 'all'}
        out['frozen_set'] = {'coverage': cov, 'mean_size': msz, 'size_hist': hist, 'n': len(ids), 'qhat': D.qhat,
                             'n_cal': D.n_cal_frozen, 'per_class': per, 'per_class_pass': bool(pc_ok), 'pass': bool(pa and pc_ok)}
        say(f'V6a frozen set: coverage {fnum(cov)} mean size {fnum(msz, 2)} hist {hist} n {len(ids)} | per class '
            f'{"same" if pc_ok else "DIFFERENT"} | qhat {D.qhat:.4f} n_cal {D.n_cal_frozen} | {"PASS" if pa and pc_ok else "FAIL"}')
        ok_all &= bool(pa and pc_ok)
    # ---- V6b descriptor F1 in the parser space (fig_data2.py:95-97, :165-166)
    ref_p = {i: D.ref_va[i] for i in D.vids}

    def desc_f1(model, s, c):
        d = D.gen[model].get(s, {}).get(c)
        if d is None:
            return None
        rows = {i: D.parse(r.get('generated_report', '')) for i, r in d.items() if i in D.VA}
        return {k: round(mf1([(D.ref_va[i].get(k), rows[i].get(k)) for i in rows if D.ref_va[i].get(k)]), 4) for k in DESC}

    def cmp_cells(got, want):
        n = bad = 0; md = 0.0
        for c, per in want.items():
            for k, lst in per.items():
                for si, v in enumerate(lst):
                    n += 1
                    g = got.get(c, {}).get(k, [None] * 3)[si] if got.get(c) else None
                    if g is None or (isinstance(g, float) and math.isnan(g)):
                        bad += 1; md = math.inf; continue
                    md = max(md, abs(g - v)); bad += g != v
        return n, bad, md
    got_sm = {c: {k: [] for k in DESC} for c in JUDGED}
    for c in JUDGED:
        for s in SEEDS:
            f = desc_f1('sm', s, c)
            for k in DESC:
                got_sm[c][k].append(None if f is None else f[k])
    n, bad, md = cmp_cells(got_sm, ref['sm_desc_f1_seed'])
    out['sm_desc_f1'] = {'cells': n, 'mismatch': bad, 'max_abs_diff': md, 'got': got_sm, 'pass': bad == 0}
    say(f'V6b SM descriptor F1 vs fig_data2: {n - bad}/{n} cells, max |diff| {fnum(md, 4)} | {"PASS" if bad == 0 else "FAIL"}')
    ok_all &= bad == 0
    D.sm_f1_parser = got_sm
    # extras (flag only): deployed and chain descriptor F1
    ex = {}
    got_dep = {c: {k: [] for k in DESC} for c in JUDGED}
    for c in JUDGED:
        for s in SEEDS:
            f = desc_f1('deployed', s, c)
            for k in DESC:
                got_dep[c][k].append(None if f is None else f[k])
    nd, badd, mdd = cmp_cells(got_dep, ref['deployed_desc_f1_seed'])
    ex['deployed_desc_f1'] = {'cells': nd, 'mismatch': badd, 'max_abs_diff': mdd, 'pass': badd == 0}
    res['flags'] = {'deployed_regression_pass': badd == 0}
    out['extra'] = ex
    # ---- V6c chain + image prior decisions (fig_data2.py:98-122, :129-139)
    if D.strict:
        say(f'V6b+ deployed descriptor F1 {nd - badd}/{nd} (extra) | V6a/V6c/V6d not run (strict mode)')
        return ok_all
    vix = {i: ix for ix, i in enumerate(D.vids)}
    sets = {i: D.gamma[vix[i]][None, :] for i in D.vids}
    pgv = {i: D.Pv[0][vix[i]] for i in D.vids}
    Q = {}
    for s in SEEDS:
        for sid, (q6, ver) in D.tf.get(s, {}).items():
            if sid not in D.VA or sid not in sets:
                continue
            for c, q in q6.items():
                if c in QKEY:
                    Q.setdefault(s, {}).setdefault(QKEY[c], {})[sid] = q / q.sum()
    D.Q = Q

    def chain_pred(s, c, beta):
        o = {}
        for i, q in Q[s][c].items():
            b = np.clip(np.log(np.clip(pgv[i], 1e-6, 1) / D.prior), -np.log(10.0), np.log(10.0)); v = q * np.exp(beta * b); v /= v.sum()
            o[i] = int(decide(v[None], sets[i])[0])
        return o
    D.chain_pred = chain_pred
    good = True; got = {}; md = 0.0; ncell = nbad = 0; extra_ok = True
    for name, beta, key in (('chain_ccd', BETA_CCD, 'chain_ccd'), ('chain_beta0', 0.0, 'chain_beta0')):
        got[name] = {}
        for c in JUDGED:
            ks, fl = [], []
            for s in SEEDS:
                if s not in Q or c not in Q[s] or 'none' not in Q[s]:
                    ks.append(None); fl.append(None); continue
                Gd = chain_pred(s, c, beta); O = chain_pred(s, 'none', beta)
                idx = [i for i in Gd if Gd[i] >= 0]
                kp = [(ORD.index(D.ref_va[i].get('birads')), ORD.index(LV[Gd[i]])) for i in idx if D.ref_va[i].get('birads') in ORD]
                ks.append(round(kappa7(kp), 4))
                w = [Gd[i] != O[i] for i in D.vids if i in Gd and i in O and Gd[i] >= 0 and O[i] >= 0]
                fl.append(round(100 * float(np.mean(w)), 2) if w else None)
            got[name][c] = {'kappa_seed': ks}
            if c != 'none':
                got[name][c]['flips_seed'] = fl
            for kk, lst in got[name][c].items():
                want = ref[key][c][kk]
                for g, v in zip(lst, want):
                    bad_ = g is None or g != v
                    if name == 'chain_ccd':
                        ncell += 1; nbad += bad_; md = max(md, math.inf if g is None else abs(g - v))
                    else:
                        extra_ok &= not bad_
    good = nbad == 0
    out['chain_ccd'] = {'kappa_seed': {c: got['chain_ccd'][c]['kappa_seed'] for c in JUDGED},
                        'flips_seed': {c: got['chain_ccd'][c]['flips_seed'] for c in ('nometa', 'swap')},
                        'cells': ncell, 'mismatch': nbad, 'max_abs_diff': md, 'pass': good}
    ex['chain_beta0'] = {'got': got['chain_beta0'], 'pass': bool(extra_ok)}
    say(f'V6c chain+CCD kappa/flips vs fig_data2: {ncell - nbad}/{ncell} cells, max |diff| {fnum(md, 4)} | {"PASS" if good else "FAIL"}'
        f' ; chain beta 0 (extra) {"same" if extra_ok else "DIFFERENT"}')
    ok_all &= good
    # extra: chain descriptor F1 on the tf_none ids (fig_data2.py:98-99, :108-110)
    got_ch = {k: [] for k in DESC}
    for s in SEEDS:
        g = D.gen['chain'].get(s, {}).get('none')
        if g is None or s not in Q or 'none' not in Q[s]:
            for k in DESC:
                got_ch[k].append(None)
            continue
        fd = {i: D.parse(g[i].get('generated_report') or g[i].get('findings', '')) for i in g if i in D.VA}
        ids = list(Q[s]['none'])
        for k in DESC:
            got_ch[k].append(round(mf1([(D.ref_va[i].get(k), fd.get(i, {}).get(k)) for i in ids if D.ref_va[i].get(k)]), 4))
    nc, badc, mdc = cmp_cells({'none': got_ch}, {'none': ref['chain_desc_f1_seed']})
    ex['chain_desc_f1'] = {'cells': nc, 'mismatch': badc, 'max_abs_diff': mdc, 'pass': badc == 0}
    res['flags']['chain_regression_pass'] = badc == 0
    say(f'V6b+ extra checks (flag only): deployed descriptor F1 {nd - badd}/{nd}, chain descriptor F1 {nc - badc}/{nc}'
        f' | {"PASS" if badd == 0 and badc == 0 else "FLAGGED"}')
    # ---- V6d nesting
    tau, _ = thresholds('copula', D.Str[(D.Str > -np.inf).any(1)], PRIMARY)
    J1 = make_sets(D.SallV, tau, D.qhat)
    inside = int(np.all(D.gamma <= J1[0], 1).sum())
    same = int(np.all(D.gamma == D.gamma_forced, 1).sum())
    nb = len(D.vids)
    pd = inside == nb and same == nb
    out['nesting'] = {'tau0_J1': float(tau[0]), 'qhat_frozen': D.qhat, 'max_binding': bool(tau[0] < D.qhat),
                      'frozen_inside_joint': inside, 'mode_forced_equals_frozen_rule': same, 'n': nb, 'pass': pd}
    say(f'V6d nesting: tau0 J1 {tau[0]:.4f} vs qhat {D.qhat:.4f} (max binds: {"yes" if tau[0] < D.qhat else "no"}) | Gamma_delta '
        f'inside Gamma_0 {inside}/{nb} | mode-forced = frozen rule {same}/{nb} | {"PASS" if pd else "FAIL"}')
    ok_all &= pd
    return bool(ok_all)


# ====================================================================== Design A (V1, V1-diff, V2, V3)
METHODS_A = ('per_field', 'bonferroni', 'raw_copula', 'copula_J1', 'copula_J2', 'bonferroni_J2', 'two_split')


def method_sets(D, method, S_cal, groups_cal, delta, rngs, nest=True):
    """thresholds on S_cal (n x 8) and the validation sets; returns (masks dict 0..7, info)"""
    q = D.qhat if (nest and not D.strict) else None
    if method in ('copula_J2', 'bonferroni_J2'):
        Sd = S_cal[:, 1:]
        el = (Sd > -np.inf).any(1)
        tau, kk = thresholds('copula' if method == 'copula_J2' else 'bonferroni', Sd[el], delta)
        masks = make_sets(D.SallV, tau, fields=list(range(1, K8)))
        masks[0] = D.gamma.copy() if not D.strict else np.ones_like(D.SallV[0], bool)
        return masks, {'tau': {FIELDS[j + 1]: tau[j] for j in range(K8 - 1)}, 'index': kk, 'n_cal': int(el.sum()),
                       'level': (kk / el.sum()) if kk else None, 'fields': list(range(1, K8))}
    el = (S_cal > -np.inf).any(1)
    S = S_cal[el]
    if method == 'two_split':
        reps = []
        for _ in range(20):
            tau, qq = twosplit(S, groups_cal[el], delta, rngs['twosplit'])
            reps.append(tau)
        return [make_sets(D.SallV, t, q) for t in reps], {'tau_reps': reps, 'n_cal': int(el.sum()), 'fields': list(range(K8))}
    base = {'per_field': 'per_field', 'bonferroni': 'bonferroni', 'raw_copula': 'raw_copula', 'copula_J1': 'copula'}[method]
    tau, kk = thresholds(base, S, delta, rngs.get('jitter'))
    masks = make_sets(D.SallV, tau, q)
    return masks, {'tau': {FIELDS[j]: tau[j] for j in range(K8)}, 'index': kk, 'n_cal': int(len(S)),
                   'level': (kk / len(S)) if kk else None, 'fields': list(range(K8)), 'tau_vec': tau}


def readout(D, masks, fields, W):
    """joint coverage (case-weighted, CI), patient-weighted coverage, bits (CI), per-field coverage among stated cases"""
    Y = D.Yv; n = len(Y); ar = np.arange(n)
    cov, el = covered(masks, Y, fields)
    cov_all, el_all = covered(masks, Y, range(K8))
    bits = bits_of(masks, fields); bits8 = bits_of(masks, range(K8))
    P = D.patv
    num, den = P.sums(cov & el), P.sums(el)
    jc = float((cov & el).sum() / max(el.sum(), 1))
    with np.errstate(invalid='ignore'):
        pw = float(np.nanmean(np.where(den > 0, num / np.maximum(den, 1), np.nan)))
    out = {'joint_cov': {'value': jc, 'ci': ci(ratio_boot(W, num, den))}, 'joint_cov_patient': pw, 'n': int(el.sum()),
           'joint_cov_report8': float((cov_all & el_all).sum() / max(el_all.sum(), 1)),
           'bits': {'value': float(bits.mean()), 'ci': ci(ratio_boot(W, P.sums(bits), P.sums(np.ones(n))))},
           'bits_report8': float(bits8.mean()), 'field': {}}
    for j in range(K8):
        st = Y[:, j] >= 0; sz = masks[j].sum(1)
        hit = masks[j][ar, np.where(st, Y[:, j], 0)]
        out['field'][FIELDS[j]] = {'cov': float(hit[st].mean()) if st.any() else None, 'n_stated': int(st.sum()),
                                   'mean_size': float(sz.mean()), 'singleton': float((sz == 1).mean())}
    return out, cov, el, bits


def design_A(D, res, W, B):
    rngs = {'jitter': np.random.default_rng(RNG['jitter']), 'twosplit': np.random.default_rng(RNG['twosplit'])}
    A = res['A'] = {}; D.setsA = {}
    for dl in DELTAS:
        A[dl] = {}
        for mth in METHODS_A:
            masks, info = method_sets(D, mth, D.Str, D.pid_tr, dl, rngs)
            if mth == 'two_split':
                outs = [readout(D, mk, info['fields'], W)[0] for mk in masks]
                A[dl][mth] = {'joint_cov': {'value': float(np.mean([o['joint_cov']['value'] for o in outs])),
                                            'range': [min(o['joint_cov']['value'] for o in outs), max(o['joint_cov']['value'] for o in outs)]},
                              'bits': {'value': float(np.mean([o['bits']['value'] for o in outs])),
                                       'range': [min(o['bits']['value'] for o in outs), max(o['bits']['value'] for o in outs)]},
                              'joint_cov_patient': float(np.mean([o['joint_cov_patient'] for o in outs])),
                              'n': outs[0]['n'], 'halves': len(outs), 'n_cal': info['n_cal'],
                              'field': {f: {'singleton': float(np.mean([o['field'][f]['singleton'] for o in outs])),
                                            'mean_size': float(np.mean([o['field'][f]['mean_size'] for o in outs]))} for f in FIELDS}}
                continue
            o, cov, el, bits = readout(D, masks, info['fields'], W)
            o.update({'level': info['level'], 'tau': info['tau'], 'index': info['index'], 'n_cal': info['n_cal']})
            A[dl][mth] = o
            D.setsA[(dl, mth)] = masks
        c, b = A[dl]['copula_J1'], A[dl]['bonferroni']
        lines = [f'V1 A dJ {float(dl):.2f} joint cov / bits of the whole report: ' + ' | '.join(
            f'{m} {fnum(A[dl][m]["joint_cov"]["value"])} {fnum(A[dl][m].get("bits_report8", A[dl][m]["bits"]["value"]), 2)}b' for m in METHODS_A)]
        if dl == PRIMARY:
            lines.append(f'V1 A dJ {float(dl):.2f} copula_J1: joint cov {fnum(c["joint_cov"]["value"])} {fci(c["joint_cov"]["ci"])} bits '
                         f'{fnum(c["bits"]["value"], 2)} {fci(c["bits"]["ci"], 2)} level {fnum(c["level"], 4)} | singletons '
                         + ' '.join(f'{f[:4]} {100 * c["field"][f]["singleton"]:.0f}%' for f in FIELDS))
        for l in lines:
            say(l)
    # ---- V1-diff (C2): two-level bootstrap over training and validation patients
    res['A_diff'] = {PRIMARY: a_diff(D, W, B)}
    # ---- V2 category component
    cc = res['category_component'] = {}
    for dl in DELTAS:
        sz = D.setsA[(dl, 'copula_J1')][0].sum(1)
        cc[dl] = {'mean_size_joint': float(sz.mean()), 'size_hist_joint': [int((sz == j).sum()) for j in range(1, 7)],
                  'mean_size_frozen': float(D.gamma.sum(1).mean()), 'size_hist_frozen': [int((D.gamma.sum(1) == j).sum()) for j in range(1, 7)]}
    e = cc[PRIMARY]
    say(f'V2 category component dJ 0.10: |Gamma_0| mean {e["mean_size_joint"]:.2f} hist {e["size_hist_joint"]} vs frozen '
        f'{e["mean_size_frozen"]:.2f} {e["size_hist_frozen"]}')


def a_diff(D, W, B):
    """bits(copula_J1) - bits(Bonferroni J1) at the primary delta: point, one-level CI (thresholds fixed) and two-level CI
    (each replicate resamples the training patients, recomputes both thresholds with the fixed qhat nesting, resamples the
    validation patients); also the order-statistic index gap.
    Ties: copies of one resampled row tie in every column, a tie structure the data do not have (their positive scores are
    unrounded softmax values; the real ties are 0 = the mode and -inf = unstated). Lower ranks would put the copies on one rank
    and lower k_hat in the replicates (Bonferroni's index depends on n only), so the interval would lean towards "copula
    tighter". Each replicate therefore breaks ties among positive scores only, by U(0, 1e-12) noise from its own generator
    (review 11-08, must-fix 2); 0 and -inf stay tied. The point estimate uses the data as they are."""
    el = (D.Str > -np.inf).any(1); S = D.Str[el]; pid = D.pid_tr[el]
    up, inv = np.unique(pid, return_inverse=True)
    order = np.argsort(inv, kind='stable'); starts = np.searchsorted(inv[order], np.arange(len(up)))
    ends = np.r_[starts[1:], len(order)]
    rows_of = [order[a:b] for a, b in zip(starts, ends)]

    def both(Sx):
        tc, kc = thresholds('copula', Sx, PRIMARY); tb, kb = thresholds('bonferroni', Sx, PRIMARY)
        bc = bits_of(make_sets(D.SallV, tc, D.qhat), range(K8)); bb = bits_of(make_sets(D.SallV, tb, D.qhat), range(K8))
        return bc, bb, kc, kb
    bc, bb, kc, kb = both(S)
    P = D.patv; d_p = P.sums(bc - bb); n_p = P.sums(np.ones(len(bc)))
    point = float((bc - bb).mean())
    one = ci(ratio_boot(W, d_p, n_p))
    rng = np.random.default_rng(RNG['boot_train']); rt = np.random.default_rng(RNG['boot_tie'])
    diffs, gaps = [], []
    for b in range(B):
        pick = rng.integers(0, len(up), len(up))
        Sb = S[np.concatenate([rows_of[p] for p in pick])]
        Sb = np.where(Sb > 0, Sb + TIE_EPS * rt.random(Sb.shape), Sb)        # duplicate-made ties only (0 and -inf untouched)
        xc, xb, yc, yb = both(Sb)
        w = W[b]
        diffs.append(float(w @ P.sums(xc - xb) / (w @ n_p)))
        gaps.append((yb if yb is not None else math.inf) - (yc if yc is not None else math.inf))
    two = ci(diffs)
    gap = (kb - kc) if (kb is not None and kc is not None) else None
    dfa = np.asarray(diffs, float); ga = np.asarray(gaps, float); gf = ga[np.isfinite(ga)]
    out = {'bits_copula_minus_bonferroni': point, 'ci_two_level': two, 'ci_val_only': one,
           'boot_mean_minus_point': float(dfa.mean() - point), 'boot_sd': float(dfa.std(ddof=1)) if len(dfa) > 1 else None,
           'index_copula': kc, 'index_bonferroni': kb, 'index_gap': gap, 'index_gap_ci_two_level': ci(gaps),
           'index_gap_boot_mean_minus_point': float(gf.mean() - gap) if (len(gf) and gap is not None) else None,
           'index_gap_boot_sd': float(gf.std(ddof=1)) if len(gf) > 1 else None,
           'tie_break': f'replicates: positive scores + U(0, {TIE_EPS:g}) (generator boot_tie); 0 and -inf untouched; point: data as they are'}
    met = point < 0 and two[1] is not None and two[1] < 0
    say(f'C2 readout: bits copula_J1 - bonferroni_J1 = {point:+.4f} [two-level {two[0]:+.4f}, {two[1]:+.4f}] (val-only '
        f'{fci(one, 4)}; replicate mean - point {out["boot_mean_minus_point"]:+.4f}, sd {fnum(out["boot_sd"], 4)}) | index gap {gap} '
        f'{fci(ci(gaps), 1)} | {"met" if met else "not met"}')
    out['met'] = bool(met)
    return out


def dependence(D, res):
    """V3: Spearman of the out-of-fold score columns, co-miscoverage odds ratios at the per-field level, observed vs
    independence-predicted joint miscoverage of the per-field sets, per-head AUC/ECE"""
    dep = res['dependence'] = {}
    S = D.Str
    sp = np.full((K8, K8), np.nan)
    for a in range(K8):
        for b in range(K8):
            m = (S[:, a] > -np.inf) & (S[:, b] > -np.inf)
            sp[a, b] = 1.0 if a == b else spearman(S[m, a], S[m, b])
    dep['spearman'] = sp
    tau, _ = thresholds('per_field', S[(S > -np.inf).any(1)], PRIMARY)
    tau = np.maximum(tau, 0.0)                    # the set floor: the mode (score 0) is always in
    miss = (S > tau[None, :] + 1e-12) & (S > -np.inf)
    orr = np.full((K8, K8), np.nan)
    for a in range(K8):
        for b in range(K8):
            if a == b:
                continue
            m = (S[:, a] > -np.inf) & (S[:, b] > -np.inf)
            x, y = miss[m, a], miss[m, b]
            t = [(x & y).sum(), (x & ~y).sum(), (~x & y).sum(), (~x & ~y).sum()]
            orr[a, b] = ((t[0] + .5) * (t[3] + .5)) / ((t[1] + .5) * (t[2] + .5))
    dep['comiss_or'] = orr
    for name, Y, Sx in (('val', D.Yv, D.Sv), ('train_oof', D.Ytr, D.Str)):
        el = (Y >= 0).any(1)
        mi = (Sx > tau[None, :] + 1e-12) & (Y >= 0)
        obs = float(mi[el].any(1).mean())
        pj = mi[el].mean(0)
        dep[f'marginal_joint_miss_obs_{name}'] = obs
        dep[f'marginal_joint_miss_indep_{name}'] = float(1 - np.prod(1 - pj))
    dep['marginal_joint_miss_obs'] = dep['marginal_joint_miss_obs_val']; dep['marginal_joint_miss_indep'] = dep['marginal_joint_miss_indep_val']
    hae = {}
    for f in DESC:
        a = [D.metrics[k][f]['auc'] for k in D.metrics if isinstance(D.metrics[k].get(f), dict) and 'auc' in D.metrics[k][f]]
        e = [D.metrics[k][f]['ece'] for k in D.metrics if isinstance(D.metrics[k].get(f), dict) and 'ece' in D.metrics[k][f]]
        hae[f] = {'auc': float(np.mean(a)) if a else None, 'ece': float(np.mean(e)) if e else None, 'folds': len(a)}
    dep['head_auc_ece'] = hae
    off = sp[~np.eye(K8, dtype=bool)]
    say(f'V3 dependence: Spearman off-diagonal median {np.nanmedian(off):+.3f} max {np.nanmax(off):+.3f} | co-miss OR median '
        f'{np.nanmedian(orr[~np.eye(K8, dtype=bool)]):.2f} max {np.nanmax(orr):.2f} | per-field sets joint miss val '
        f'{dep["marginal_joint_miss_obs_val"]:.3f} vs independence {dep["marginal_joint_miss_indep_val"]:.3f}')


# ====================================================================== V4 licence
def licence_readouts(D, masks, W, label):
    """per model, condition and field: out-of-set share, value changes (raw/licensed), caught share, presence changes,
    head-space macro-F1 raw/licensed; repeats averaged inside each bootstrap replicate. 'Stated' = the parser states a value,
    inside or outside the head space (codes != -1); a value change = stated under both records with different values (a change
    to or from 分叶 included); a presence change (stated <-> unstated) is counted separately (the partial licence never writes
    an unstated field, so it cannot undo one)."""
    targets = {j: np.where(masks[j], D.Pv[j], -1.0).argmax(1) for j in range(1, K8)}
    P = D.patv; n = len(D.vids); out = {}; per_case = []
    codes = {}
    for model in ('chain', 'sm', 'deployed'):
        for s in SEEDS:
            for c in (('none',) if model == 'chain' else CONDS):
                g = gen_codes(D, model, s, c)
                if g is not None:
                    codes[(model, s, c)] = g
    for model in ('chain', 'sm', 'deployed'):
        out[model] = {}
        for c in (('none',) if model == 'chain' else CONDS):
            if not all((model, s, c) in codes for s in SEEDS):
                continue
            acc = {}       # metric -> per seed list of (num_p (npat, 7), den_p (npat, 7))
            f1raw, f1lic = [], []
            for s in SEEDS:
                pres, Gc = codes[(model, s, c)]
                Lc, oos = licence(Gc, masks, targets)
                st = (Gc != -1) & pres[:, None]
                assign(acc, 'oos_share', P.sums(oos & st), P.sums(st))
                assign(acc, 'n_stated', P.sums(st), None)
                assign(acc, 'out_of_head_space', P.sums((Gc == -2) & pres[:, None]), None)
                if c != 'none' and (model, s, 'none') in codes:
                    pn, Gn = codes[(model, s, 'none')]
                    Ln, _ = licence(Gn, masks, targets)
                    both = (pres & pn)[:, None]
                    vs = both & (Gc != -1) & (Gn != -1)
                    fr = vs & (Gc != Gn); fl = vs & (Lc != Ln)
                    if (fl & ~fr).any():
                        raise Stop(3, f'licence created a value change ({model} {s} {c}): implementation error')
                    sz = np.stack([masks[j].sum(1) for j in range(1, K8)], 1)
                    if (fl & (sz < 2)).any():
                        raise Stop(3, f'licensed value change inside a singleton set ({model} {s} {c}): Proposition (b) violated')
                    assign(acc, 'flips_raw', P.sums(fr), None)
                    assign(acc, 'flips_lic', P.sums(fl), None)
                    assign(acc, 'caught', P.sums(fr & ~fl), P.sums(fr))
                    assign(acc, 'presence_flips', P.sums(both & ((Gc == -1) != (Gn == -1))), None)
                cr, cl = conf_counts(D, Gc, pres), conf_counts(D, Lc, pres)
                f1raw.append(cr); f1lic.append(cl)
                if label == PRIMARY:
                    for ix in np.flatnonzero(pres):
                        per_case.append({'sid': D.vids[ix], 'model': model, 'seed': s, 'cond': c, 'raw': Gc[ix].tolist(), 'lic': Lc[ix].tolist()})
            out[model][c] = summarise(acc, f1raw, f1lic, W)
    return out, per_case


def assign(acc, key, num, den):
    acc.setdefault(key, []).append((num, den))


def conf_counts(D, Gc, pres):
    """per field: per-patient confusion counts (npat, C, C+1) of (reference value, prediction) over cases with a stated
    reference and a decode; unstated or out-of-head-space predictions go to the last column"""
    P = D.patv; out = []
    for c, j in enumerate(range(1, K8)):
        C = NVAL[j]; y = D.Yv[:, j]; g = Gc[:, c]
        m = (y >= 0) & pres
        col = np.where(g >= 0, g, C)
        T = np.zeros((P.n, C, C + 1))
        np.add.at(T, (P.inv[m], y[m], col[m]), 1.0)
        out.append(T)
    return out


def summarise(acc, f1raw, f1lic, W):
    """R readouts: {'seed': [...], 'mean', 'ci'} per field (7) and pooled"""
    B = W.shape[0]; out = {}
    for f_i, f in enumerate(list(DESC) + ['pooled']):
        e = {}
        for key, lst in acc.items():
            seed_vals, boots = [], []
            for num, den in lst:
                nn = num[:, f_i] if f != 'pooled' else num.sum(1)
                if den is None:
                    seed_vals.append(float(nn.sum())); boots.append(None)
                else:
                    dd = den[:, f_i] if f != 'pooled' else den.sum(1)
                    seed_vals.append(float(nn.sum() / dd.sum()) if dd.sum() > 0 else math.nan)
                    boots.append(ratio_boot(W, nn, dd))
            r = {'seed': seed_vals, 'mean': float(np.nanmean(seed_vals)) if np.isfinite(seed_vals).any() else math.nan}
            if all(b is not None for b in boots) and boots:
                with np.errstate(invalid='ignore'):
                    r['ci'] = ci(np.nanmean(np.stack(boots, 0), 0)) if np.isfinite(np.stack(boots, 0)).any() else [None, None]
            out.setdefault(f, {})[key] = r
        # F1 (head space): per seed point and replicates
        for name, src in (('f1_raw', f1raw), ('f1_lic', f1lic)):
            pts, bs = [], []
            for conf in src:
                if f == 'pooled':
                    pts.append(float(np.mean([f1_from_conf(T.sum(0)) for T in conf])))
                    bs.append(np.mean([f1_from_conf(np.tensordot(W, T, axes=(1, 0))) for T in conf], 0))
                else:
                    T = conf[f_i]
                    pts.append(float(f1_from_conf(T.sum(0)))); bs.append(f1_from_conf(np.tensordot(W, T, axes=(1, 0))))
            out[f][name] = {'seed': pts, 'mean': float(np.mean(pts)), 'ci': ci(np.mean(np.stack(bs, 0), 0))}
            out[f]['_b_' + name] = np.mean(np.stack(bs, 0), 0)
        d = np.array(out[f]['f1_lic']['seed']) - np.array(out[f]['f1_raw']['seed'])
        out[f]['f1_diff'] = {'seed': d.tolist(), 'mean': float(d.mean()), 'ci': ci(out[f]['_b_f1_lic'] - out[f]['_b_f1_raw'])}
        del out[f]['_b_f1_raw'], out[f]['_b_f1_lic']
    return out


def v4(D, res, W, sets_by_delta, fold_union_masks=None):
    lic = res['licence'] = {}; bb = res['bound_bits'] = {}; per_case = []
    for dl, masks in sets_by_delta.items():
        lic[dl], pc = licence_readouts(D, masks, W, dl)
        per_case += pc
        sz = np.stack([masks[j].sum(1) for j in range(1, K8)], 1)
        bb[dl] = {'desc_complete': float(np.log2(sz).sum(1).mean()), 'desc_partial': float(np.log2(sz + 1).sum(1).mean()),
                  'chain_total_complete': float(np.log2(sz).sum(1).mean() + (np.log2(D.gamma.sum(1)).mean() if not D.strict else 0.0)),
                  'no_sets_complete': float(sum(math.log2(NVAL[j]) for j in range(1, K8))),
                  'no_sets_partial': float(sum(math.log2(NVAL[j] + 1) for j in range(1, K8)))}
    if fold_union_masks is not None:
        lic['fold_union_' + PRIMARY], _ = licence_readouts(D, fold_union_masks, W, 'fold_union')
    L = lic[PRIMARY]
    sm = L.get('sm', {}); dep = L.get('deployed', {}); ch = L.get('chain', {})
    if 'swap' in sm:
        e = sm['swap']['pooled']
        say(f'V4 dJ 0.10 SM swap: value changes raw {e["flips_raw"]["mean"]:.1f} licensed {e["flips_lic"]["mean"]:.1f} caught '
            f'{pct(e["caught"])} (orientation {pct(sm["swap"]["orientation"]["caught"])}) | own out-of-set {pct(sm["none"]["pooled"]["oos_share"])}'
            f' | F1 own raw {sm["none"]["pooled"]["f1_raw"]["mean"]:.4f} licensed {sm["none"]["pooled"]["f1_lic"]["mean"]:.4f}')
    if 'swap' in dep:
        e = dep['swap']['pooled']
        say(f'V4 dJ 0.10 deployed swap: caught {pct(e["caught"])} (changes raw {e["flips_raw"]["mean"]:.1f}) | nometa caught '
            f'{pct(dep.get("nometa", {}).get("pooled", {}).get("caught"))} | F1 own raw {dep["none"]["pooled"]["f1_raw"]["mean"]:.4f} '
            f'licensed {dep["none"]["pooled"]["f1_lic"]["mean"]:.4f}' + ('' if res.get('flags', {}).get('deployed_regression_pass', True) else ' | FLAGGED (V6b+)'))
    if 'none' in ch:
        e = ch['none']['pooled']
        say(f'V4 dJ 0.10 chain own: out-of-set {pct(e["oos_share"])} of {e["n_stated"]["mean"]:.0f} stated | F1 raw {e["f1_raw"]["mean"]:.4f} '
            f'licensed {e["f1_lic"]["mean"]:.4f} | record-driven changes 0 by construction (findings never see the record)'
            + ('' if res.get('flags', {}).get('chain_regression_pass', True) else ' | FLAGGED (V6b+)'))
    b = bb[PRIMARY]
    say(f'V4 bound dJ 0.10: descriptors {b["desc_complete"]:.2f} bits complete / {b["desc_partial"]:.2f} partial (no sets '
        f'{b["no_sets_complete"]:.2f} / {b["no_sets_partial"]:.2f}); chain total {b["chain_total_complete"]:.2f}')
    return per_case


def pct(r):
    if not r or r.get('mean') is None or not np.isfinite(r.get('mean', math.nan)):
        return 'nan'
    c = r.get('ci') or [None, None]
    return f'{100 * r["mean"]:.0f}%' + (f' [{100 * c[0]:.0f},{100 * c[1]:.0f}]' if c[0] is not None else '')


# ====================================================================== V5 Design A-fold
def design_afold(D, res, W):
    af = res['Afold'] = {}
    Pk = [[np.array([D.pvk[k][i][f] for i in D.vids]) for f in FIELDS] for k in range(5)]
    SallK = [[nested_scores(Pk[k][0], True)] + [lac_scores(Pk[k][j]) for j in range(1, K8)] for k in range(5)]
    el = (D.Str > -np.inf).any(1)
    tau_pool, _ = thresholds('copula', D.Str[el], PRIMARY)
    per_fold, pooled_fold, masks_k = [], [], []
    for k in range(5):
        m = el & (D.fold_tr == k)
        tk, _ = thresholds('copula', D.Str[m], PRIMARY)
        mk = make_sets(SallK[k], tk, None); masks_k.append(mk)
        per_fold.append(float(cov_rate(mk, D.Yv)))
        pooled_fold.append(float(cov_rate(make_sets(SallK[k], tau_pool, None), D.Yv)))
    af['per_fold_exact'] = {'cov': per_fold, 'mean': float(np.mean(per_fold))}
    af['pooled_to_fold'] = {'cov': pooled_fold, 'mean': float(np.mean(pooled_fold))}
    af['pooled_to_mean5'] = float(cov_rate(make_sets(D.SallV, tau_pool, None), D.Yv))
    af['pooled_to_mean5_nested'] = float(cov_rate(make_sets(D.SallV, tau_pool, D.qhat), D.Yv))
    U = {0: category_hull([D.gamma] + [mk[0] for mk in masks_k])}
    for j in range(1, K8):
        u = np.zeros_like(D.SallV[j], bool)
        for mk in masks_k:
            u |= mk[j]
        U[j] = u
    o, cov, el_v, bits = readout(D, U, range(K8), W)
    af['fold_union'] = {'joint_cov': o['joint_cov'], 'bits': o['bits'], 'joint_cov_patient': o['joint_cov_patient'],
                        'field': o['field']}
    # per-value coverage of the deployed J1 sets (coverage is marginal over values)
    pv = {}
    J1 = D.setsA[(PRIMARY, 'copula_J1')]
    for j in range(K8):
        y = D.Yv[:, j]; pv[FIELDS[j]] = {}
        for v, name in enumerate(HEADS[FIELDS[j]]):
            m = y == v
            if m.any():
                pv[FIELDS[j]][name] = {'cov': float(J1[j][m, v].mean()), 'n': int(m.sum())}
    af['per_value_cov'] = pv
    say(f'V5 A-fold dJ 0.10 (J1, no nesting): per-fold exact {np.mean(per_fold):.3f} {fci([min(per_fold), max(per_fold)])} | pooled -> fold '
        f'{np.mean(pooled_fold):.3f} | pooled -> 5-mean {af["pooled_to_mean5"]:.3f} (nested {af["pooled_to_mean5_nested"]:.3f}) | fold-union '
        f'cov {o["joint_cov"]["value"]:.3f} bits {o["bits"]["value"]:.2f}')
    return U


def cov_rate(masks, Y):
    cov, el = covered(masks, Y, range(K8))
    return (cov & el).sum() / max(el.sum(), 1)


# ====================================================================== VB Design B (validation only)
def design_B(D, res, R):
    rng = np.random.default_rng(RNG['split']); rj = np.random.default_rng(RNG['jitter_B'])
    P = D.patv; el_all = (D.Sv > -np.inf).any(1)
    cases_of = [np.flatnonzero((P.inv == p) & el_all) for p in range(P.n)]
    methods = ('per_field', 'bonferroni', 'raw_copula', 'copula')
    acc = {}
    for r in range(R):
        perm = rng.permutation(P.n); h = P.n // 2
        calp, evp = perm[:h], perm[h:]
        rows1 = np.concatenate([cases_of[p] for p in calp])
        rows2 = np.array([rng.choice(cases_of[p]) for p in calp if len(cases_of[p])])
        ev = np.concatenate([np.flatnonzero(P.inv == p) for p in evp])
        Yev = D.Yv[ev]; Sall_ev = [A[ev] for A in D.SallV]; inv_ev = P.inv[ev]
        for var, rows in (('B1', rows1), ('B2', rows2)):
            for dl in ('0.1', '0.2'):
                for mth in methods:
                    tau, kk = thresholds(mth, D.Sv[rows], dl, rj)
                    mk = make_sets(Sall_ev, tau, None)
                    cov, el = covered(mk, Yev, range(K8))
                    num = np.bincount(inv_ev, weights=(cov & el).astype(float), minlength=P.n)[evp]
                    den = np.bincount(inv_ev, weights=el.astype(float), minlength=P.n)[evp]
                    pw = float(np.mean(num[den > 0] / den[den > 0]))
                    bits = float(bits_of(mk, range(K8)).mean())
                    key = (var, dl, 'copula_J1' if mth == 'copula' else mth)
                    acc.setdefault(key, []).append((float((cov & el).sum() / max(el.sum(), 1)), pw, bits,
                                                    (kk / len(rows)) if kk else math.nan))
    out = res['B'] = {}
    for (var, dl, mth), lst in acc.items():
        a = np.array(lst)
        out.setdefault(var, {}).setdefault(dl, {})[mth] = {
            'cov_case_mean': float(a[:, 0].mean()), 'cov_patient_mean': float(a[:, 1].mean()),
            'cov_q025': float(np.percentile(a[:, 1], 2.5)), 'cov_q975': float(np.percentile(a[:, 1], 97.5)),
            'cov_case_q025': float(np.percentile(a[:, 0], 2.5)), 'cov_case_q975': float(np.percentile(a[:, 0], 97.5)),
            'bits_mean': float(a[:, 2].mean()), 'level_mean': float(np.nanmean(a[:, 3])), 'splits': len(lst)}
        if mth == 'copula_J1':
            bb = np.array(acc[(var, dl, 'bonferroni')])[:, 2]
            dd = a[:, 2] - bb
            # quantiles over splits describe this validation set (they are not a confidence interval); two methods often take
            # the same order statistic in a half of ~113 patients, so the difference is exactly 0 in many splits
            out[var][dl][mth]['bits_minus_bonferroni'] = {
                'mean': float(dd.mean()), 'q025': float(np.percentile(dd, 2.5)), 'q975': float(np.percentile(dd, 97.5)),
                'share_looser': float((dd > 1e-9).mean()), 'share_tighter': float((dd < -1e-9).mean()),
                'share_equal': float((np.abs(dd) <= 1e-9).mean())}
    n_cal = P.n // 2
    out['exact_bound_B2'] = {dl: kidx(n_cal, 1 - Fraction(dl)) / (n_cal + 1) for dl in ('0.1', '0.2')}
    out['exact_bound_B2_fraction'] = {dl: [kidx(n_cal, 1 - Fraction(dl)), n_cal + 1] for dl in ('0.1', '0.2')}
    e = out['B2']['0.2']['copula_J1']; e1 = out['B1']['0.2']['copula_J1']; r2 = out['B2']['0.2']['raw_copula']
    say(f'VB B2 dJ 0.20 copula_J1: patient-weighted cov {e["cov_patient_mean"]:.3f} [{e["cov_q025"]:.3f},{e["cov_q975"]:.3f}] '
        f'(exact bound {out["exact_bound_B2"]["0.2"]:.3f}) bits {e["bits_mean"]:.2f} | raw {r2["cov_patient_mean"]:.3f} | B1 '
        f'{e1["cov_case_mean"]:.3f} | Bonferroni {out["B2"]["0.2"]["bonferroni"]["cov_patient_mean"]:.3f} '
        f'{out["B2"]["0.2"]["bonferroni"]["bits_mean"]:.2f}b')


def c1b_gate(res, thr):
    """C1b, the exactness check of the implementation: Design B2 at dJ 0.2 is exact for a case of a new patient, so its split
    average is >= k*/(n_cal+1) (= 92/114 = 0.807 with 113 calibration patients) for any population, up to Monte-Carlo error
    (about 0.003 over 200 splits). Below thr the implementation is wrong: the run stops here, before any other new number."""
    B = res['B']; e = B['B2']['0.2']['copula_J1']; bound = B['exact_bound_B2']['0.2']; k, n1 = B['exact_bound_B2_fraction']['0.2']
    v = e['cov_patient_mean']; ok = bool(v >= thr)
    res.setdefault('criteria', {})['C1b'] = {
        'value': v, 'threshold': thr, 'exact_bound': bound, 'exact_bound_fraction': [k, n1], 'splits': e['splits'], 'pass': ok,
        'if_not': 'implementation error: the run stops after VB, no other new number is computed; fix it first'}
    say(f'C1b exactness check (Design B2, dJ 0.20, patient-weighted, {e["splits"]} splits): {v:.3f} (>= {thr:.2f}; exact bound '
        f'{k}/{n1} = {bound:.3f}) | {"met" if ok else "NOT MET: implementation error, the run stops here"}')
    return ok


def xcal_sets(D, deltas):
    """strict mode: each validation patient half gets J1 sets (no nesting) calibrated on the other half (all its cases)"""
    rng = np.random.default_rng(RNG['xcal']); P = D.patv
    perm = rng.permutation(P.n); halves = [perm[: P.n // 2], perm[P.n // 2:]]
    in_h = [np.isin(P.inv, h) for h in halves]
    out = {}
    for dl in deltas:
        masks = {j: np.zeros_like(D.SallV[j], bool) for j in range(K8)}
        for a, b in ((0, 1), (1, 0)):
            rows = np.flatnonzero(in_h[a] & (D.Sv > -np.inf).any(1))
            tau, _ = thresholds('copula', D.Sv[rows], dl)
            mk = make_sets(D.SallV, tau, None)
            for j in range(K8):
                masks[j][in_h[b]] = mk[j][in_h[b]]
        out[dl] = masks
    return out


# ====================================================================== criteria
def criteria(D, res):
    """C1a, C2-C5 (C1b was judged at the VB gate). C1a and C1b have different consequences, so they are never merged."""
    cr = res.setdefault('criteria', {})
    if D.strict:
        cr['C1a'] = {'value': None, 'threshold': C1A_MIN, 'pass': None, 'note': 'strict mode: no Design A; C1 is judged on C1b alone'}
        b2 = res['B']['B2']['0.2']['copula_J1']['bits_minus_bonferroni']
        cr['C2'] = {'diff': b2['mean'], 'split_q025_q975': [b2['q025'], b2['q975']], 'share_looser': b2['share_looser'],
                    'share_tighter': b2['share_tighter'], 'pass': bool(b2['mean'] < 0 and b2['share_looser'] < 0.025),
                    'rule': 'strict mode (spec section 18): Design B2 at dJ 0.2; mean over the splits < 0 and the copula strictly '
                            'looser than Bonferroni in < 2.5% of the splits. A description of this validation set, not an interval.'}
        cr['C3'] = {'pass': None, 'note': 'strict mode: the frozen set cannot be reproduced without training files; C3 is not checkable'}
    else:
        aval = res['A'][PRIMARY]['copula_J1']['joint_cov']['value']
        cr['C1a'] = {'value': aval, 'threshold': C1A_MIN, 'pass': bool(aval >= C1A_MIN),
                     'if_not': 'the paper does not state the joint guarantee for Design A; it reports the fold-union sets (V5 d), '
                               'larger, and says why'}
        d = res['A_diff'][PRIMARY]
        cr['C2'] = {'diff': d['bits_copula_minus_bonferroni'], 'ci_two_level': d['ci_two_level'],
                    'boot_mean_minus_point': d['boot_mean_minus_point'], 'boot_sd': d['boot_sd'], 'pass': d['met']}
        rg = res['regression']
        cr['C3'] = {'pass': bool(rg['frozen_set']['pass'] and rg['chain_ccd']['pass'] and rg['nesting']['pass'])}
    L = res['licence'][PRIMARY]
    sm = L.get('sm', {}).get('swap', {}).get('pooled', {}).get('caught', {})
    cv = sm.get('mean', math.nan)
    cr['C4'] = {'value': cv, 'ci': sm.get('ci'), 'band': ('>=50%' if cv >= 0.5 else '<50%') if np.isfinite(cv) else None,
                'deployed_swap': L.get('deployed', {}).get('swap', {}).get('pooled', {}).get('caught', {}).get('mean'),
                'sm_nometa': L.get('sm', {}).get('nometa', {}).get('pooled', {}).get('caught', {}).get('mean')}
    ch = L.get('chain', {}).get('none', {}).get('pooled', {}).get('f1_diff', {}).get('mean', math.nan)
    smf = L.get('sm', {}).get('none', {}).get('pooled', {}).get('f1_diff', {}).get('mean', math.nan)
    cr['C5'] = {'chain': ch, 'sm': smf, 'pass': bool(np.isfinite(ch) and np.isfinite(smf) and ch >= -0.01 and smf >= -0.01)}
    yn = lambda v: 'met' if v else ('not checkable' if v is None else 'not met')
    c1 = cr['C1a']
    say(f'C1a validity (Design A, J1, dJ 0.10): joint cov {fnum(c1["value"])} (>= {C1A_MIN:.2f}) | {yn(c1["pass"])}'
        + (' -> report the fold-union sets (V5 d)' if c1['pass'] is False else '') + ' | C1b met at the VB gate')
    c2 = cr['C2']
    if D.strict:
        say(f'C2 tighter than Bonferroni (strict, B2 dJ 0.20): mean diff {fnum(c2["diff"], 4)} bits, copula looser in '
            f'{100 * c2["share_looser"]:.1f}% of splits (< 2.5%), split quantiles {fci(c2["split_q025_q975"], 4)} | {yn(c2["pass"])}')
    else:
        say(f'C2 tighter than Bonferroni: diff {fnum(c2["diff"], 4)} bits, two-level interval {fci(c2["ci_two_level"], 4)} (upper < 0) | '
            f'{yn(c2["pass"])}')
    say(f'C3 frozen category results unchanged: {yn(cr["C3"]["pass"])}')
    say(f'C4 SM swap caught {pct(sm)} | band {cr["C4"]["band"]} | deployed swap {fnum(cr["C4"]["deployed_swap"])} | SM nometa {fnum(cr["C4"]["sm_nometa"])}')
    say(f'C5 no harm (F1 licensed - raw, own record, >= -0.01): chain {fnum(ch, 4)} SM {fnum(smf, 4)} | {yn(cr["C5"]["pass"])}')


# ====================================================================== writers
class Writer:
    def __init__(self, out, mirror, tag, stamp, dry):
        self.out, self.mirror, self.tag, self.stamp, self.dry = out, mirror, tag, stamp, dry
        p = 'dry_' if dry else ''
        self.local = {k: os.path.join(out, f'{p}{tag}_{k}') for k in ('results.json', 'summary.txt', 'inventory.txt')}
        if not dry:
            self.local['sets'] = os.path.join(out, 'sets_val_J1.jsonl'); self.local['licence'] = os.path.join(out, 'licence_val.jsonl')
        self.mir = {}
        if mirror:
            self.mir = {k: os.path.join(mirror, f'{p}{tag}_{stamp}_{k}') for k in ('results.json', 'summary.txt', 'inventory.txt')}

    def check(self):
        ex = [p for p in list(self.local.values()) + list(self.mir.values()) if os.path.exists(p)]
        if ex:
            raise Stop(4, f'output exists: {ex[0]}')
        if self.mirror and not os.path.isdir(self.mirror):
            raise Stop(3, f'mirror folder missing: {self.mirror}')

    @staticmethod
    def put(path, text):
        """new file only. Written under a temporary name in the same folder, then hard-linked to its name (a link never replaces
        an existing file) and the temporary name removed, so a reader of the mirror never sees half a file.
        On a filesystem without hard links: exclusive create in place."""
        d, b = os.path.split(path)
        tmp = os.path.join(d, f'.{b}.part.{os.getpid()}')
        with open(tmp, 'x', encoding='utf-8') as f:
            f.write(text)
        try:
            os.link(tmp, path)
        except FileExistsError:
            os.unlink(tmp)
            raise Stop(4, f'output exists: {path}') from None
        except OSError:
            os.unlink(tmp)
            with open(path, 'x', encoding='utf-8') as f:
                f.write(text)
            return
        os.unlink(tmp)

    def write(self, res, inv_rows, sets_rows=None, lic_rows=None):
        os.makedirs(self.out, exist_ok=True)
        js = json.dumps(jsonable(res), ensure_ascii=False, indent=1)
        sm = '\n'.join(SUMMARY) + '\n'
        iv = 'path\trecords\tbytes\tsha256\n' + ''.join(f'{a}\t{b}\t{c}\t{d}\n' for a, b, c, d in inv_rows)
        for k, t in (('results.json', js), ('summary.txt', sm), ('inventory.txt', iv)):
            self.put(self.local[k], t)
        if sets_rows is not None and 'sets' in self.local:
            self.put(self.local['sets'], ''.join(json.dumps(jsonable(r), ensure_ascii=False) + '\n' for r in sets_rows))
        if lic_rows is not None and 'licence' in self.local:
            self.put(self.local['licence'], ''.join(json.dumps(jsonable(r), ensure_ascii=False) + '\n' for r in lic_rows))
        for k, t in (('results.json', js), ('summary.txt', sm), ('inventory.txt', iv)):
            if k in self.mir:
                self.put(self.mir[k], t)


def sets_rows(D, sets_by_delta, U):
    rows = []
    for ix, i in enumerate(D.vids):
        r = {'sid': i, 'pid': D.pidv[ix], 'y': D.Yv[ix].tolist()}
        if not D.strict:
            r['gamma_delta'] = np.flatnonzero(D.gamma[ix]).tolist()
        for dl, masks in sets_by_delta.items():
            r['J1_' + dl] = [np.flatnonzero(masks[j][ix]).tolist() for j in range(K8)]
        if U is not None:
            r['fold_union'] = [np.flatnonzero(U[j][ix]).tolist() for j in range(K8)]
        rows.append(r)
    return rows


# ====================================================================== modes
def run(args):
    t0 = time.time()
    warnings.filterwarnings('ignore', category=RuntimeWarning)       # all-NaN bootstrap columns; handled explicitly
    strict = args.strict_val
    if (args.ref_constants or args.c1b_min is not None) and os.path.realpath(args.root) == os.path.realpath(ROOT_DEFAULT):
        raise Stop(2, 'reference constants and the C1b threshold may be overridden only on a non-production root (local tests)')
    ref = REF_1105
    if args.ref_constants:
        with open(args.ref_constants, encoding='utf-8') as f:
            ref = json.load(f)
    c1b_min = C1B_MIN if args.c1b_min is None else float(args.c1b_min)
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = args.stamp or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    W_ = Writer(args.out, args.mirror, args.tag, stamp, args.dry) if args.out else None
    if not args.inventory:
        if W_ is None:
            raise Stop(3, '--out is required')
        W_.check()
    G = Guard(args.root, strict)
    res = {'meta': {'version': args.tag, 'stamp': stamp, 'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'pid': os.getpid(), 'cpu_only': True, 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'mode': 'inventory' if args.inventory else ('dry' if args.dry else 'full'), 'strict_val': strict,
                    'build': os.path.basename(here),
                    'code_sha256': {'copula_chain.py': sha_file(os.path.abspath(__file__)),
                                    'copula_job.sh': sha_file(os.path.join(here, 'copula_job.sh'))},
                    'ref_constants': args.ref_constants or REF_1105['source'], 'delta_frozen': DELTA_FROZEN, 'beta_ccd': BETA_CCD,
                    'c1a_min': C1A_MIN, 'c1b_min': c1b_min, 'tie_eps': TIE_EPS,
                    'B_boot': args.boot, 'R_splits': args.splits, 'rng': RNG, 'numpy': np.__version__, 'numpy_file': np.__file__,
                    'numpy_from_pydeps': numpy_from_pydeps(), 'python': sys.version.split()[0]},
           'fields': list(FIELDS), 'values': HEADS}
    print(f'[copula-local] host {socket.gethostname()} (run.log only; not in any mirrored file)', flush=True)
    say(f'start {res["meta"]["utc_start"]} mode {res["meta"]["mode"]}{" strict-val" if strict else ""} stamp {stamp} build '
        f'{res["meta"]["build"]} | numpy {np.__version__} ({"pydeps" if res["meta"]["numpy_from_pydeps"] else "env"}) | '
        f'CUDA_VISIBLE_DEVICES="{os.environ.get("CUDA_VISIBLE_DEVICES")}"')
    if args.ref_constants:
        say(f'WARNING reference constants overridden from {args.ref_constants} (local test only)')
    if args.c1b_min is not None:
        say(f'WARNING C1b threshold overridden to {c1b_min} (local test only)')
    try:
        D = load_inputs(G, strict, need_pt=not args.inventory)
        if args.inventory:
            inventory_lines(D, G)
            return 0
        prepare(D)
        v0(D, G, res)
        ok = v6(D, ref, res)
        say(f'V6 overall {"PASS" if ok else "FAIL"} ({"C3 met" if ok and not strict else ("strict mode" if strict else "C3 not met: no new number is read")})')
        if not ok:
            res['stopped'] = 'V6'
            raise Stop(3, 'V6 regression failed; no new number is computed')
        if args.dry:
            res['meta']['utc_end'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            say(f'dry run done ({time.time() - t0:.0f} s)')
            W_.write(res, G.inventory_rows())
            return 0
        rngb = np.random.default_rng(RNG['boot'])
        W = boot_weights(rngb, D.patv.n, args.boot)
        # VB first: the validation-only exactness check of the implementation (C1b). It uses only the validation arrays and its
        # own generators, so moving it ahead of Design A changes no number; if it fails, nothing else is computed (as for V6).
        design_B(D, res, args.splits)
        if not c1b_gate(res, c1b_min):
            res['stopped'] = 'VB'
            raise Stop(3, 'VB exactness check failed (C1b): implementation error; no other new number is computed')
        U = None
        if not strict:
            design_A(D, res, W, args.boot)
            dependence(D, res)
            sets_by_delta = {dl: D.setsA[(dl, 'copula_J1')] for dl in DELTAS}
            U = design_afold(D, res, W)
        else:
            sets_by_delta = xcal_sets(D, DELTAS)
            res['licence_sets'] = ('two-fold cross-calibration on validation patient halves (J1, no nesting; each half calibrated on '
                                   'all cases of the other half: valid up to within-patient correlation)')
        per_case = v4(D, res, W, sets_by_delta, U)
        criteria(D, res)
        res['meta']['utc_end'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        say(f'done {res["meta"]["utc_end"]} ({time.time() - t0:.0f} s) | outputs {args.out}' + (f' | mirror {args.mirror}/{args.tag}_{stamp}_*' if args.mirror else ''))
        W_.write(res, G.inventory_rows(), sets_rows(D, sets_by_delta, U), per_case)
        return 0
    except Stop as e:
        say(f'STOP {e.code}: {e.msg}')
        if e.code in (2, 3) and W_ is not None and not args.inventory:
            res['stopped'] = res.get('stopped') or f'exit {e.code}'
            res['stop_message'] = e.msg
            res['meta']['utc_end'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            try:
                W_.write(res, G.inventory_rows())
            except Exception as e2:                 # pragma: no cover
                print(f'[copula] could not write the stop record: {e2!r}', flush=True)
        return e.code


def inventory_lines(D, G):
    n_tr = len(D.TR) if not D.strict else 0
    say(f'inventory manifests: val {D.n_val_rows} rows ({len(D.VA)} with image)'
        + ('' if D.strict else f' | train {D.n_train_rows} rows ({n_tr} with image)') + ' | ids disjoint, all ids known')
    vk = [len(d) for d in D.pvk]
    say('inventory verifier: ' + ('' if D.strict else f'trainfold 5/5, {len(D.gtr)} rows (dup {D.dup_tf}), ')
        + f'val 5/5 x {vk} rows, 8 heads complete | val cases with probs {sum(1 for i in D.VA if i in D.pva)}/{len(D.VA)}'
        + f' | metrics.json {len(D.metrics)}/5')
    for model in ('sm', 'deployed', 'chain'):
        cells = [(s, c, len(v)) for s in SEEDS for c, v in D.gen[model].get(s, {}).items()]
        say(f'inventory {model}: {len(cells)} decode files, lines {sorted(set(x for _, _, x in cells))}'
            + (f' | tf_none {[D.tf_count.get(s, 0) for s in SEEDS]}' if model == 'chain' else ''))
    say(f'inventory parser {D.parser_sha[:16]} ({"= 11-05 copy" if D.parser_sha == PARSER_SHA_1105 else "differs from the 11-05 copy"})'
        f' | symlinked inputs {G.symlinks} | optional missing {len(D.optional_missing)}' + (f' (first {D.optional_missing[0]})' if D.optional_missing else ''))


def sha_file(p):
    try:
        with open(p, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:                                 # pragma: no cover
        return None


def numpy_from_pydeps():
    """True if numpy was imported from the pydeps folder put on sys.path at the top of this file"""
    return bool(_PD in sys.path and os.path.abspath(np.__file__).startswith(os.path.abspath(_PD) + os.sep))


# ====================================================================== selftest (synthetic only)
def synth(N, rng, dep=1.0, miss=0.15, rho_tie=0.0):
    """8 fields of our types: ordinal category (6) + binary/ternary descriptors; a shared difficulty makes errors co-occur;
    labels drawn from the stated distributions (so the verifier is calibrated); missing fields at random"""
    z = rng.normal(size=N); Sall, Y = [], np.zeros((N, K8), np.int64)
    for j, C in enumerate(NVAL):
        scale = 2.2 * np.exp(-0.6 * dep * z) * np.exp(0.35 * rng.normal(size=N))
        if j == 0:
            mu = 5 * (0.5 + 0.5 * np.tanh(rng.normal(size=N))); w = 0.45 / np.clip(scale / 2.2, 0.15, 5)
            k = np.arange(6)[None, :]; p = np.exp(-(k - mu[:, None]) ** 2 / (2 * w[:, None] ** 2)); p /= p.sum(1, keepdims=True)
            p = 0.97 * p + 0.03 / 6
        else:
            lg = scale[:, None] * rng.normal(size=(N, C)) + np.r_[1.2, np.zeros(C - 1)][None, :]
            lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
        if rho_tie:
            p = np.round(p / rho_tie) * rho_tie + 1e-6; p /= p.sum(1, keepdims=True)
        y = np.minimum((rng.random(N)[:, None] > np.cumsum(p, 1)).sum(1), C - 1)
        Sall.append(nested_scores(p, True) if j == 0 else lac_scores(p)); Y[:, j] = y
    Y = np.where(rng.random((N, K8)) < miss, -1, Y)
    return Sall, Y


def selftest(parser_root=None):
    rng = np.random.default_rng(RNG['selftest']); n_ok = 0
    # 1 nested scores: vectorised = eyes_guard loop, bitwise; mode-forced differs only at the mode
    P = rng.dirichlet(np.ones(6) * 0.7, size=600)
    P[:5] = np.array([1, 1, 1, 1, 1, 1]) / 6.0                                     # ties everywhere
    assert np.array_equal(nested_scores(P, False), nested_scores_loop(P)); n_ok += 1
    F = nested_scores(P, True); NF = nested_scores(P, False); md = P.argmax(1)
    assert np.all(F[np.arange(len(P)), md] == 0) and np.array_equal(np.delete(F.ravel(), md + 6 * np.arange(len(P))),
                                                                    np.delete(NF.ravel(), md + 6 * np.arange(len(P)))); n_ok += 1
    # 2 mode-forced set at q = frozen rule (guard_sets) for every q
    for q in (0.0, 0.3, 0.75, 0.999, np.inf):
        assert np.array_equal(F <= q + 1e-12, guard_sets_frozen(NF, q, P)); n_ok += 1
    # 3 exact k*: ceil((n+1)(1-delta)) with (n+1)(1-delta) integer
    assert kidx(9, 1 - Fraction('0.1')) == 9 and kidx(19, 1 - Fraction('0.05')) == 19 and kidx(2107, 1 - Fraction('0.1')) == 1898; n_ok += 1
    # 4 the n = 2, K = 2, delta = 1/3 counterexample: raw rule covers 4/9, corrected rule 1
    cr = cp = 0.0; rj = np.random.default_rng(7)
    for _ in range(4000):
        S = rng.random((2, 2)); St = rng.random((50, 2))
        cr += np.all(St <= maxrank_raw(S, Fraction(1, 3), rj)[0][None, :], 1).mean()
        cp += np.all(St <= maxrank_plus(S, Fraction(1, 3))[0][None, :], 1).mean()
    assert abs(cr / 4000 - 4 / 9) < 0.02 and cp / 4000 == 1.0, (cr / 4000, cp / 4000); n_ok += 1
    # 5 K = 1: raw rule = split conformal; corrected rule = one order statistic higher
    S = rng.random((99, 1))
    assert maxrank_raw(S, '0.1', rj)[0][0] == per_field_level(S, 1 - Fraction('0.1'))[0][0]
    kh, _ = maxrank_khat(S, '0.1'); assert maxrank_plus(S, '0.1')[0][0] == kth_smallest(S[:, 0], kh + 1); n_ok += 1
    # 6 ties and unstated fields: rank 1 for -inf, finite thresholds, unstated never binds
    S = np.where(rng.random((300, 8)) < 0.3, -np.inf, np.where(rng.random((300, 8)) < 0.6, 0.0, rng.random((300, 8))))
    L = lower_ranks(S); assert np.all(L[np.isneginf(S)] == 1); assert np.all(np.isfinite(maxrank_plus(S, '0.1')[0])); n_ok += 1
    # 7 synthetic validity at n = 113 (500 draws): corrected copula and Bonferroni >= k*/(n+1); raw below corrected; two-split exact
    cov = {m: [] for m in ('copula', 'raw_copula', 'bonferroni', 'per_field', 'two_split')}
    for _ in range(500):
        Sc, Yc = synth(113, rng); St, Yt = synth(400, rng)
        Sm = calib_matrix(Sc, Yc); el = (Sm > -np.inf).any(1); Sm = Sm[el]
        for m in cov:
            tau = twosplit(Sm, np.arange(len(Sm)), '0.1', rng)[0] if m == 'two_split' else thresholds(m, Sm, '0.1', rj)[0]
            c, e = covered(make_sets(St, tau), Yt, range(K8))
            cov[m].append((c & e).sum() / e.sum())
    mc = {m: float(np.mean(v)) for m, v in cov.items()}
    bound = kidx(112, 1 - Fraction('0.1')) / 113.0         # n after the eligibility filter is about 112-113
    assert mc['copula'] >= bound - 0.006 and mc['bonferroni'] >= 0.9 - 0.006 and mc['two_split'] >= 0.9 - 0.006, mc
    assert mc['raw_copula'] < mc['copula'] and mc['per_field'] < 0.8, mc; n_ok += 1
    # 8 J1 nesting: Gamma_delta inside Gamma_0 for every case, whatever tau_0
    Sv, Yv = synth(300, rng); qh = 0.8
    gam = Sv[0] <= qh + 1e-12
    for t0 in (0.0, 0.5, 0.9, np.inf):
        mk = make_sets(Sv, np.r_[t0, np.zeros(7)], qh); assert np.all(gam <= mk[0]); n_ok += 1
    # 9 licence (option A): every stated value, -2 (outside the head space) included, ends in its set; unstated stays unstated;
    #   once both sides are licensed a value changes only where |Gamma_j| >= 2 (Proposition (b)); the alphabet of a licensed
    #   field is Gamma_j + {unstated} (Proposition (d), partial licence)
    tau = np.r_[0.0, rng.random(7) * 0.6]; mk = make_sets(Sv, tau)
    Pd = [None] + [1 - Sv[j] for j in range(1, K8)]
    tg = {j: np.where(mk[j], Pd[j], -1.0).argmax(1) for j in range(1, K8)}
    G1 = np.stack([rng.integers(-2, NVAL[j], 300) for j in range(1, K8)], 1); G2 = np.stack([rng.integers(-2, NVAL[j], 300) for j in range(1, K8)], 1)
    L1, o1 = licence(G1, mk, tg); L2, _ = licence(G2, mk, tg); ar3 = np.arange(300)
    for c, j in enumerate(range(1, K8)):
        st = G1[:, c] != -1
        assert np.all(L1[st, c] >= 0) and np.all(mk[j][ar3[st], L1[st, c]])
        assert np.all(L1[~st, c] == -1) and np.all(o1[G1[:, c] == -2, c])
        keep = (G1[:, c] >= 0) & mk[j][ar3, np.maximum(G1[:, c], 0)]
        assert np.all(L1[keep, c] == G1[keep, c]) and not o1[keep, c].any()
        sz = mk[j].sum(1); ch = (G1[:, c] != -1) & (G2[:, c] != -1) & (L1[:, c] != L2[:, c]); assert np.all(sz[ch] >= 2)
        alpha = set(zip(ar3.tolist(), L1[:, c].tolist())) | set(zip(ar3.tolist(), L2[:, c].tolist()))
        assert all(v == -1 or mk[j][i, v] for i, v in alpha)
    n_ok += 1
    # 10 head labels (eyes_train.labels): posterior by string, echo -> 其他, shape 分叶 -> unstated, birads 6 -> 5, bare 4 -> unstated
    pd = {'birads': '6', 'margin': '不清', 'shape': '分叶', 'orientation': None, 'calcification': '有', 'posterior': '增强',
          'vascularity': '无', 'echo': '等回声'}
    assert [head_label(pd, f) for f in FIELDS] == [5, 1, -1, -1, 1, 2, 0, 2]
    assert gen_code(pd, 'shape') == -2 and gen_code(pd, 'orientation') == -1 and head_label({'birads': '4'}, 'birads') == -1
    assert lab_frozen({'birads': '6'}) == 5 and lab_frozen({'birads': '4'}) is None and lab_frozen({}) is None; n_ok += 1
    # 11 macro-F1 from confusion counts = fig_data2.mf1 (head space, None = wrong)
    y = rng.integers(0, 3, 200); g = rng.integers(-1, 3, 200)
    T = np.zeros((3, 4)); np.add.at(T, (y, np.where(g >= 0, g, 3)), 1)
    assert abs(f1_from_conf(T) - mf1([(int(a), (int(b) if b >= 0 else None)) for a, b in zip(y, g)])) < 1e-12; n_ok += 1
    # 12 category hull and average ranks
    m1 = np.zeros((1, 6), bool); m1[0, 1] = True; m2 = np.zeros((1, 6), bool); m2[0, 4] = True
    assert category_hull([m1, m2]).tolist() == [[False, True, True, True, True, False]]
    assert rank_avg(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]; n_ok += 1
    # 13 bootstrap ties (review 11-08, must-fix 2): resampled copies share one lower rank and pull k_hat down; the tie break of
    #    a_diff touches positive scores only, never lowers any row's max rank, and lifts k_hat back in some replicates
    S = np.where(rng.random((600, 8)) < 0.2, -np.inf, np.where(rng.random((600, 8)) < 0.4, 0.0, rng.random((600, 8))))
    rt = np.random.default_rng(5); kd, kj = [], []
    for _ in range(30):
        Sb = S[rng.integers(0, 600, 600)]
        Sj = np.where(Sb > 0, Sb + TIE_EPS * rt.random(Sb.shape), Sb)
        assert np.array_equal(Sj == 0, Sb == 0) and np.array_equal(np.isneginf(Sj), np.isneginf(Sb))
        assert np.all(lower_ranks(Sj).max(1) >= lower_ranks(Sb).max(1))
        kd.append(maxrank_khat(Sb, '0.1')[0]); kj.append(maxrank_khat(Sj, '0.1')[0])
    assert all(b >= a for a, b in zip(kd, kj)) and np.mean(kj) > np.mean(kd), (np.mean(kd), np.mean(kj)); n_ok += 1
    # 14 parser strings, if the parser is given (reads it through the guard)
    if parser_root:
        G = Guard(parser_root); parse = load_parser(G)
        p = parse('右乳低回声结节，边界不清，形态分叶，方向垂直，可见钙化，后方回声衰减，未见明显血流信号。BI-RADS 6类')
        assert [head_label(p, f) for f in FIELDS] == [5, 1, -1, 1, 1, 1, 0, 0], p
        p = parse('等回声结节，边界清，形态规则，后方回声无明显改变，内可见血流信号。BI-RADS 4类')
        assert [head_label(p, f) for f in FIELDS] == [-1, 0, 0, -1, -1, 0, 1, 2], p
        n_ok += 1
    msg = (f'selftest passed: {n_ok} checks | numpy {np.__version__} ({"pydeps" if numpy_from_pydeps() else "env"}) | n=113 '
           f'coverage: corrected {mc["copula"]:.4f} raw {mc["raw_copula"]:.4f} Bonferroni {mc["bonferroni"]:.4f} two-split '
           f'{mc["two_split"]:.4f} per-field {mc["per_field"]:.4f} (bound {bound:.4f})')
    print(f'[copula] {msg}', flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--inventory', action='store_true'); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--strict-val', dest='strict_val', action='store_true')
    ap.add_argument('--root', default=ROOT_DEFAULT); ap.add_argument('--out', default=''); ap.add_argument('--mirror', default='')
    ap.add_argument('--tag', default=TAG); ap.add_argument('--stamp', default='')
    ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--splits', type=int, default=200)
    ap.add_argument('--ref-constants', dest='ref_constants', default='')
    ap.add_argument('--c1b-min', dest='c1b_min', type=float, default=None, help=argparse.SUPPRESS)   # local tests only (refused on the production root)
    ap.add_argument('--parser-root', dest='parser_root', default='', help='selftest: also parse fixed strings with the parser under this root')
    a = ap.parse_args(argv)
    if a.selftest:
        try:
            return selftest(a.parser_root or None)
        except Stop as e:
            print(f'[copula] selftest STOP {e.code}: {e.msg}', flush=True); return e.code
        except AssertionError as e:
            print(f'[copula] selftest FAILED: {e!r}'[:300], flush=True); return 3
    try:
        return run(a)
    except Stop as e:                              # raised before the run started (outputs exist, bad arguments)
        print(f'[copula] STOP {e.code}: {e.msg}', flush=True); return e.code


if __name__ == '__main__':
    sys.exit(main())
