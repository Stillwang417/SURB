#!/usr/bin/env python3
"""esd_sp (the deployed single-prompt recipe, fresh LoRA) wearing the ultrasound glasses of eyes.py. Same CLI as esd_sp:
train | gen. The glasses come from EYES_* (see eyes.py): train writes them into run_config.json and gen refuses to decode an
adapter with other glasses. With no EYES_* set this is exactly the deployed preprocessing (256-px thumbnail, frame only)."""
import argparse, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, (__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
import eyes as E
import esd_train as T0
CFG = E.cfg_from_env()
E.patch_processor(CFG, T0.s5)
import esd_sp as SP
import esd_ef
from esd_s2 import img_path
BOX = E.load_boxes(img_path)


EVID, CUR = {}, {'img': None}
if CFG.get('evid'):
    for _l in open(CFG['evid'], encoding='utf-8'):
        if _l.strip():
            _q = json.loads(_l); EVID[_q['img']] = _q; EVID[str(img_path(_q['img']))] = _q
if os.environ.get('EYES_EVID_GEN'):     # 10-30: evidence lines of generated frames (gen_gates.py evid_gen.jsonl), keyed by absolute path
    for _l in open(os.environ['EYES_EVID_GEN'], encoding='utf-8'):
        if _l.strip():
            _q = json.loads(_l); EVID[_q['img']] = _q


def corrupt_frame(src):
    """mDPO's rejected image (Wang et al., EMNLP 2024; official code bunny/modeling_bunny_phi.py crop_images:
    v2.RandomResizedCrop(size, scale=(0.01, 0.2))): a random crop covering 1-20% of the frame area, aspect ratio log-uniform in
    [3/4, 4/3], resized back to the frame size. The same draws as torchvision's get_params, taken from Python's random; if ten
    tries fail (not for ultrasound frame shapes) the central 10% of the area is kept instead of torchvision's whole-frame crop"""
    im = E.rgb(src); W, H = im.size
    for _ in range(10):
        area = W * H * random.uniform(0.01, 0.2); ar = math.exp(random.uniform(math.log(3 / 4), math.log(4 / 3)))
        w, h = round(math.sqrt(area * ar)), round(math.sqrt(area / ar))
        if 0 < w <= W and 0 < h <= H:
            x0, y0 = random.randint(0, W - w), random.randint(0, H - h)
            return im.crop((x0, y0, x0 + w, y0 + h)).resize((W, H), Image.BILINEAR)
    w, h = max(1, round(W * 0.1 ** 0.5)), max(1, round(H * 0.1 ** 0.5)); x0, y0 = (W - w) // 2, (H - h) // 2
    return im.crop((x0, y0, x0 + w, y0 + h)).resize((W, H), Image.BILINEAR)


NOISE_T = int(os.environ.get('EYES_NOISE_T', '500') or 500); NOISE_SCHED = os.environ.get('EYES_NOISE_SCHED', 'linear') or 'linear'


def noise_box(src, b, t=NOISE_T, T=1000):
    """10-30 stage 1 baseline (noise negatives, the CoMedPO / VCD family): the forward diffusion q(x_t | x_0) at step t, applied to the pixels
    inside the lesion box only, at native resolution, with one grey-level noise field for the three channels (np.random, seeded by
    the training seed). Outside the box the frame is untouched. A degenerate box leaves the frame as it is.
    EYES_NOISE_SCHED=linear (default): DDPM linear betas 1e-4 .. 0.02 over T steps; t=500 keeps sqrt(alpha_bar) = 0.28 of the signal, as
    strong as VCD's step 999 (this run was first described as VCD's default; corrected 10-30). EYES_NOISE_SCHED=vcd: VCD's
    add_diffusion_noise, betas sigmoid(linspace(-6, 6, T)) * (5e-3 - 1e-5) + 1e-5 and alpha_bar[t] (t + 1 factors); its default
    step 500 keeps 0.86"""
    im = np.asarray(E.rgb(src), np.float32) / 127.5 - 1.0; H, W = im.shape[:2]
    x0, y0 = max(0, int(math.floor(b[0]))), max(0, int(math.floor(b[1]))); x1, y1 = min(W, int(math.ceil(b[2]))), min(H, int(math.ceil(b[3])))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return E.rgb(src)
    if NOISE_SCHED == 'vcd':
        bt = 1.0 / (1.0 + np.exp(-np.linspace(-6, 6, T))) * (5e-3 - 1e-5) + 1e-5; ab = float(np.prod(1.0 - bt[:t + 1]))
    else:
        ab = float(np.prod(1.0 - np.linspace(1e-4, 0.02, T)[:t]))
    z = np.random.standard_normal((y1 - y0, x1 - x0, 1)).astype(np.float32)
    im[y0:y1, x0:x1] = math.sqrt(ab) * im[y0:y1, x0:x1] + math.sqrt(1.0 - ab) * z
    return Image.fromarray(np.clip((im + 1.0) * 127.5, 0, 255).round().astype(np.uint8))


def images_of(rec, cfg, roi, blank=False, corrupt=False, noise=False):
    """corrupt (EYES_CFNEG=corrupt): the own frame through corrupt_frame, with the own evidence line, so the negative differs
    from the positive only in pixels; the ROI box no longer fits the crop and is dropped (lesion_box falls back to the centre).
    noise (EYES_CFNEG=boxnoise, 10-30): the own frame through noise_box (noise inside the ROI box only), own evidence line; the box
    stays valid"""
    p = T0.G.BLANK_IMG if blank else img_path(rec['image_path'])
    CUR['img'] = T0.G.BLANK_IMG if blank else (rec.get('evid_img') or rec['image_path'])   # the image whose evidence build_one writes
    # into the prompt; a decoding record's evid_img (10-29, rung 3) may name another frame, '__valmean__' or '__none__'
    b = None if blank or corrupt else (BOX.get(rec['image_path']) or BOX.get(str(p)))
    return E.views_of(corrupt_frame(p) if corrupt else noise_box(p, b) if noise else p, b, CFG)


def file_views(p):
    """a generated frame (absolute path) with its own evidence line (EVID from EYES_EVID_GEN); no ROI box, so lesion_box falls back to
    the centre, which only extra views (EYES_VIEWS) would use"""
    CUR['img'] = p
    return E.views_of(p, None, CFG)


SP.images_of = images_of
_build_one = SP.build_one


def _valmean():
    """the mean evidence of the validation frames (descriptor and BI-RADS percentages), used as a neutral line"""
    vals = [EVID.get(r['image_path']) or EVID.get(str(img_path(r['image_path']))) for r in
            (json.loads(l) for l in open(f'{T0.MAN}/val.jsonl', encoding='utf-8') if l.strip()) if r.get('image_path')]
    vals = [q for q in vals if q]
    keys = sorted({k for q in vals for k in q.get('p', {})})
    bis = [q['bi'] for q in vals if q.get('bi')]
    return {'img': '__valmean__', 'p': {k: float(np.mean([q['p'][k] for q in vals if k in q.get('p', {})])) for k in keys},
            'bi': [float(v) for v in np.mean(np.array(bis), 0)] if bis else None}


def build_one(proc, imgs, prompt, target=None, device=None):
    if CFG.get('evid') and CUR['img'] == '__valmean__' and '__valmean__' not in EVID:
        EVID['__valmean__'] = _valmean()
    if CFG.get('evid') and CUR['img'] != '__none__':
        q = EVID.get(CUR['img']) or EVID.get(str(img_path(CUR['img'])))
        if q is None:
            raise SystemExit(f'no image evidence for {CUR["img"]}')
        prompt = E.evid_line(q) + prompt
    return _build_one(proc, imgs, prompt, target, device=device)


SP.build_one = build_one


def token_lp(model, proc, batch, sel=None):
    o = SP.model_fwd(model, proc, batch) if hasattr(SP, 'model_fwd') else model(**proc.model_input_keys(batch), use_cache=False, return_dict=True)
    ids, lab = batch['input_ids'][0], batch['labels'][0]; off = o.logits.shape[1] - len(ids)
    pos = torch.nonzero(lab[1:] != -100).squeeze(1)
    lp = torch.log_softmax(o.logits[0, off + pos].float(), -1)
    if sel is not None:     # 11-03 EYES_GENTOK: summed log probability of the selected target tokens over the number of target tokens
        g = lp.gather(1, lab[1:][pos].unsqueeze(1)).squeeze(1)
        return (g * sel.to(device=g.device, dtype=g.dtype)).sum() / g.shape[0]
    return lp.gather(1, lab[1:][pos].unsqueeze(1)).mean()


def negatives(rows, mode="size"):
    """metadata-matched hard negatives: same quintile of recorded log area, another patient, and a different BI-RADS group or
    at least two different descriptors. mode "random" (EYES_CFNEG=random): any other patient's image, no matching (the
    mDPO / MMed-RAG style control); its candidates are drawn at use time"""
    if mode == "random":
        return {i: None for i in range(len(rows))}
    if mode == "gen":     # 10-30 stage 4: accepted generated pairs (gen_gates.py pairs.jsonl) of one start fraction (EYES_GENFRAC) or all
        fr, P = os.environ.get('EYES_GENFRAC', ''), {}
        for l in open(os.environ['EYES_GENPAIRS'], encoding='utf-8'):
            if l.strip():
                q = json.loads(l)
                if not fr or abs(float(q['frac']) - float(fr)) < 1e-9:
                    P.setdefault(q['image_path'], []).append((q['pos'], list(q['negs'])))
        g = {i: ('gen', P[r['image_path']]) for i, r in enumerate(rows) if r['image_path'] in P}
        if os.environ.get('EYES_GENFALLBACK') == 'size':     # 10-31 stage 4: rows without an accepted pair keep the size-matched negative
            return {**negatives(rows, 'size'), **g}
        return g
    if mode == "boxnoise":    # 10-30: own frame with noise inside the ROI box; rows without a box get no negative (no centre fallback)
        return {i: mode for i, r in enumerate(rows) if BOX.get(r['image_path']) or BOX.get(str(img_path(r['image_path'])))}
    if mode in ("blank", "corrupt"):    # 10-27 blank: VIGIL-style blind counterfactual, the blank frame with its own evidence
        return {i: mode for i in range(len(rows))}     # line; 10-28 corrupt: mDPO-style crop of the own frame (corrupt_frame)
    from esd_lc import meta_ab
    from esd_ef import split_prompt
    keys = ('margin', 'shape', 'orientation', 'calcification', 'posterior', 'vascularity', 'echo'); info = []
    for r in rows:
        ab = meta_ab(split_prompt(r['input_prompt'])[1]); p = T0.X.parse(r['reference_report']); b = str(p.get('birads'))
        info.append((np.log(ab[0] * ab[1]) if ab else None, [str(p.get(k)) for k in keys], 'hi' if b in ('4a', '4b', '4c', '5', '6') else b))
    la = np.array([v[0] for v in info if v[0] is not None]); edges = np.quantile(la, [0.2, 0.4, 0.6, 0.8]) if len(la) else []
    q = [-1 if v[0] is None else int(np.searchsorted(edges, v[0])) for v in info]; by = {}    # -1: no recorded size
    for i, b in enumerate(q):
        by.setdefault(b, []).append(i)
    neg = {}
    for i, r in enumerate(rows):
        c = [j for j in by[q[i]] if str(rows[j]['patient_id']) != str(r['patient_id'])
             and (info[j][2] != info[i][2] or sum(a != b for a, b in zip(info[j][1], info[i][1])) >= 2)]
        if c:
            neg[i] = c
    return neg


SIZE_FIELD = re.compile('(大小：)([^；;。]*)')
HI = ('4a', '4b', '4c', '5', '6')


def _grp(r):
    b = str(T0.X.parse(r['reference_report']).get('birads'))
    return 'hi' if b in HI else ('benign' if b in ('2', '3') else 'other')


def _assoc(rows):
    """point-biserial correlation between the recorded log area and a 4a+ reference, over rows with a recorded size"""
    from esd_lc import meta_ab
    from esd_ef import split_prompt
    xy = [(np.log(ab[0] * ab[1]), _grp(r) == 'hi') for r in rows for ab in [meta_ab(split_prompt(r['input_prompt'])[1])] if ab]
    if len(xy) < 10:
        return float('nan'), len(xy)
    x, y = np.array([v[0] for v in xy]), np.array([v[1] for v in xy], float)
    return float(np.corrcoef(x, y)[0, 1]), len(xy)


def size_decorrelate(rows, mode, seed):
    """EYES_SIZEPERM (10-27, cause test for the modality shortcut): break the link between the recorded size and the report.
    'perm': the size value of every training prompt that has a size field is replaced by the value of a random permutation over
    those prompts (the marginal of size strings, '未提供' included, is kept). 'noise:S': both axes are scaled by exp(S*z/2),
    z ~ N(0,1), so the log area moves by S*z. Only the metadata segment's size value changes; image, other fields and target stay."""
    rng = np.random.default_rng(seed + 7); spans = []
    for r in rows:
        m = esd_ef.META_SEG.search(r['input_prompt']); f = SIZE_FIELD.search(m.group(1)) if m else None
        spans.append((m.start(1) + f.start(2), m.start(1) + f.end(2), f.group(2)) if f else None)
    vals = [s[2] for s in spans if s]; perm = rng.permutation(len(vals)); out, k, nchg = [], 0, 0
    for r, s in zip(rows, spans):
        q = dict(r)
        if s:
            if mode == 'perm':
                v = vals[perm[k]]
            elif mode.startswith('noise:'):
                fac = float(np.exp(float(mode.split(':', 1)[1]) * float(rng.standard_normal()) / 2))

                def scale(mm, fac=fac):
                    t = mm.group(0); d = len(t.split('.')[1]) if '.' in t else 0
                    return f'{max(float(t) * fac, 10.0 ** -d):.{d}f}'
                v = re.sub(r'\d+(?:\.\d+)?', scale, s[2], count=2)
            else:
                raise SystemExit(f'unknown EYES_SIZEPERM {mode}')
            q['input_prompt'] = r['input_prompt'][:s[0]] + v + r['input_prompt'][s[1]:]; k += 1; nchg += v != s[2]
        out.append(q)
    (b, nb), (a, na) = _assoc(rows), _assoc(out)
    print(f'[sizeperm] {mode}: {len(vals)} of {len(rows)} prompts have a size field, {nchg} values changed; '
          f'corr(log area, 4a+) before {b:+.3f} (n={nb}) after {a:+.3f} (n={na})', flush=True)
    return out


def cf_balance(rows, neg, mode):
    """EYES_CFBAL (10-27, innovation 1): weights for the necessity hinge, returned as w(i, j) for positive i and drawn negative j.
    Unweighted, the record-matched hinge pushes a benign report down on a 4a+ frame about 2.6 times as often as it pushes a 4a+
    report down on a benign frame (neg_audit.py, 10-27), because ~84% of the training positives are benign.
    'bh': per positive, benign (BI-RADS 2/3) and 4a+ positives carry the same total weight (this over-corrects the direction).
    'dir': per drawn pair, the two directions across the 4a threshold carry the same expected weight; other pairs keep weight 1,
    so the mean weight over draws stays 1."""
    if mode not in ('bh', 'dir') or not neg or not all(isinstance(v, list) for v in neg.values()):
        return lambda i, j: 1.0
    g = [_grp(r) for r in rows]
    if mode == 'bh':
        nb = sum(g[i] == 'benign' for i in neg); nh = sum(g[i] == 'hi' for i in neg)
        wb, wh = (nb + nh) / (2 * nb), (nb + nh) / (2 * nh)
        print(f'[cfbal] bh: benign positives {nb} weight {wb:.3f}; 4a+ positives {nh} weight {wh:.3f}; other {len(neg) - nb - nh} weight 1', flush=True)
        return lambda i, j: wb if g[i] == 'benign' else wh if g[i] == 'hi' else 1.0
    mbh = sum(sum(g[j] == 'hi' for j in js) / len(js) for i, js in neg.items() if js and g[i] == 'benign') / len(neg)
    mhb = sum(sum(g[j] == 'benign' for j in js) / len(js) for i, js in neg.items() if js and g[i] == 'hi') / len(neg)
    if not (mbh > 0 and mhb > 0):
        return lambda i, j: 1.0
    t = (mbh + mhb) / 2; cbh, chb = t / mbh, t / mhb
    print(f'[cfbal] dir: benign report down on a 4a+ frame {100 * mbh:.1f}% of draws, weight {cbh:.3f}; 4a+ report down on a '
          f'benign frame {100 * mhb:.1f}%, weight {chb:.3f}; other pairs weight 1', flush=True)
    return lambda i, j: cbh if (g[i] == 'benign' and g[j] == 'hi') else chb if (g[i] == 'hi' and g[j] == 'benign') else 1.0


def draw_negative(rows, NEG, i, r, cfg):
    """one counterfactual frame for positive i, as (j, images): the same draws, in the same order, as the 10-27 loop"""
    if NEG[i] == 'blank':
        return i, images_of(r, cfg, {}, blank=True)
    if NEG[i] == 'corrupt':
        return i, images_of(r, cfg, {}, corrupt=True)
    if NEG[i] == 'boxnoise':
        return i, images_of(r, cfg, {}, noise=True)
    if NEG[i] is None:
        j = random.randrange(len(rows))
        while str(rows[j]['patient_id']) == str(r['patient_id']):
            j = random.randrange(len(rows))
        return j, images_of(rows[j], cfg, {})
    j = random.choice(NEG[i])
    return j, images_of(rows[j], cfg, {})


def lse_weights(z):
    """d/dz_k of log(1 + sum_k exp(z_k)): the softmax over [0, z_1 .. z_K] without its first entry"""
    mx = max(0.0, max(z)); e = [math.exp(q - mx) for q in z]; d = math.exp(-mx) + sum(e)
    return [q / d for q in e]


def nce_term(gaps, tau):
    """log(K+1) - log(1 + sum_k exp(-gap_k / tau)) for one positive: the InfoNCE term with critic l(report | frame, record) / tau
    and no margin (Oord et al. 2018; Poole et al. 2019). Its mean over positives is the training-time InfoNCE estimate, in nats,
    of the lower bound on I(frame; report | record) when the negatives are iid draws from P(frame | record)"""
    z = [-g / tau for g in gaps]; mx = max(0.0, max(z))
    return math.log(len(gaps) + 1) - (mx + math.log(math.exp(-mx) + sum(math.exp(q - mx) for q in z)))


SUSP = {'margin': '不清', 'shape': '不规则', 'orientation': '垂直', 'calcification': '有', 'posterior': '衰减'}
SEG = re.compile('[^，,；;。\\n]+[，,；;。\\n]*')


def tgt_spans(tgt, keys, base):
    """character spans of the statements of the slots in keys: the punctuation-delimited segments of tgt whose removal changes the
    parse of one of those slots"""
    out = []
    for m in SEG.finditer(tgt):
        q = T0.X.parse(tgt[:m.start()] + tgt[m.end():])
        if any(str(q.get(k)) != str(base.get(k)) for k in keys):
            out.append((m.start(), m.end()))
    return out


def discordant(ref, e):
    """an edit is label-discordant when it moves the lesion across 4a under the lexicon: on a BI-RADS 2/3 reference it writes a
    suspicious value; on a 4a+ reference it removes every suspicious value the reference reports"""
    if str(ref.get('birads')) not in HI:
        return any(k in SUSP and str(v) == SUSP[k] for k, v in e)
    have = {k for k, v in SUSP.items() if str(ref.get(k)) == v}
    gone = {k for k, v in e if k in have and str(v) != SUSP[k]}
    return bool(have) and have <= gone


def span_sel(proc, batch, tgt, spans):
    """1.0 per target token of batch (label order) that overlaps one of spans, else 0.0; None without spans, or when the target tokens
    of the batch differ from those of tgt alone (then the offsets would not belong to these tokens)"""
    if not spans:
        return None
    lab = batch['labels'][0]; T = lab[lab != -100].tolist(); tok = proc.tokenizer
    enc = tok(tgt + (tok.eos_token or ''), add_special_tokens=False, return_offsets_mapping=True)
    if list(enc['input_ids']) != T:
        return None
    return torch.tensor([float(any(a < e and s < b for s, e in spans)) for a, b in enc['offset_mapping']])


def genvar_setup(rows, GEN):
    """11-03: the generated-hinge variants of EYES_GENADD. Returns (GW, GSEL, run_config keys).
    EYES_GENBAL=dir: weights per frame with a pair, up-edited and down-edited frames with the same total weight and mean weight 1
      (direction: the 'dir' of the frame's manifest lines in the samples directory of EYES_GENPAIRS; a frame with both or neither
      keeps weight 1).
    EYES_GENTOK=desc: for each generated negative, the spans of the statements its edit changes: each edited descriptor, and BI-RADS
      when the edit is label-discordant (discordant). The gap is then the summed log-probability difference over those tokens
      divided by the number of target tokens, so the margin keeps its whole-report scale."""
    bal, tok = os.environ.get('EYES_GENBAL', ''), os.environ.get('EYES_GENTOK', '')
    if bal not in ('', 'dir') or tok not in ('', 'desc'):
        raise SystemExit(f'EYES_GENBAL={bal} EYES_GENTOK={tok}: unknown mode')
    GW, GSEL, GV = {}, {}, {}
    if not (bal or tok):
        return GW, GSEL, GV
    gp = Path(os.environ['EYES_GENPAIRS']); ED = {}
    for l in open(gp, encoding='utf-8'):
        if l.strip():
            q = json.loads(l)
            for n, e in zip(q['negs'], q['edits']):
                ED[n] = [tuple(x) for x in e]
    if bal:
        md = {}
        for p in sorted(gp.parent.glob('manifest*.jsonl')):
            for l in open(p, encoding='utf-8'):
                if l.strip():
                    q = json.loads(l); md.setdefault(q['image_path'], set()).add(q['dir'])
        d = {i: (next(iter(md[rows[i]['image_path']])) if len(md.get(rows[i]['image_path'], ())) == 1 else 'other') for i in GEN}
        nu, nd = sum(v == 'up' for v in d.values()), sum(v == 'down' for v in d.values())
        if not (nu and nd):
            raise SystemExit(f'EYES_GENBAL=dir: frames up {nu}, down {nd}: nothing to balance')
        wu, wd = (nu + nd) / (2 * nu), (nu + nd) / (2 * nd)
        GW = {i: wu if v == 'up' else wd if v == 'down' else 1.0 for i, v in d.items()}
        GV['gen_bal'] = {'mode': bal, 'frames_up': nu, 'frames_down': nd, 'frames_other': len(d) - nu - nd, 'w_up': round(wu, 4), 'w_down': round(wd, 4)}
        print(f'[genvar] bal dir: frames up {nu} weight {wu:.3f}; down {nd} weight {wd:.3f}; other {len(d) - nu - nd} weight 1', flush=True)
    if tok:
        nn_ = nsp = ndis = nnoed = 0; share = []
        for i, pl in GEN.items():
            tgt = T0.placeholder(rows[i]['reference_report']); ref = T0.X.parse(tgt)
            for _, negs in pl:
                for xn in negs:
                    nn_ += 1; e = ED.get(xn)
                    if not e:
                        nnoed += 1; continue
                    dis = discordant(ref, e); ndis += dis
                    sp = tgt_spans(tgt, [k for k, _ in e] + (['birads'] if dis else []), ref)
                    if sp:
                        GSEL[i, xn] = sp; nsp += 1; share.append(sum(b - a for a, b in sp) / max(len(tgt), 1))
        GV['gen_tok'] = {'mode': tok, 'negatives': nn_, 'with_spans': nsp, 'label_discordant': ndis, 'without_edit': nnoed,
                         'span_char_share_mean': round(float(np.mean(share)), 4) if share else None}
        print(f'[genvar] tok desc: negatives {nn_}, with spans {nsp}, label-discordant {ndis}, without an edit {nnoed}; '
              f'selected share of the target characters: mean {np.mean(share) if share else float("nan"):.3f}, '
              f'max {max(share) if share else float("nan"):.3f}', flush=True)
    return GW, GSEL, GV


DEPLOYED_ADAPTER = (__import__('os').environ['SURB_ROOT'] + '/lexfix/interp/{seed}_a0.5/lora_adapter')


def swap_meta(prompt, donor):
    """the prompt with its metadata segment's content replaced by the donor prompt's (EYES_SWAPAUG)"""
    m, d = esd_ef.META_SEG.search(prompt), esd_ef.META_SEG.search(donor)
    if not m or not d:
        return prompt
    return prompt[:m.start(1)] + d.group(1) + prompt[m.end(1):]


# ---- 11-07 EYES_SU: shortcut uncertainty, definition B (draft 11-06, approved 11-07) ----
# For a case with frame x, own record r and reference report y, q(. | x, r') is the generator's distribution over the six BI-RADS
# categories at y's category token with teacher forcing (su_q6), for r' in {r, d_1 .. d_D, none}: the own record, D other patients'
# records from the same quintile of recorded lesion area (su_pools) and no record. U_B is the mean pairwise Jensen-Shannon
# divergence of these D + 2 distributions (nats, 0 <= U_B <= ln 2; su_dispersion): how far the conclusion moves when only the
# record changes. EYES_SU=b multiplies the size-matched necessity hinge of each case by su_weight(U_B), computed before the hinge's
# forward pass (su_step). The scale comes from the U_B of the last 256 ACTIVE hinge events only (z > 0: under EYES_CFFORM=hinge the
# only hinge terms with a gradient), so the weights average about 1 on the hinges that push and the total hinge strength stays that
# of d256evcf3; su_after adds an event's U_B to that window once its z is known. EYES_SU=shuf (ablation) applies the weight of the
# previous active hinge event's U_B instead: about the same weights on active hinges, given to other cases. With EYES_SU unset nothing
# below runs.
SU_CATS = ('2', '3', '4a', '4b', '4c', '5')


def su_js(p, q):
    """Jensen-Shannon divergence in nats between two discrete distributions (normalised here); 0 <= JS <= ln 2"""
    p = np.asarray(p, np.float64); q = np.asarray(q, np.float64); p = p / p.sum(); q = q / q.sum(); m = 0.5 * (p + q)

    def kl(a):
        k = a > 0
        return float(np.sum(a[k] * (np.log(a[k]) - np.log(m[k]))))
    return 0.5 * kl(p) + 0.5 * kl(q)


def su_dispersion(qs):
    """(U_B, JS(own, no record), mean JS(own, donor) or None) of the distributions qs, own record first and no record last"""
    k = len(qs)
    if k < 2:
        return 0.0, 0.0, None
    js = {(a, b): su_js(qs[a], qs[b]) for a in range(k) for b in range(a + 1, k)}
    don = [js[0, b] for b in range(1, k - 1)]
    return float(np.mean(list(js.values()))), js[0, k - 1], (float(np.mean(don)) if don else None)


def su_scale(v, clip):
    """the scale lam with mean(min(lam * v, clip)) = 1 over the values v (log-bisection: the mean is continuous and non-decreasing
    in lam); None when no lam reaches 1, i.e. when fewer than 1 / clip of the values are above 0"""
    v = np.asarray(v, np.float64); pos = v[v > 0]
    if not len(pos) or clip * len(pos) / len(v) < 1.0 + 1e-9:
        return None
    lo, hi = math.log(1.0 / (pos.max() * len(v))), math.log(clip / pos.min())
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.minimum(math.exp(mid) * v, clip).mean() < 1.0:
            lo = mid
        else:
            hi = mid
    return math.exp(hi)


def su_weight(u, win, warm, clip, mix=1.0):
    """hinge weight for the shortcut uncertainty u, given the window win of the U_B of recent active hinge events (u itself is not
    in it): 1 while the window holds fewer than warm values or when su_scale finds no scale; otherwise min(lam * u, clip) with
    lam = su_scale(win), i.e. weights proportional to U_B, capped at clip, with lam set so that they would average exactly 1 over
    the window (self-normalised truncated weights); then (1 - mix) + mix * w. Returns (w, state) with state 'warm', 'none' (no
    scale), 'cap' (capped) or 'ok'"""
    if len(win) < warm:
        return 1.0, 'warm'
    lam = su_scale(list(win), clip)
    if lam is None:
        return 1.0, 'none'
    w = min(lam * u, clip)
    return (1.0 - mix) + mix * w, ('cap' if lam * u >= clip else 'ok')


def su_pools(la, pid, meta):
    """record donors of definition B, per case: the other cases in the same quintile of recorded log area (edges as in negatives():
    quantiles 0.2 .. 0.8 of the cases with a recorded size; cases without one form group -1), from another patient, whose record text
    differs from the case's (meta None: no metadata segment, never a donor and no donors). Returns (pools, groups)"""
    v = np.array([x for x in la if x is not None], np.float64)
    edges = np.quantile(v, [0.2, 0.4, 0.6, 0.8]) if len(v) else []
    q = [-1 if x is None else int(np.searchsorted(edges, x)) for x in la]; by = {}
    for k, b in enumerate(q):
        if meta[k] is not None:
            by.setdefault(b, []).append(k)
    pools = {k: ([j for j in by.get(q[k], []) if str(pid[j]) != str(pid[k]) and meta[j] != meta[k]] if meta[k] is not None else [])
             for k in range(len(la))}
    return pools, q


def su_ids(tok):
    """token ids of the category readout, as esd_ef.py tf: the first token of each digit 2 .. 5, the token '4', and the tokens that
    write the sub-letter after '4' ('a', 'b', 'c' alone or followed by a non-ASCII character, as esd_train2.sub_token_ids)"""
    sub = {x: [] for x in 'abc'}
    for t in range(len(tok)):
        s = tok.decode([t]).strip()
        if s and s[0] in sub and (len(s) == 1 or not s[1].isascii()):
            sub[s[0]].append(t)
    return {'digit': [tok(d, add_special_tokens=False)['input_ids'][:1] for d in '2345'],
            'four': tok('4', add_special_tokens=False)['input_ids'][0], 'sub': [sub[x] for x in 'abc']}


def su_q6(model, proc, b, pre, ids):
    """the distribution over SU_CATS with teacher forcing, as esd_ef.py tf: b is a prompt batch (generation prompt, no target); the
    reference report up to its BI-RADS digit (pre) and the token '4' are appended; the digit distribution over 2, 3, 4, 5 is read at
    the last position of pre and the sub-letter distribution over a, b, c after '4'. Call under torch.no_grad()"""
    mi = proc.model_input_keys(b); x = mi['input_ids']
    x = torch.cat([x, torch.tensor([proc.tokenizer(pre, add_special_tokens=False)['input_ids'] + [ids['four']]], device=x.device, dtype=x.dtype)], 1)
    ex = {k: v for k, v in mi.items() if k not in ('input_ids', 'attention_mask')}
    o = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, return_dict=True, **ex)
    lg = torch.log_softmax(o.logits[0, -2:].float(), -1)
    dig = torch.softmax(torch.stack([torch.logsumexp(lg[0, g], 0) for g in ids['digit']]), -1)
    sub = torch.softmax(torch.stack([torch.logsumexp(lg[1, g], 0) for g in ids['sub']]), -1)
    return torch.cat([dig[:2], dig[2] * sub, dig[3:]]).double().cpu().numpy()


def su_prompts(p, donor_prompts):
    """the prompts of definition B: the own record, each donor's record (swap_meta, as EYES_SWAPAUG) and no record (the metadata
    segment replaced by esd_gpu's NOMETA, as motiv_nometa.sh builds val_nometa.jsonl)"""
    m = T0.G.META_RE.search(p)
    return [p] + [swap_meta(p, d) for d in donor_prompts] + [p[:m.start()] + T0.G.NOMETA + p[m.end():] if m else p]


def su_case(model, proc, r, cfg, dev, donor_prompts, ids, key='input_prompt'):
    """(U_B, JS(own, no record), mean JS(own, donor), distributions) of case r under the current model; None when its reference report
    has no BI-RADS digit. Forward only and in eval mode (no LoRA dropout, so the torch random stream is not used); the training mode
    is restored afterwards. The frame's views are built once, so every prompt carries the same frame and the same evidence line"""
    tgt = T0.placeholder(r['reference_report']); m = T0.G.BIRADS_DIGIT.search(tgt, max(tgt.find(esd_ef.CONC), 0))
    if m is None:
        return None
    was = model.training; model.eval()
    try:
        with torch.no_grad():
            imgs = images_of(r, cfg, {})
            qs = [su_q6(model, proc, build_one(proc, imgs, p, None, device=dev), tgt[:m.start(1)], ids) for p in su_prompts(r[key], donor_prompts)]
    finally:
        if was:
            model.train()
    return su_dispersion(qs) + (qs,)


def su_setup(rows, mode, rs, proc, out, p_cf, neg_mode, cf_k, cf_form):
    """EYES_SU (11-07). b: the size-matched hinge of case i is multiplied by su_weight(U_B of case i). shuf (ablation): U_B of case i is
    computed and logged in the same way, but the weight applied is su_weight of the U_B of the previous active hinge event. Both
    take the scale from the window of the U_B of the last N active hinge events (z > 0), which an event joins only after its own
    weight was applied (su_after), so in both arms the applied weights average about 1 on the hinges that carry a gradient: the
    same total hinge strength as d256evcf3. In shuf each active hinge thus gets su_weight of the U_B of the active hinge before it,
    against the window as it stands then, which already holds that U_B (so the scale differs by one value in N from the one that
    hinge had in b): about the same weights on active hinges (a one-step shift in a random permutation of the cases), no link to
    the case. Until the window holds W active values every weight is 1, so at a seed the two arms are the same run up to the end of
    the warm-up (up to the rounding of the GPU kernels).
    Donors come from random.Random(seed + 11), so the shared Python stream (hinge coin, negative draws) is not touched. Knobs
    (default): EYES_SU_DONORS (2), EYES_SU_WIN (256), EYES_SU_WARM (32), EYES_SU_CLIP (3), EYES_SU_MIX (1). Only for the hinge of
    d256evcf3: EYES_CF p > 0, EYES_CFNEG=size, EYES_CFK=1, EYES_CFFORM=hinge. S['cur'] carries an event from su_step to su_after;
    S['prev'] is the shuf source; S['act'] holds one entry per hinge event (su_finish: su_act.jsonl, active_share, w_mean_active)."""
    from collections import deque
    from esd_lc import meta_ab
    if mode not in ('b', 'shuf'):
        raise SystemExit(f'EYES_SU={mode}: unknown mode (b | shuf)')
    bad = [x for x, ok in ((f'EYES_CF with p > 0 (have p {p_cf})', p_cf > 0), (f'EYES_CFNEG=size (have {neg_mode})', neg_mode == 'size'),
                           (f'EYES_CFK=1 (have {cf_k})', cf_k == 1), (f'EYES_CFFORM=hinge (have {cf_form})', cf_form == 'hinge')) if not ok]
    if bad:
        raise SystemExit(f'EYES_SU={mode} is defined only for the plain size-matched hinge of d256evcf3: its weights are normalised over '
                         f'the active hinge terms (z > 0), the only ones with a gradient under the plain hinge with one negative; '
                         f'needs ' + '; '.join(bad))
    ev = os.environ
    D, N, W = int(ev.get('EYES_SU_DONORS') or 2), int(ev.get('EYES_SU_WIN') or 256), int(ev.get('EYES_SU_WARM') or 32)
    C, B = float(ev.get('EYES_SU_CLIP') or 3), float(ev.get('EYES_SU_MIX') or 1)
    if not (D >= 0 and N >= 2 and 2 <= W <= N and C >= 1.0 and 0.0 <= B <= 1.0):
        raise SystemExit(f'EYES_SU knobs out of range: donors {D} window {N} warm {W} clip {C} mix {B}')
    la, meta = [], []
    for r in rows:
        ab = meta_ab(esd_ef.split_prompt(r['input_prompt'])[1]); la.append(float(np.log(ab[0] * ab[1])) if ab else None)
        mm = esd_ef.META_SEG.search(r['input_prompt']); meta.append(mm.group(1) if mm else None)
    pools, grp = su_pools(la, [r['patient_id'] for r in rows], meta); ps = [len(pools[k]) for k in range(len(rows))]
    S = {'mode': mode, 'D': D, 'W': W, 'C': C, 'B': B, 'win': deque(maxlen=N), 'pools': pools, 'ids': su_ids(proc.tokenizer),
         'rng': random.Random(rs + 11), 'ev': [], 'nocat': 0, 'bad': 0, 'act': [], 'cur': None, 'prev': None,
         'fh': open(out / 'su_u.jsonl', 'w', encoding='utf-8')}
    if not all(S['ids']['sub']):
        raise SystemExit(f"EYES_SU: no sub-letter token for one of a/b/c ({[len(g) for g in S['ids']['sub']]})")
    S['cfg'] = {'mode': mode, 'definition': 'B: mean pairwise Jensen-Shannon divergence (nats) of the six-category BI-RADS distributions '
                'at the reference category token, teacher forced, over the own record, same-quintile donor records and no record',
                'donors': D, 'k_perturbed': D + 1, 'window': N, 'warm': W, 'clip': C, 'mix': B, 'donor_rng': 'seed+11',
                'normalised_over': 'the U_B of the last `window` active hinge events (z > 0), before the current event joins; '
                'weight 1 until `warm` of them', 'shuf_source': 'U_B of the previous active hinge event' if mode == 'shuf' else None,
                'groups': {str(g): grp.count(g) for g in sorted(set(grp))},
                'pool_median': float(np.median(ps)) if ps else None, 'pool_below_donors': int(sum(p < D for p in ps)),
                'no_metadata': int(sum(x is None for x in meta))}
    print(f'[su] mode {mode}: U_B over the own record, {D} same-quintile donors and no record; scale from the last {N} active hinges, '
          f'weight 1 until {W} of them, cap {C}, mix {B}; donor pool median {S["cfg"]["pool_median"]}, cases with fewer than {D} '
          f'donors {S["cfg"]["pool_below_donors"]}, without a metadata segment {S["cfg"]["no_metadata"]}', flush=True)
    return S


def su_step(S, model, proc, rows, i, cfg, dev, n):
    """the EYES_SU weight of the hinge of case i (sample n + 1), before its negative is drawn: U_B of case i under the current model
    (su_case), then su_weight against the window of the U_B of the last N active hinge events, which does not hold this event: of
    the own U_B (b) or of the U_B of the previous active hinge event (shuf; weight 1 before there is one). A case without a BI-RADS
    digit in its reference, or with a non-finite value, gets weight 1. su_after completes the event once its z is known"""
    pool = S['pools'][i]; dj = S['rng'].sample(pool, min(S['D'], len(pool))) if pool else []
    c = S['cur'] = {'seen': n + 1, 'case': rows[i].get('sample_id'), 'donors': [rows[j].get('sample_id') for j in dj], 'u': None, 'w': 1.0,
                    'state': 'nocat'}
    res = su_case(model, proc, rows[i], cfg, dev, [rows[j]['input_prompt'] for j in dj], S['ids'])
    if res is None:
        S['nocat'] += 1
        return 1.0
    u, jn, jd, qs = res
    if not (np.isfinite(u) and all(np.isfinite(q).all() for q in qs)):
        S['bad'] += 1; c['state'] = 'nonfinite'
        return 1.0
    us = u if S['mode'] == 'b' else S['prev']
    w, st = (1.0, 'warm') if us is None else su_weight(us, S['win'], S['W'], S['C'], S['B'])
    c.update({'u': u, 'w': w, 'state': st, 'src': us, 'jn': jn, 'jd': jd, 'qs': qs})
    return w


def su_after(S, n, neg, z):
    """completes the EYES_SU event of sample n + 1 once its hinge is known; active = z > 0, the only hinge terms with a gradient.
    Every hinge event gets an entry in S['act'] (seen, applied weight, active, state, case, negative, donors, U_B, z: su_act.jsonl);
    an event with a U_B gets its line in su_u.jsonl and, if active, its U_B joins the window and becomes the shuf source"""
    c, S['cur'] = S['cur'], None
    if c is None or c['seen'] != n + 1:
        raise RuntimeError(f'EYES_SU: su_after for sample {n + 1} without its su_step')
    a = bool(z > 0)
    S['act'].append((c['seen'], c['w'], float(a), c['state'], c['case'], neg, c['donors'], c['u'], round(float(z), 6)))
    if c['u'] is None:
        return
    S['ev'].append((c['u'], c['w'], c['state'], c['jn'], c['jd'], c['src'], a))
    e = {'seen': c['seen'], 'sample_id': c['case'], 'u': c['u'], 'w': c['w'], 'state': c['state'], 'active': int(a), 'z': round(float(z), 6),
         'neg': neg, 'js_none': round(c['jn'], 6), 'js_donor': None if c['jd'] is None else round(c['jd'], 6), 'donors': c['donors'],
         'q': [[round(float(x), 4) for x in q] for q in c['qs']]}
    if S['mode'] == 'shuf':
        e['u_src'] = c['src']
    S['fh'].write(json.dumps(e) + '\n'); S['fh'].flush()
    if a:
        S['win'].append(c['u']); S['prev'] = c['u']


def su_rec(S):
    """EYES_SU fields of a 50-sample log record: U_B events so far, cases skipped, active U_B values in the window (the weighting
    starts at W); over the last 50 U_B events the mean U_B, the mean and largest applied weight and the share capped; over the last
    50 hinge events the mean applied weight on the active ones (about 1 after the warm-up)"""
    e = S['ev'][-50:]; r = {'su_n': len(S['ev']), 'su_skip': S['nocat'] + S['bad'], 'su_win': len(S['win'])}
    if e:
        r.update({'su_u': round(float(np.mean([x[0] for x in e])), 5), 'su_w': round(float(np.mean([x[1] for x in e])), 3),
                  'su_wmax': round(float(max(x[1] for x in e)), 3), 'su_cap': round(float(np.mean([x[2] == 'cap' for x in e])), 3)})
    wa = [x[1] for x in S['act'][-50:] if x[2] > 0]
    if wa:
        r['su_wa'] = round(float(np.mean(wa)), 3)
    return r


def su_finish(S, out, log):
    """whole-run EYES_SU summary: printed, written to the train log and stored in run_config.json as su_summary (main() adds the
    glasses afterwards). Over the U_B events: counts, U_B quantiles, u_mean_q1 / u_mean_q4 (first and last quarter of the events),
    u_mean_active / u_mean_inactive (events whose hinge was / was not active: why the window holds active events only); the applied
    weights after the warm-up, all of them (w_mean .. cap_share, ess_share_all) and on active hinges (post_active, w_mean_active_post,
    ess_share: the stop rule's effective-sample share). Over every hinge event (S['act']; warm-up and no-category events included,
    with weight 1): hinge_events, active_share and w_mean_active (mean applied weight on active hinges), the effective hinge
    strength that SU and SHUF must share for SU - SHUF to isolate the case link; su_act.jsonl keeps one line per hinge event"""
    S['fh'].close(); e = S['ev']; u = np.array([x[0] for x in e], np.float64); post = [x for x in e if x[2] != 'warm']
    pa = [x for x in post if x[6]]; w = np.array([x[1] for x in post], np.float64); wp = np.array([x[1] for x in pa], np.float64)
    jd = [x[4] for x in e if x[4] is not None]; k = len(u) // 4; ua = [x[0] for x in e if x[6]]; ui = [x[0] for x in e if not x[6]]
    r6 = lambda x: round(float(x), 6)
    ess = lambda v: round(float(v.sum() ** 2 / (len(v) * (v ** 2).sum())), 4) if len(v) and (v ** 2).sum() > 0 else None
    sm = {'su_summary': 1, 'mode': S['mode'], 'events': len(e), 'warm': len(e) - len(post),
          'no_scale': int(sum(x[2] == 'none' for x in post)), 'no_category': S['nocat'], 'nonfinite': S['bad'],
          'u_mean': r6(u.mean()) if len(u) else None, 'u_q10': r6(np.quantile(u, 0.1)) if len(u) else None,
          'u_q50': r6(np.quantile(u, 0.5)) if len(u) else None, 'u_q90': r6(np.quantile(u, 0.9)) if len(u) else None,
          'u_max': r6(u.max()) if len(u) else None, 'u_below_1e-4': round(float(np.mean(u < 1e-4)), 4) if len(u) else None,
          'u_mean_q1': r6(u[:k].mean()) if k else None, 'u_mean_q4': r6(u[-k:].mean()) if k else None,
          'u_mean_active': r6(np.mean(ua)) if ua else None, 'u_mean_inactive': r6(np.mean(ui)) if ui else None,
          'js_none_mean': r6(np.mean([x[3] for x in e])) if e else None, 'js_donor_mean': r6(np.mean(jd)) if jd else None,
          'w_mean': round(float(w.mean()), 4) if len(w) else None, 'w_sd': round(float(w.std()), 4) if len(w) else None,
          'w_min': round(float(w.min()), 4) if len(w) else None, 'w_max': round(float(w.max()), 4) if len(w) else None,
          'cap_share': round(float(np.mean([x[2] == 'cap' for x in post])), 4) if post else None, 'ess_share_all': ess(w),
          'post_active': len(pa), 'w_mean_active_post': round(float(wp.mean()), 4) if len(wp) else None, 'ess_share': ess(wp),
          'window_final': len(S['win'])}
    act = S['act']; wa = [x[1] for x in act if x[2] > 0]
    sm.update({'hinge_events': len(act), 'active_share': round(float(np.mean([x[2] for x in act])), 4) if act else None,
               'w_mean_active': round(float(np.mean(wa)), 4) if wa else None})
    with open(out / 'su_act.jsonl', 'w', encoding='utf-8') as f:
        for s_, x, y, st, ca, ng, dn, uu, z in act:
            f.write(json.dumps({'seen': s_, 'case': ca, 'neg': ng, 'donors': dn, 'u': uu, 'w': x, 'state': st, 'z': z, 'active': int(y > 0)}) + '\n')
    print(json.dumps(sm), flush=True); log.write(json.dumps(sm) + '\n'); log.flush()
    p = out / 'run_config.json'; rc = json.load(open(p)); rc['su_summary'] = sm; json.dump(rc, open(p, 'w'), indent=1)


def cmd_train_eyes(a):
    """esd_sp's training loop, plus the optional image-necessity hinge (EYES_CF) and the optional start from the deployed
    adapter (EYES_INIT=deployed); without either it is esd_sp train. EYES_SWAPAUG=p (10-22, the Words or Vision baseline): with
    probability p the training prompt carries another patient's record (random donor, same image, same target report).
    10-28: EYES_CFFORM=lse replaces the hinge by tau * log(1 + sum_k exp((m - gap_k) / tau)) over EYES_CFK iid negatives
    (EYES_CFTAU, default 0.05): K=1 is the smooth (logistic) hinge, tau -> 0 gives the hinge back; for K>1 the softmax weights
    come from a no-grad pass and only the negatives with weight > 1e-4 are run again with gradients (another LoRA-dropout draw)
    11-01: EYES_GENADD=1 (with EYES_CFNEG=gen) keeps the size-matched negative of every row and adds the generated hinge on rows with
    an accepted pair; its coin and draws come from its own generator, so the size hinge draws exactly what d256evcf3 draws from the
    shared Python stream (the extra forward passes still move the torch stream, so dropout is not paired)
    11-07: EYES_SU=b | shuf (su_setup) weights the size-matched hinge by the shortcut uncertainty U_B (definition B), scaled over the
    U_B of the last 256 active hinges so that the total hinge strength stays that of d256evcf3; its passes run in eval mode under
    no_grad with their own generators, so the hinge draws and the dropout of the training passes stay those of d256evcf3"""
    p_cf, m_cf, w_cf = CFG.get('cf', [0.0, 0.0, 0.0]); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rs = int(a.seed[1:]); random.seed(rs); np.random.seed(rs); torch.manual_seed(rs)
    dev = torch.device('cuda'); cfg = {'lesion': 'none', 'noevid': False, 'format': 'single_prompt_with_metadata'}
    proc = T0.s5.HuluMedProcessorCompat(T0.G.BASE, image_max_size=256)
    init = CFG.get('init', 'fresh')
    iseed = os.environ.get('EYES_INIT_SEED') or a.seed     # 11-02: start from the deployed adapter of iseed; a.seed keeps the randomness
    model = SP.load_model('fresh', a.seed) if init == 'fresh' else SP.load_model(None, a.seed, base_adapter=DEPLOYED_ADAPTER.format(seed=iseed), trainable=True)
    model.config.use_cache = False
    if CFG.get('enc'):
        print('[eyes] glasses encoder tensors loaded:', E.wear_glasses(model, CFG['enc']), flush=True)
    rows = [json.loads(l) for l in open(f'{T0.MAN}/train.jsonl', encoding='utf-8') if l.strip()]
    rows = [r for r in rows if r.get('image_path') and Path(img_path(r['image_path'])).exists() and T0.placeholder(r['reference_report'])]
    neg_mode = os.environ.get("EYES_CFNEG", "size"); random.shuffle(rows); s_perm = os.environ.get('EYES_SIZEPERM', '')
    if os.environ.get('EYES_SMOKE_GENFIRST') and os.environ.get('EYES_GENPAIRS'):     # 10-31, smoke runs only: frames with generated pairs first
        _gp = {json.loads(_l)['image_path'] for _l in open(os.environ['EYES_GENPAIRS'], encoding='utf-8') if _l.strip()}
        rows.sort(key=lambda _r: _r['image_path'] not in _gp)
    cf_k = int(os.environ.get('EYES_CFK', '1') or 1); cf_form = os.environ.get('EYES_CFFORM', 'hinge') or 'hinge'
    cf_tau = float(os.environ.get('EYES_CFTAU', '0.05') or 0.05)
    if cf_form not in ('hinge', 'lse') or cf_k < 1 or cf_tau <= 0 or (cf_k > 1 and (cf_form != 'lse' or neg_mode in ('blank', 'corrupt', 'boxnoise', 'gen'))):
        raise SystemExit(f'EYES_CFK={cf_k} EYES_CFFORM={cf_form} EYES_CFTAU={cf_tau} EYES_CFNEG={neg_mode}: K>1 needs lse and drawn negatives')
    if s_perm:
        rows = size_decorrelate(rows, s_perm, rs)
    NEG = negatives(rows, neg_mode) if p_cf > 0 else {}; cf_bal = os.environ.get('EYES_CFBAL', '')
    GADD = neg_mode == 'gen' and os.environ.get('EYES_GENADD') == '1'; GEN = {}; grng = random.Random(rs + 7)
    if GADD:     # 11-01 "add, not replace": NEG back to the size-matched negatives of every row, the generated pairs in GEN
        GEN = {i: v[1] for i, v in NEG.items() if isinstance(v, tuple) and v[0] == 'gen'}; NEG = negatives(rows, 'size')
    BW = cf_balance(rows, NEG, cf_bal)
    if (os.environ.get('EYES_GENBAL') or os.environ.get('EYES_GENTOK')) and not GADD:
        raise SystemExit('EYES_GENBAL / EYES_GENTOK need EYES_CFNEG=gen and EYES_GENADD=1')
    GW, GSEL, GV = genvar_setup(rows, GEN) if GADD else ({}, {}, {}); gsel_n = gsel_fb = 0     # 11-03 variants of the generated hinge
    SU = os.environ.get('EYES_SU', '')     # 11-07 shortcut uncertainty (definition B); unset: training exactly as before
    SUS = su_setup(rows, SU, rs, proc, out, p_cf, neg_mode, cf_k, cf_form) if SU else None; SUV = {'su': SUS['cfg']} if SU else {}
    p_sa = float(os.environ.get('EYES_SWAPAUG', '0') or 0); n_sa = 0
    params = [p for p in model.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    json.dump(vars(a) | ({'init_seed': iseed} if os.environ.get('EYES_INIT_SEED') else {}) | {'layout': cfg, 'base': str(T0.G.BASE), 'n_rows': len(rows), 'n_with_negative': len(NEG), 'cf_neg': neg_mode, 'swap_aug': p_sa, 'size_perm': s_perm, 'cf_bal': cf_bal, 'cf_k': cf_k, 'cf_form': cf_form, 'cf_tau': cf_tau, 'noise_t': NOISE_T if neg_mode == 'boxnoise' else None, 'noise_sched': NOISE_SCHED if neg_mode == 'boxnoise' else None, 'gen_pairs': os.environ.get('EYES_GENPAIRS') if neg_mode == 'gen' else None, 'gen_frac': os.environ.get('EYES_GENFRAC') if neg_mode == 'gen' else None, 'gen_fallback': os.environ.get('EYES_GENFALLBACK') if neg_mode == 'gen' else None, 'n_gen_rows': len(GEN) if GADD else sum(isinstance(v, tuple) and v[0] == 'gen' for v in NEG.values()), 'gen_add': GADD} | GV | SUV, open(out / 'run_config.json', 'w'), indent=1)
    log = open(out / 'train_log.jsonl', 'a', encoding='utf-8'); model.train(); step = n = 0; t0 = time.time(); agg, gap, act, nce = [], [], [], []; ggap, gact, sgap, sact = [], [], [], []
    for ep in range(a.epochs):
        for i, r in enumerate(rows):
            if a.max_steps and n >= a.max_steps:
                break
            tgt = T0.placeholder(r['reference_report']); prompt = r['input_prompt']
            if p_sa > 0 and random.random() < p_sa:
                j = random.randrange(len(rows))
                while str(rows[j]['patient_id']) == str(r['patient_id']):
                    j = random.randrange(len(rows))
                prompt = swap_meta(prompt, rows[j]['input_prompt']); n_sa += prompt != r['input_prompt']
            lp = token_lp(model, proc, SP.build_one(proc, images_of(r, cfg, {}), prompt, tgt, device=dev))
            (-lp / a.accum).backward(); agg.append(-float(lp))
            if i in NEG and random.random() < p_cf:
                if isinstance(NEG[i], tuple) and NEG[i][0] == 'gen':     # generated positive vs generated negative of the same frame
                    pp, nn = random.choice(NEG[i][1]); xn = random.choice(nn)
                    with torch.no_grad():
                        lpp = token_lp(model, proc, SP.build_one(proc, file_views(pp), prompt, tgt, device=dev))
                    lpn = token_lp(model, proc, SP.build_one(proc, file_views(xn), prompt, tgt, device=dev))
                    z = m_cf - (lpp - lpn)
                    h = torch.relu(z) if cf_form == 'hinge' else cf_tau * torch.nn.functional.softplus(z / cf_tau)
                    (w_cf * h / a.accum).backward()
                    gap.append(float(lpp - lpn.detach())); act.append(float(z.detach() > 0)); nce.append(nce_term([gap[-1]], cf_tau)); ggap.append(gap[-1]); gact.append(act[-1])
                elif cf_k == 1:
                    if SU:     # 11-07 EYES_SU: U_B under the current model and its weight; forward only, eval mode, own generator
                        suw = su_step(SUS, model, proc, rows, i, cfg, dev, n)
                    j, imgs = draw_negative(rows, NEG, i, r, cfg)
                    lpn = token_lp(model, proc, SP.build_one(proc, imgs, prompt, tgt, device=dev))
                    z = m_cf - (lp.detach() - lpn)
                    h = torch.relu(z) if cf_form == 'hinge' else cf_tau * torch.nn.functional.softplus(z / cf_tau)
                    hw = w_cf * BW(i, j)
                    if SU:
                        hw = hw * suw     # 11-07: the shortcut-uncertainty weight (EYES_SU=shuf: from the U_B of the previous active hinge)
                        su_after(SUS, n, rows[j].get('sample_id'), float(z.detach()))     # active iff z > 0; only then U_B joins the window
                    (hw * h / a.accum).backward()
                    gap.append(float(lp.detach() - lpn.detach())); act.append(float(z.detach() > 0)); nce.append(nce_term([gap[-1]], cf_tau)); sgap.append(gap[-1]); sact.append(act[-1])
                else:
                    lp0, bats = float(lp.detach()), []
                    for _ in range(cf_k):     # build each batch right after its draw: build_one reads the evidence line of CUR['img']
                        j, imgs = draw_negative(rows, NEG, i, r, cfg); bats.append((j, SP.build_one(proc, imgs, prompt, tgt, device=dev)))
                    with torch.no_grad():
                        gk = [lp0 - float(token_lp(model, proc, b)) for _, b in bats]
                    for (j, b), sk in zip(bats, lse_weights([(m_cf - g) / cf_tau for g in gk])):
                        if sk > 1e-4:
                            (w_cf * BW(i, j) * sk * token_lp(model, proc, b) / a.accum).backward()
                    gap.append(float(np.mean(gk))); act.append(float(min(gk) < m_cf)); nce.append(nce_term(gk, cf_tau))
            if GADD and i in GEN and grng.random() < p_cf:     # 11-01 "add, not replace": the generated hinge on top of the size one
                pp, nn = grng.choice(GEN[i]); xn = grng.choice(nn)
                bp = SP.build_one(proc, file_views(pp), prompt, tgt, device=dev); sel = None
                if GSEL:     # 11-03 EYES_GENTOK=desc: only the statements the edit changes; no span or no alignment: no hinge
                    sel = span_sel(proc, bp, tgt, GSEL.get((i, xn))); gsel_n += 1; gsel_fb += sel is None
                if not GSEL or sel is not None:
                    with torch.no_grad():
                        lpp = token_lp(model, proc, bp, sel)
                    lpn = token_lp(model, proc, SP.build_one(proc, file_views(xn), prompt, tgt, device=dev), sel)
                    z = m_cf - (lpp - lpn)
                    h = torch.relu(z) if cf_form == 'hinge' else cf_tau * torch.nn.functional.softplus(z / cf_tau)
                    (w_cf * GW.get(i, 1.0) * h / a.accum).backward()     # 11-03 EYES_GENBAL: per-frame direction weight (1 otherwise)
                    ggap.append(float(lpp - lpn.detach())); gact.append(float(z.detach() > 0))
            n += 1
            if n % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); step += 1
            if n % 50 == 0 or (a.max_steps and n <= 10):
                rec = {'seen': n, 'step': step, 'loss': round(float(np.mean(agg[-50:])), 4), 'gap': round(float(np.mean(gap[-50:])), 4) if gap else None,
                       'hinge_active': round(float(np.mean(act[-50:])), 3) if act else None, 'nce': round(float(np.mean(nce[-50:])), 4) if nce else None, 's_per_sample': round((time.time() - t0) / n, 3)}
                if SU:     # 11-07 EYES_SU fields
                    rec.update(su_rec(SUS))
                if neg_mode == 'gen':     # 10-31: the generated-pair branch on its own (the fallback branch shares gap / act)
                    rec.update({'gen_n': len(ggap), 'gen_gap': round(float(np.mean(ggap[-50:])), 4) if ggap else None,
                                'gen_active': round(float(np.mean(gact[-50:])), 3) if gact else None, 'size_n': len(sgap)})
                    if GSEL:
                        rec.update({'gen_sel_n': gsel_n, 'gen_sel_fallback': gsel_fb})
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if n % a.accum:
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(out / 'lora_adapter'))
    if SU:     # 11-07: whole-run summary of the shortcut uncertainty (train log; run_config.json su_summary)
        su_finish(SUS, out, log)
    if neg_mode == 'gen':     # 10-31: whole-run summary per branch
        sm = {'branch_summary': 1, 'gen_n': len(ggap), 'gen_gap_mean': round(float(np.mean(ggap)), 4) if ggap else None,
              'gen_active_mean': round(float(np.mean(gact)), 3) if gact else None, 'size_n': len(sgap),
              'size_gap_mean': round(float(np.mean(sgap)), 4) if sgap else None, 'size_active_mean': round(float(np.mean(sact)), 3) if sact else None}
        if GSEL:
            sm.update({'gen_sel_n': gsel_n, 'gen_sel_fallback': gsel_fb})
        print(json.dumps(sm), flush=True); log.write(json.dumps(sm) + '\n'); log.flush()
    print('DONE seen', n, 'steps', step, f'{(time.time() - t0) / max(1, n):.2f}s/sample', 'swapped records', n_sa, flush=True)
SP.prefix_of = lambda vl: E.prefix(vl, CFG)
_setup_eval = SP.setup_eval


def setup_eval(model_dir):
    cfg, proc, model = _setup_eval(model_dir)
    if CFG.get('enc'):
        print('[eyes] glasses encoder tensors loaded for decoding:', E.wear_glasses(model, CFG['enc']), flush=True)
    return cfg, proc, model


SP.setup_eval = setup_eval


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    assert getattr(esd_ef.s5.HuluMedProcessorCompat, '_eyes', None) == CFG, 'esd_ef builds its processor from another class'
    if cmd == 'gen':
        md = sys.argv[sys.argv.index('--model_dir') + 1]
        have = json.load(open(Path(md) / 'run_config.json')).get('eyes', E.DEPLOYED)
        if have != CFG:
            raise SystemExit(f'glasses mismatch: adapter {have} vs environment {CFG}')
    proc = T0.s5.HuluMedProcessorCompat(T0.G.BASE, image_max_size=256)
    print('[eyes]', json.dumps(CFG), '| self-test', json.dumps(E.self_test(proc)), '| boxes', len(BOX), flush=True)
    del proc
    if cmd == 'train':
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--seed', default='s42'); ap.add_argument('--lr', type=float, default=1e-4)
        ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--accum', type=int, default=8); ap.add_argument('--max_steps', type=int, default=0)
        ap.add_argument('--out_dir', required=True); cmd_train_eyes(ap.parse_args())
    else:
        SP.main()
    if cmd == 'train':
        p = Path(sys.argv[sys.argv.index('--out_dir') + 1]) / 'run_config.json'
        rc = json.load(open(p)); rc['eyes'] = CFG; json.dump(rc, open(p, 'w'), indent=1)


if __name__ == '__main__':
    main()
