#!/usr/bin/env python3
"""abl_text_1107.py (11-07; CPU only). Written into setup/ by patch_rescore.sh, which runs `prep`; setup/abl_text_1107.sh
runs `score`, `ctl` and `check`. Report-generation text metrics (BLEU-1..4, ROUGE-L, CIDEr-D, descriptor and BI-RADS
macro-F1, kappa) for the ablation rows of Tables 4, 5 and D.4 (validation) and, only if the test splits are passed, for the
swapped-record row of Table 7 (test: all 444 reports and the primary 369), from saved decodes only.
No file of reveal_esd/code is changed and reveal_status/zs_score_<split>.json is only read. `score` imports zs_score.py as a
module and replaces gen_file, seeds_of and OUT in memory, for its own process only. zs_score.main() looks these names up as
module globals at call time (zs_score.py:137, :139, :193 of the 11-05 snapshot), so it reads the files of the model kind
    abl:<tag>@<seed>,<seed>,...   ->  reveal_esd_train/<tag>_<seed>/<EVO[split]>/gen_<cond>.jsonl
(the folders that the stored key 'generator' reads: eval, eval_test, eval_test_primary) and writes only
RUN/out/zs_score_<split>.json. Nothing is decoded; no GPU.
  prep CODE RUN SPLIT..  scorer check: zs_score.py holds the 11-06 lines (BLEU-2/3, BI-RADS F1) and writes its result only
                         through OUT, main() reads gen_file, seeds_of and OUT as globals, the abl kind resolves as intended
                         and the control reads the files of 'generator'; then the precheck: every decode file the scorer
                         reads for a key covers all reference cases; writes RUN/ready_<split>.txt with the control key first
  score SPLIT KEY        one abl: key through zs_score.main() into RUN/out/zs_score_<SPLIT>.json
  ctl SPLIT ST RUN       exit 0 if the control key in RUN/out/zs_score_<split>.json equals 'generator' in
                         ST/zs_score_<split>.json in every field
  check SPLIT ST RUN     after the scorer calls: the control again (if it differs, nothing is published); keys with wrong
                         repeats or missing text fields are left out; writes ST/abl_text_1107_<split>.json (the keys of this
                         run) and ST/abl_text_1107.tsv, and compares kappa with the printed tables (informational)"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True   # importing zs_score must not write reveal_esd/code/__pycache__
CODE = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/code'))
RUN = Path((__import__('os').environ['SURB_ROOT'] + '/reveal_esd/logs/abl_text_1107'))
S3, S5, S6 = 's42,s1337,s2024', 's42,s1337,s2024,s7,s99', 's42,s1337,s2024,s7,s99,s314'
V, T, P = 'val', 'test', 'primary'
CTL = 'abl:d256evcf3@' + S3      # the decode files of 'generator': must reproduce it in every field
# zs_score.py must hold each of these exactly once: the 11-06 lines (without them the rows have no BLEU-2/3 or BI-RADS F1),
# EVO, and its only output (OUT is its only path to reveal_status, json.dump its only write)
SRC = (("r['bleu2'], r['bleu3'] = ", '11-06 line BLEU-2/3'), ("r['bi_f1'] = ", '11-06 line BI-RADS F1'), ('EVO = {', 'EVO'),
       ("    out = OUT / f'zs_score_{split}.json'", 'output line'), ('json.dump(', 'json.dump'), ('reveal_status', 'reveal_status'))
TXT = ('bleu1', 'bleu2', 'bleu3', 'bleu4', 'rougeL', 'cider', 'desc', 'bi_f1', 'kappa_none')
CONDS4 = ('none', 'nometa', 'swap', 'metaonly')
F4, F3 = 0.0003, 0.0006   # tolerance: means of 4-decimal per-repeat values (fig_data2.json) | 3-decimal printed values
EXTRA = 'extra (not a paper row until Tables D.1/D.2 add repeat 314)'

# (key, splits, table, row as printed, {split: expected kappa means}, tolerance). Expected values: Table 4 and D.4 rows from
# the per-repeat kappa of fig_data2.json (snapshot 11-05); Table 5 rows from the "[s4boot ... level]" lines of
# eyes_s4_rep/genvar/1105/1105b.txt; Table 7 from heldout_{all,primary}_abl.txt line 9. Informational only.
ROWS = [
    (CTL, (V, T, P), 'control', 'SM, 3 repeats (Tables 4, 5, 7; = stored key generator)', {}, F3),
    ('abl:d256@' + S3, (V,), 'T4', 'One more epoch (neither)',
     {V: dict(kappa_none=0.5874, kappa_nometa=0.4237, kappa_swap=0.1092, kappa_metaonly=0.5318)}, F4),
    ('abl:d256cf@' + S3, (V,), 'T4', 'Necessity term only',
     {V: dict(kappa_none=0.5463, kappa_nometa=0.2939, kappa_swap=0.1109, kappa_metaonly=0.5381)}, F4),
    ('abl:d256ev3@' + S3, (V,), 'T4', 'Evidence line only',
     {V: dict(kappa_none=0.6717, kappa_nometa=0.5979, kappa_swap=0.2406, kappa_metaonly=0.3664)}, F4),
    ('abl:d256evcf3r@' + S3, (V,), 'T4', 'Random negatives',
     {V: dict(kappa_none=0.6604, kappa_nometa=0.6549, kappa_swap=0.6261, kappa_metaonly=-0.0019)}, F4),
    ('abl:d256evcf3nb@' + S3, (V,), 'T4', 'No category in the evidence line',
     {V: dict(kappa_none=0.6656, kappa_nometa=0.6578, kappa_swap=0.6225, kappa_metaonly=-0.0171)}, F4),
    ('abl:d256sa@' + S3, (V,), 'T4', 'Swapped-record augmentation without evidence line',
     {V: dict(kappa_none=0.5081, kappa_nometa=0.4483, kappa_swap=0.3927, kappa_metaonly=0.4950)}, F4),
    ('abl:d256ev3sa@' + S3, (V, T, P), 'T4/T7', 'Swapped-record augmentation with evidence line (T7: Swapped-record aug. + evidence)',
     {V: dict(kappa_none=0.6596, kappa_nometa=0.6179, kappa_swap=0.5630, kappa_metaonly=0.0757),
      T: dict(kappa_none=0.682, kappa_nometa=0.683, kappa_swap=0.610, kappa_metaonly=0.083),
      P: dict(kappa_none=0.596, kappa_nometa=0.566, kappa_swap=0.525, kappa_metaonly=0.038)}, F3),
    ('abl:d256evcf3@' + S5, (V,), 'T5', 'SM, 5 repeats', {V: dict(kappa_none=0.680, kappa_nometa=0.661, kappa_swap=0.661)}, F3),
    ('abl:d256evcf3@' + S6, (V,), 'T5', 'SM, 6 repeats', {V: dict(kappa_none=0.676, kappa_nometa=0.662, kappa_swap=0.657)}, F3),
    ('abl:d256evcf3w2@' + S3, (V,), 'T5/D4', 'w=2, 3 repeats',
     {V: dict(kappa_none=0.6516, kappa_nometa=0.6411, kappa_swap=0.6363, kappa_metaonly=0.0)}, F4),
    ('abl:d256evcf3w2@' + S6, (V,), 'T5', 'w=2, 6 repeats', {V: dict(kappa_none=0.648, kappa_nometa=0.642, kappa_swap=0.638)}, F3),
    ('abl:d256evcf3ga_smcfull_proj@' + S6, (V,), 'T5', 'SM+GCF, 6', {V: dict(kappa_none=0.639, kappa_nometa=0.620, kappa_swap=0.624)}, F3),
    ('abl:d256evcf3gat_smcfull_proj@' + S3, (V,), 'T5', 'SM+GCF_sent, 3', {V: dict(kappa_none=0.644, kappa_nometa=0.622, kappa_swap=0.626)}, F3),
    ('abl:d256evcf3gab_smcfull_proj@' + S3, (V,), 'T5', 'SM+GCF_dir, 3', {V: dict(kappa_none=0.654, kappa_nometa=0.649, kappa_swap=0.653)}, F3),
    ('abl:d256evcf3bal@' + S3, (V,), 'T5', 'SM-bal, 3', {V: dict(kappa_none=0.671, kappa_nometa=0.663, kappa_swap=0.661)}, F3),
    ('abl:d256evcf3bal@' + S5, (V,), 'T5', 'SM-bal, 5', {V: dict(kappa_none=0.677, kappa_nometa=0.670, kappa_swap=0.664)}, F3),
    ('abl:d256evcf3dir@' + S3, (V,), 'T5', 'SM-dir, 3', {V: dict(kappa_none=0.688, kappa_nometa=0.674, kappa_swap=0.667)}, F3),
    ('abl:d256evcf3dir@' + S5, (V,), 'T5', 'SM-dir, 5', {V: dict(kappa_none=0.685, kappa_nometa=0.665, kappa_swap=0.663)}, F3),
    ('abl:d256evcf3balgab_smcfull_proj@' + S3, (V,), 'T5', 'SM-bal+GCF_dir, 3',
     {V: dict(kappa_none=0.657, kappa_nometa=0.658, kappa_swap=0.614)}, F3),
    ('abl:d256evcf3dirgab_smcfull_proj@' + S3, (V,), 'T5', 'SM-dir+GCF_dir, 3',
     {V: dict(kappa_none=0.670, kappa_nometa=0.664, kappa_swap=0.668)}, F3),
    ('abl:d256evcf3m005@' + S3, (V,), 'D4', 'm=0.05',
     {V: dict(kappa_none=0.6902, kappa_nometa=0.6727, kappa_swap=0.6220, kappa_metaonly=0.0001)}, F4),
    ('abl:d256evcf3m2@' + S3, (V,), 'D4', 'm=0.2',
     {V: dict(kappa_none=0.6564, kappa_nometa=0.6566, kappa_swap=0.6553, kappa_metaonly=0.0)}, F4),
    ('abl:d256evcf3w05@' + S3, (V,), 'D4', 'w=0.5',
     {V: dict(kappa_none=0.6826, kappa_nometa=0.6468, kappa_swap=0.6263, kappa_metaonly=0.0004)}, F4),
    ('abl:d256evcf3bal@' + S6, (V,), EXTRA, 'SM-bal, 6 (sixth repeat scored 11-06)',
     {V: dict(kappa_none=0.676, kappa_nometa=0.667, kappa_swap=0.658)}, F3),
    ('abl:d256evcf3dir@' + S6, (V,), EXTRA, 'SM-dir, 6 (sixth repeat scored 11-06)',
     {V: dict(kappa_none=0.682, kappa_nometa=0.665, kappa_swap=0.661)}, F3),
]
META = {r[0]: r for r in ROWS}


def canon(v):
    """exact comparison that also treats NaN as equal to NaN: floats are written with repr, which round-trips"""
    return json.dumps(v, sort_keys=True)


def stop(msg, code=2):
    print(f'[abl_text] {msg}', flush=True)
    sys.exit(code)


def replace_file(src_text_or_path, dst, mode_from=None):
    """write dst through a temporary file in dst's folder (same file system), keeping the mode of mode_from"""
    dst = Path(dst); tmp = dst.with_name(f'.{dst.name}.abl_tmp')
    if isinstance(src_text_or_path, Path):
        shutil.copyfile(src_text_or_path, tmp)
    else:
        tmp.write_text(src_text_or_path, encoding='utf-8')
    if mode_from is not None and Path(mode_from).exists():
        shutil.copymode(mode_from, tmp)
    os.replace(tmp, dst)


def load_z(code, out=None):
    """import zs_score.py as the scorer runs it (code/ first on sys.path, setup/ removed), then add the abl kind in memory;
    with out, the result of main() goes to out/zs_score_<split>.json instead of reveal_status"""
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or '.').resolve() != here]
    sys.path.insert(0, str(code))
    import zs_score as Z
    g0, s0 = Z.gen_file, Z.seeds_of

    def gen_file(m, sp, sd, cd):
        if m.startswith('abl:'):
            return Z.TR / f"{m[4:].split('@', 1)[0]}_{sd}" / Z.EVO[sp] / f'gen_{cd}.jsonl'
        return g0(m, sp, sd, cd)

    def seeds_of(m):
        return tuple(m.split('@', 1)[1].split(',')) if m.startswith('abl:') and '@' in m else s0(m)
    Z.gen_file, Z.seeds_of = gen_file, seeds_of
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True); Z.OUT = Path(out)
    return Z


# ----------------------------------------------------------------------------------------------------------- prep
def ids_of(path, cache):
    """sample ids in a decode file and the number of lines that zs_score.jl would fail on"""
    if path in cache:
        return cache[path]
    ids, bad = set(), 0
    if path.exists():
        try:
            with open(path, encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            ids.add(str(json.loads(line)['sample_id']))
                        except Exception:
                            bad += 1
        except (UnicodeDecodeError, OSError):          # raised by the file iterator itself (e.g. invalid UTF-8)
            bad += 1
    cache[path] = (ids, bad, path.exists())
    return cache[path]


def paths(Z):
    """the abl kind resolves as intended; returns the number of control paths checked, or the reason it does not"""
    if Z.seeds_of(CTL) != tuple(Z.SEEDS) or Z.seeds_of('abl:d256evcf3@' + S6) != tuple(S6.split(',')):
        return 'the repeats of the abl kind are wrong'
    n = 0
    for sp in Z.REF:
        for sd in Z.SEEDS:
            for cd in Z.CONDS:
                if Z.gen_file(CTL, sp, sd, cd) != Z.gen_file('generator', sp, sd, cd):
                    return f'the control does not read the files of generator ({sp}, {sd}, {cd})'
                n += 1
    if Z.gen_file('abl:d256ev3sa@' + S3, P, 's42', 'none') != Z.TR / 'd256ev3sa_s42' / 'eval_test_primary' / 'gen_none.jsonl':
        return 'abl primary path wrong'
    if Z.gen_file('abl:d256evcf3bal@' + S6, V, 's314', 'swap') != Z.TR / 'd256evcf3bal_s314' / 'eval' / 'gen_swap.jsonl':
        return 'abl validation path wrong'
    return n


def src_check(code):
    """the text of zs_score.py: each line of SRC exactly once"""
    s = (Path(code) / 'zs_score.py').read_text(encoding='utf-8')
    bad = [f'{what} ({s.count(x)})' for x, what in SRC if s.count(x) != 1]
    if bad:
        stop('scorer check failed: zs_score.py does not hold exactly one ' + ', '.join(bad) + '; nothing scored', 3)


def prep(code, run, splits):
    code, run = Path(code), Path(run); run.mkdir(parents=True, exist_ok=True)
    try:
        src_check(code)
        Z = load_z(code)
        co = Z.main.__code__
        miss = [n for n in ('gen_file', 'seeds_of', 'OUT') if n not in co.co_names or n in co.co_varnames]
        if miss:
            stop(f'scorer check failed: main() does not look up {", ".join(miss)} as module globals; nothing scored', 3)
        n = paths(Z)
    except Exception as e:                                         # an import or call error counts as a failure
        stop(f'scorer check failed ({type(e).__name__}: {str(e)[:160]}); nothing scored', 3)
    if isinstance(n, str):
        stop(f'scorer check failed ({n}); nothing scored', 3)
    print(f'[abl_text] scorer check passed: 11-06 lines present, one output line through OUT, main() reads gen_file, '
          f'seeds_of and OUT at call time, the control reads the files of generator ({n} paths)', flush=True)
    cache, summary, details = {}, [], []
    for sp in splits:
        ref, rbad, rex = ids_of(Z.REF[sp] / 'val_none.jsonl', cache)
        (run / f'missing_{sp}.txt').write_text('', encoding='utf-8')
        if not ref or rbad:
            (run / f'ready_{sp}.txt').write_text('', encoding='utf-8')
            summary.append(f'[abl_text] precheck {sp}: reference file {Z.REF[sp] / "val_none.jsonl"} missing or unreadable; split not scored')
            continue
        ready, miss = [], []
        for key, sps, *_ in ROWS:
            if sp not in sps:
                continue
            hard, soft = [], []
            for sd in Z.seeds_of(key):
                for cd in CONDS4:
                    f = Z.gen_file(key, sp, sd, cd)
                    ids, bad, ex = ids_of(f, cache)
                    k = len(ids & ref)
                    if bad or k < len(ref):
                        why = f'{cd} {sd} {k}/{len(ref)}' + (' missing' if not ex else '') + (f' {bad} bad lines' if bad else '')
                        (soft if cd == 'metaonly' and not bad else hard).append(why)
            (miss if hard else ready).append(key)
            if hard:
                details.append(f'[abl_text]   {sp} {key}: ' + '; '.join(hard[:3]) + (' ...' if len(hard) > 3 else ''))
            elif soft:
                details.append(f'[abl_text]   {sp} {key}: blank cell incomplete ({"; ".join(soft[:2])}), kappa_metaonly partial')
        if CTL not in ready:
            ready = []
            note = 'control decodes incomplete, split not scored'
        else:
            ready = [CTL] + [k for k in ready if k != CTL]
            note = f'{len(ready)} of {len(ready) + len(miss)} keys ready'
        (run / f'ready_{sp}.txt').write_text(''.join(k + '\n' for k in ready), encoding='utf-8')
        (run / f'missing_{sp}.txt').write_text(''.join(k + '\n' for k in miss), encoding='utf-8')
        summary.append(f'[abl_text] precheck {sp} ({len(ref)} reference cases): {note}')
    for line in summary + details[:8]:
        print(line, flush=True)
    if len(details) > 8:
        print(f'[abl_text]   ... {len(details) - 8} more precheck lines in reveal_status/abl_text_1107.log', flush=True)
    (run / 'precheck.txt').write_text(''.join(x + '\n' for x in summary + details), encoding='utf-8')   # the driver logs it


# ---------------------------------------------------------------------------------------------------------- score
def score(split, key):
    if split not in (V, T, P) or not key.startswith('abl:') or '@' not in key:
        stop(f'score: expected val, test or primary and an abl:<tag>@<repeats> key, got {split!r} {key!r}; nothing scored')
    src_check(CODE)                                               # as in prep, in case zs_score.py changed since
    sys.argv = [str(CODE / 'zs_score.py'), split, key]           # what the scorer sees when it runs as a script
    Z = load_z(CODE, RUN / 'out')
    Z.main()


# ------------------------------------------------------------------------------------------------- ctl and check
def stored(st, split, tries=3, wait=5):
    """ST/zs_score_<split>.json, read only. Other scorers rewrite it in place, so a read that fails is tried again"""
    p = Path(st) / f'zs_score_{split}.json'
    for t in range(tries):
        try:
            return json.load(open(p, encoding='utf-8'))
        except Exception as e:
            err = e
            if t < tries - 1:
                time.sleep(wait)
    raise err


def control(st_all, mine):
    g, c = st_all.get('generator'), mine.get(CTL)
    if g is None or c is None:
        return False, 'control not comparable (' + ("'generator' missing in reveal_status" if g is None else 'control not scored') + ')'
    if canon(g) != canon(c):
        diff = [f for f in sorted(set(g) | set(c)) if canon(g.get(f)) != canon(c.get(f))]
        ex = '; '.join(f'{f} {canon(c.get(f))[:30]} vs stored {canon(g.get(f))[:30]}' for f in diff[:3])
        return False, f'control differs from generator in {len(diff)} fields ({ex})'
    return True, f'control equals generator in all {len(g)} fields'


def ctl(split, st, run):
    st, run = Path(st), Path(run)
    try:
        mine = json.load(open(run / 'out' / f'zs_score_{split}.json', encoding='utf-8'))
        st_all = stored(st, split)
    except Exception as e:
        stop(f'{split} control check: file unreadable ({e})', 4)
    ok, msg = control(st_all, mine)
    print(f'[abl_text] {split} {msg}', flush=True)
    sys.exit(0 if ok else 4)


def fmt(v, nd=6):
    return '' if v is None else (f'{v:.{nd}f}' if isinstance(v, (int, float)) else str(v))


def check(split, st, run):
    st, run = Path(st), Path(run); mp, pub = run / 'out' / f'zs_score_{split}.json', st / f'abl_text_1107_{split}.json'
    say = lambda m: print(f'[abl_text] {split} {m}', flush=True)
    rf = run / f'ready_{split}.txt'
    keys = [l.strip() for l in open(rf, encoding='utf-8') if l.strip()] if rf.exists() else []
    try:
        mine = json.load(open(mp, encoding='utf-8'))
    except Exception as e:
        say(f'verdict FAILED: {run.name}/out/{mp.name} unreadable ({e}); nothing published')
        return 1
    try:
        st_all = stored(st, split)
    except Exception as e:
        say(f'verdict FAILED: reveal_status/zs_score_{split}.json unreadable ({e}), so the control cannot be compared; nothing published')
        return 1
    ok, cmsg = control(st_all, mine)
    if not ok:
        say(f'verdict FAILED: {cmsg}; nothing published (the scores of this run stay in {run.name}/out/)')
        return 1
    drop = {}
    for k in keys:
        r = mine.get(k)
        if r is None:
            drop[k] = 'not scored'
        elif r.get('seeds') != k.split('@', 1)[1].split(','):
            drop[k] = f"repeats {r.get('seeds')}"
        elif any(f not in r for f in TXT):
            drop[k] = 'missing ' + ','.join(f for f in TXT if f not in r)
    good = [k for k in keys if k not in drop]
    head = ['split', 'key', 'table', 'row', 'repeats', *TXT, 'kappa_nometa', 'kappa_swap', 'kappa_metaonly', 'parse_none',
            'sens', 'spec', 'table_kappa_check']
    rows, nok, nexp = [], 0, 0
    for k in good:
        r = mine[k]; _, _, tab, name, exp, tol = META.get(k, (k, (), '?', '?', {}, F3)); e = exp.get(split, {})
        bad = [f'{f} {r.get(f, float("nan")):.4f} vs {v:.4f}' for f, v in e.items()
               if not (isinstance(r.get(f), (int, float)) and abs(r[f] - v) <= tol)]
        nexp += bool(e); nok += bool(e) and not bad
        mc = ('ok' if not bad else '; '.join(bad)) if e else ('equals generator' if k == CTL else 'no printed value')
        say(f"{k} | BLEU-1..4 {r['bleu1']:.3f} {r['bleu2']:.3f} {r['bleu3']:.3f} {r['bleu4']:.3f} ROUGE-L {r['rougeL']:.3f} "
            f"CIDEr-D {r['cider']:.2f} desc {r['desc']:.3f} BI-RADS F1 {r['bi_f1']:.3f} kappa {r['kappa_none']:.3f} | table kappa: {mc}")
        rows.append([split, k, tab, name, str(len(r['seeds']))] + [fmt(r.get(f)) for f in TXT]
                    + [fmt(r.get(f)) for f in ('kappa_nometa', 'kappa_swap', 'kappa_metaonly', 'parse_none', 'sens', 'spec')] + [mc])
    for k in ('deployed', 'generator'):        # stored keys of the same tables (read from reveal_status), for one file per table
        if isinstance(st_all.get(k), dict):
            r = st_all[k]
            rows.append([split, k, 'stored', 'stored key (Tables 4, 7, 8)', str(len(r.get('seeds', [])))] + [fmt(r.get(f)) for f in TXT]
                        + [fmt(r.get(f)) for f in ('kappa_nometa', 'kappa_swap', 'kappa_metaonly', 'parse_none', 'sens', 'spec')] + ['stored'])
    replace_file(json.dumps({k: mine[k] for k in good}, indent=1), pub, mode_from=pub)
    tsv = st / 'abl_text_1107.tsv'; old = []
    if tsv.exists():
        old = [l.rstrip('\n').split('\t') for l in open(tsv, encoding='utf-8') if l.strip()][1:]
        old = [o for o in old if o and o[0] != split]
    replace_file(''.join('\t'.join(x) + '\n' for x in [head] + old + rows), tsv, mode_from=tsv)
    mf = run / f'missing_{split}.txt'
    notready = [l.strip() for l in open(mf, encoding='utf-8') if l.strip()] if mf.exists() else []
    say(f'verdict OK: {cmsg}; {len(good)} of {len(keys)} keys scored, in reveal_status/{pub.name} and abl_text_1107.tsv'
        + (f"; left out: {', '.join(f'{k} ({v})' for k, v in drop.items())}" if drop else '')
        + (f"; not scored, decodes incomplete: {', '.join(notready)}" if notready else '')
        + f'; kappa within tolerance of the printed tables for {nok} of {nexp} keys')
    return 0


if __name__ == '__main__':
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ''), sys.argv[2:]
    if cmd == 'prep':
        prep(a[0], a[1], a[2:] or [V])
    elif cmd == 'score':
        score(a[0], a[1])
    elif cmd == 'ctl':
        ctl(a[0], a[1], a[2])
    elif cmd == 'check':
        sys.exit(check(a[0], a[1], a[2]))
    else:
        stop(f'unknown command {cmd!r} (prep, score, ctl, check)')
