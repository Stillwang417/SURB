#!/usr/bin/env python3
"""Lesion ROI crops from the image-only mask branch (expR18 U-Net, IN, 5-fold ensemble of one seed) for every image in the
given manifests. Writes <out>/<md5>_s{scale}.jpg crops and roi_index.jsonl (image_path -> box, area, crops, empty flag).
An empty prediction (< min_area px at 192²) falls back to the full frame, so a blank/grey image yields a blank crop."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, (__import__("os").environ["SURB_ROOT"] + "/mm_uncbirads")); sys.path.insert(0, (__import__("os").environ["SURB_ROOT"] + "/mm_uncbirads/reports"))
from mm_uncbirads.models.mask_decoders import build_mask_decoder_probe
from expR18_ablate import swap_bn_to_in

def load_rows(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def largest_component(m):
    try:
        from scipy import ndimage
        lab, n = ndimage.label(m)
        if n <= 1: return m
        sizes = ndimage.sum(m, lab, range(1, n + 1)); return lab == (int(np.argmax(sizes)) + 1)
    except Exception:
        return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifests", nargs="+", required=True); ap.add_argument("--out", default=(__import__("os").environ["SURB_ROOT"] + "/reveal_etsp/roi_crops"))
    ap.add_argument("--ckpt_dir", default=(__import__("os").environ["SURB_ROOT"] + "/mm_uncbirads/reports/expR18_unet_fulltrain")); ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--scales", default="1.5,3.0"); ap.add_argument("--min_side", type=int, default=128); ap.add_argument("--min_area", type=int, default=20)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); scales = [float(s) for s in a.scales.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); models = []
    for f in range(5):
        p = Path(a.ckpt_dir) / f"ckpt_seed{a.seed}_fold{f}.pt"
        if not p.exists(): print("missing", p); continue
        obj = torch.load(p, map_location="cpu", weights_only=False); m = swap_bn_to_in(build_mask_decoder_probe("unet", base=24)); m.load_state_dict(obj["state_dict"]); models.append(m.to(dev).eval())
    assert models, "no mask checkpoints"; print(f"{len(models)} mask models", flush=True)
    paths = []
    for mf in a.manifests:
        for r in load_rows(mf):
            p = r.get("image_path")
            if p and Path(p).is_file() and p not in paths: paths.append(p)
    print("images", len(paths), flush=True)
    index_path = out / "roi_index.jsonl"; done = {}
    if index_path.exists():
        for l in open(index_path, encoding="utf-8"):
            if l.strip(): rec = json.loads(l); done[rec["image_path"]] = rec
    with open(index_path, "a", encoding="utf-8") as idx, torch.no_grad():
        for i, p in enumerate(paths):
            if p in done: continue
            img = Image.open(p).convert("RGB"); W, H = img.size
            x = torch.from_numpy(np.asarray(img.resize((192, 192))).astype("float32") / 255.0).permute(2, 0, 1)[None].to(dev)
            prob = 0
            for m in models:
                lo = m(x)
                if lo.shape[-2:] != (192, 192): lo = torch.nn.functional.interpolate(lo, size=(192, 192), mode="bilinear", align_corners=False)
                lo2 = m(torch.flip(x, [3]))
                if lo2.shape[-2:] != (192, 192): lo2 = torch.nn.functional.interpolate(lo2, size=(192, 192), mode="bilinear", align_corners=False)
                prob = prob + (torch.sigmoid(lo) + torch.flip(torch.sigmoid(lo2), [3])) / 2
            mk = (prob / len(models))[0, 0].cpu().numpy() >= 0.5; area = int(mk.sum()); empty = area < a.min_area
            key = hashlib.md5(str(Path(p).resolve()).encode()).hexdigest(); rec = {"image_path": p, "key": key, "mask_area_192": area, "empty": bool(empty), "crops": {}}
            if empty:
                box = [0, 0, W, H]
            else:
                mk = largest_component(mk); ys, xs = np.where(mk)
                sx, sy = W / 192.0, H / 192.0; box = [float(xs.min() * sx), float(ys.min() * sy), float((xs.max() + 1) * sx), float((ys.max() + 1) * sy)]
            rec["box"] = box; cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2; bw, bh = box[2] - box[0], box[3] - box[1]
            for s in scales:
                if empty:
                    crop = img
                else:
                    side = max(a.min_side, s * max(bw, bh)); x0, y0 = max(0, cx - side / 2), max(0, cy - side / 2); x1, y1 = min(W, cx + side / 2), min(H, cy + side / 2)
                    crop = img.crop((int(x0), int(y0), int(x1), int(y1)))
                cp = out / f"{key}_s{s:g}.jpg"; crop.save(cp, quality=95); rec["crops"][f"{s:g}"] = str(cp)
            idx.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 300 == 0: print(f"  {i+1}/{len(paths)}", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()
