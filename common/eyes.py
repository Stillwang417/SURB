#!/usr/bin/env python3
"""Ultrasound 'glasses' for Hulu-Med (validation only): geometry-faithful input and lesion-anchored views defined by the BI-RADS
lexicon's own references.

Why: the deployed recipe shrinks the 720x576 frame to a 256-px long side, so the median lesion box (9% x 7% of the frame) covers
about 1.7 visual tokens; and Hulu-Med's simple_batched_resize reads PIL .size, which is (width, height), as (height, width), so a
wide frame is resized to the transposed aspect ratio (a 256x205 frame becomes 210 wide x 252 high).

Settings come from the environment and are written to run_config.json, so that training and decoding see the same glasses:
  EYES_MAX    long side of the whole frame in pixels (deployed: 256)
  EYES_FIXAR  1 = hand the processor arrays, whose shape is (height, width), so the frame keeps its own aspect ratio
  EYES_VIEWS  comma list of extra views after the frame:
              fovea     lesion box + 25% margin, long side EYES_FOVEA (the lesion close-up of ViCrop / UltrasoundAgents)
              acoustic  posterior column under the lesion between the two columns of tissue at the same depth, each column
                        EYES_PANEL px square (BI-RADS defines posterior features against adjacent tissue at the same depth)
              window    beam-aligned acoustic window: one lesion width to each side, half a lesion height above, 1.5 below
  EYES_FOVEA  default 448; EYES_PANEL default 160
  EYES_CF     p,m,w: with probability p a training report is also scored under a metadata-matched hard negative image (same
              size quintile, another patient, different BI-RADS group or >= 2 different descriptors); hinge w * max(0, m - (lp_true -
              lp_negative)) on the mean token log-probability, so the report must depend on the image given the same metadata
"""
import json, os, sys
import numpy as np
from PIL import Image, ImageOps

ROI_INDEX = (__import__('os').environ['SURB_ROOT'] + '/reveal_etsp/roi_crops/roi_index.jsonl')
TAGS = {'fovea': '病灶局部放大：', 'acoustic': '病灶后方（中）与两侧同深度组织（左、右）对照：', 'window': '病灶声窗（含病灶后方）：'}
DEPLOYED = {'max': 256, 'fixar': False, 'views': [], 'fovea': 448, 'panel': 160}
BIG = 100000      # cap handed to the compat wrapper: views_of has already sized every image


def cfg_from_env(env=os.environ):
    views = [s for s in env.get('EYES_VIEWS', '').split(',') if s]
    bad = [s for s in views if s not in TAGS]
    if bad:
        raise SystemExit(f'unknown EYES_VIEWS {bad}')
    cfg = {'max': int(env.get('EYES_MAX', 256)), 'fixar': env.get('EYES_FIXAR', '0') == '1', 'views': views,
           'fovea': int(env.get('EYES_FOVEA', 448)), 'panel': int(env.get('EYES_PANEL', 160))}
    if env.get('EYES_CF'):    # image-necessity term: probability, margin (mean token log-prob), weight
        cfg['cf'] = [float(v) for v in env['EYES_CF'].split(',')]
    if env.get('EYES_INIT'):  # 'deployed' = continue from the deployed adapter of the same seed (default: fresh LoRA)
        cfg['init'] = env['EYES_INIT']
    if env.get('EYES_ENC'):   # glasses_encoder.pt of a lexicon-supervised glasses run: its trained blocks replace Hulu-Med's
        cfg['enc'] = env['EYES_ENC']
    if env.get('EYES_EVID'):  # evid_<set>.jsonl of eyes_evid.py: one line of image evidence (calibrated, cross-fitted) in the prompt
        cfg['evid'] = env['EYES_EVID']
    return cfg


EVID_NAMES = [('margin_unclear', '边界不清'), ('shape_irregular', '形态不规则'), ('orient_vertical', '纵横比>1'), ('calcification', '钙化'),
              ('posterior_any', '后方回声改变'), ('vascularity', '血流信号'), ('echo_anechoic', '无回声')]
BI_NAMES = ['2类', '3类', '4a类', '4b类', '4c类', '5类']


def evid_line(q):
    """the image evidence as one prompt line (percent); the text never contains metadata"""
    p = q.get('p', {}); parts = [f'{zh} {round(100 * p[k])}%' for k, zh in EVID_NAMES if k in p]
    bi = None if os.environ.get('EYES_EVID_NOBI') == '1' else q.get('bi'); tail = ('；BI-RADS ' + '，'.join(f'{n} {round(100 * v)}%' for n, v in zip(BI_NAMES, bi))) if bi else ''
    return '【图像证据，只看图像、不含病史】' + '，'.join(parts) + tail + '。\n'


def wear_glasses(model, path):
    """load the trained blocks of a glasses run into the language model's own vision encoder (same architecture); refuses if
    a tensor has another shape (e.g. a quantised layer) or the encoder cannot be found"""
    import torch
    sd = torch.load(path, map_location='cpu'); enc = None
    for n, m in model.named_modules():
        if type(m).__name__ == 'HulumedVisionEncoderModel':
            enc = m; break
    if enc is None:
        raise SystemExit('wear_glasses: no HulumedVisionEncoderModel in the model')
    own = enc.state_dict(); new = {}
    for k, v in sd.items():
        k2 = k if k in own else k.replace('.weight', '.base_layer.weight').replace('.bias', '.base_layer.bias')
        if k2 not in own or tuple(own[k2].shape) != tuple(v.shape):
            raise SystemExit(f'wear_glasses: {k} has no matching tensor of shape {tuple(v.shape)}')
        new[k2] = v.to(own[k2].dtype)
    enc.load_state_dict(new, strict=False)
    return len(new)


def _arrays_first(f):
    def g(images, *a, **k):
        conv = lambda im: np.asarray(im) if isinstance(im, Image.Image) else im
        return f([[conv(x) for x in im] if isinstance(im, (list, tuple)) else conv(im) for im in images], *a, **k)
    return g


def patch_processor(cfg, s5):
    """The compat wrapper leaves sizing to views_of; with fixar the processor sees (height, width) in the right order."""
    Cls = s5.HuluMedProcessorCompat
    if getattr(Cls, '_eyes', None) is not None:
        return
    init0 = Cls.__init__

    def init(self, *a, **k):
        k['image_max_size'] = BIG
        init0(self, *a, **k)
        m = sys.modules[type(self.image_processor).__module__]
        if cfg['fixar'] and not getattr(m, '_eyes_fixar', False):
            for name in ('simple_batched_resize', 'batched_resize'):
                if hasattr(m, name):
                    setattr(m, name, _arrays_first(getattr(m, name)))
            m._eyes_fixar = True
    Cls.__init__ = init
    Cls._eyes = cfg


def load_boxes(img_path):
    box = {}
    for line in open(ROI_INDEX, encoding='utf-8'):
        if line.strip():
            q = json.loads(line)
            if q.get('empty') or 'box' not in q:
                continue
            b = tuple(float(v) for v in q['box'])
            box[q['image_path']] = b; box[str(img_path(q['image_path']))] = b
    return box


def rgb(src):
    im = src if isinstance(src, Image.Image) else ImageOps.exif_transpose(Image.open(src))
    return im.convert('RGB')


def thumb(im, side):
    """the compat wrapper's own shrink (PIL thumbnail): never enlarges"""
    im = im.copy(); im.thumbnail((side, side)); return im


def fit(im, side):
    w, h = im.size; s = side / max(w, h)
    return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def crop(im, x0, y0, x1, y1):
    W, H = im.size
    x0, y0, x1, y1 = max(0, round(x0)), max(0, round(y0)), min(W, round(x1)), min(H, round(y1))
    return im.crop((x0, y0, x1, y1)) if x1 - x0 >= 4 and y1 - y0 >= 4 else None


def lesion_box(im, box):
    """the ROI-index box, or the central 30% of the frame when the frame has none (blank and unboxed frames)"""
    W, H = im.size
    if box and box[2] > box[0] and box[3] > box[1] and box[2] <= W + 2 and box[3] <= H + 2:
        return box
    return (0.35 * W, 0.35 * H, 0.65 * W, 0.65 * H)


def fovea(im, b, side):
    x0, y0, x1, y1 = b; m = 0.25 * max(x1 - x0, y1 - y0, 32)
    c = crop(im, x0 - m, y0 - m, x1 + m, y1 + m)
    return fit(c, side) if c is not None else None


def acoustic(im, b, side):
    W, H = im.size; x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0
    d = min(max(h, 0.08 * H), 0.25 * H); g = 0.25 * w
    post = crop(im, x0, y1, x1, y1 + d)
    left, right = crop(im, x0 - g - w, y1, x0 - g, y1 + d), crop(im, x1 + g, y1, x1 + g + w, y1 + d)
    left = right if left is None else left; right = left if right is None else right    # a lesion at the edge borrows the other side
    if post is None or left is None:
        return None
    out = Image.new('RGB', (3 * side + 8, side))
    for k, t in enumerate((left, post, right)):
        out.paste(t.resize((side, side), Image.BICUBIC), (k * (side + 4), 0))
    return out


def window(im, b, side):
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0
    c = crop(im, x0 - w, y0 - 0.5 * h, x1 + w, y1 + 1.5 * h)
    return fit(c, side) if c is not None else None


def views_of(src, box, cfg):
    """[frame, *views]; a view that cannot be cut repeats the frame, so the layout never changes"""
    im = rgb(src); frame = thumb(im, cfg['max']); b = lesion_box(im, box); out = [frame]
    for v in cfg['views']:
        x = fovea(im, b, cfg['fovea']) if v == 'fovea' else acoustic(im, b, cfg['panel']) if v == 'acoustic' else window(im, b, cfg['fovea'])
        out.append(frame if x is None else x)
    return out


def prefix(vl, cfg):
    tags = [TAGS[v] for v in cfg['views']]
    return '<image>' * vl[0] + '\n' + ''.join(t + '<image>' * n + '\n' for t, n in zip(tags, vl[1:]))


def self_test(proc):
    """a wide synthetic frame: grid (rows, cols) must be (41, 51) when the aspect ratio is kept"""
    a = np.zeros((576, 720, 3), np.uint8); a[:200] = 255
    ii = proc._manual_image_inputs([Image.fromarray(a)]); t, gh, gw = [int(x) for x in ii['grid_sizes'][0]]
    return {'grid_rows_cols': [gh, gw], 'aspect_kept': gw > gh}
