"""COCO 2017 at 128 px for the extra vision objectives (π1's captions, contrastive, boxes/keypoints, segmentation).

Each image: shorter side resized to 128, centre crop 128x128. Targets in crop coordinates.
Out (/media/skr/storage/datasets/coco128/<split>/): images.npy uint8 (N,3,128,128), seg.npy uint8 (N,32,32) class per 4x4 cell
(0 background, 1-80 COCO classes), boxes.npy f16 (N,20,5) cx,cy,w,h in [0,1] + class (-1 padding), kpts.npy f16 (N,4,17,3) x,y in [0,1] + visibility,
captions.json (5 per image), info.json. Run: PYTHONPATH=<deps> python pi1_unit/build_coco.py
"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
from pycocotools import mask as M

SRC, DST, S, NB, NP = Path("/media/skr/storage/datasets/coco"), Path("/media/skr/storage/datasets/coco128"), 128, 20, 4
G = {}


def setup(split):
    inst = json.load(open(SRC / f"annotations/instances_{split}.json")); kp = json.load(open(SRC / f"annotations/person_keypoints_{split}.json")); cap = json.load(open(SRC / f"annotations/captions_{split}.json"))
    cats = sorted(c["id"] for c in inst["categories"]); G["cat"] = {c: i + 1 for i, c in enumerate(cats)}; G["split"] = split
    G["imgs"] = sorted(inst["images"], key=lambda r: r["id"]); by = lambda anns: {k: [a for a in v] for k, v in _group(anns).items()}
    G["inst"], G["kp"], G["cap"] = by(inst["annotations"]), by(kp["annotations"]), {k: [a["caption"].strip() for a in v] for k, v in _group(cap["annotations"]).items()}
    G["names"] = {i + 1: c["name"] for i, c in enumerate(sorted(inst["categories"], key=lambda c: c["id"]))}


def _group(anns):
    out = {}
    for a in anns: out.setdefault(a["image_id"], []).append(a)
    return out


def one(k):
    r = G["imgs"][k]; w, h = r["width"], r["height"]; s = S / min(w, h); nw, nh = round(w * s), round(h * s); ox, oy = (nw - S) // 2, (nh - S) // 2
    im = Image.open(SRC / G["split"] / r["file_name"]); im.draft("RGB", (nw * 2, nh * 2)); im = im.convert("RGB").resize((nw, nh), Image.BILINEAR).crop((ox, oy, ox + S, oy + S))
    anns = sorted((a for a in G["inst"].get(r["id"], []) if not a.get("iscrowd")), key=lambda a: -a["area"]); seg = np.zeros((h, w), np.uint8); boxes = np.full((NB, 5), -1, np.float32); j = 0
    for a in anns:                                                         # large first, small objects drawn on top
        rle = M.frPyObjects(a["segmentation"], h, w); seg[M.decode(M.merge(rle) if isinstance(rle, list) else rle) > 0] = G["cat"][a["category_id"]]
        x, y, bw, bh = a["bbox"]; x0, y0, x1, y1 = (np.clip([x * s - ox, y * s - oy, (x + bw) * s - ox, (y + bh) * s - oy], 0, S)) / S
        if j < NB and (x1 - x0) * S >= 4 and (y1 - y0) * S >= 4: boxes[j] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, G["cat"][a["category_id"]]]; j += 1
    seg = np.asarray(Image.fromarray(seg).resize((nw, nh), Image.NEAREST))[oy:oy + S, ox:ox + S][2::4, 2::4]
    kp = np.zeros((NP, 17, 3), np.float32); people = sorted((a for a in G["kp"].get(r["id"], []) if a["num_keypoints"] > 0), key=lambda a: -a["area"])[:NP]
    for p, a in enumerate(people):
        v = np.array(a["keypoints"], np.float32).reshape(17, 3); xy = (v[:, :2] * s - [ox, oy]) / S; inside = (xy >= 0).all(1) & (xy <= 1).all(1)
        kp[p, :, :2] = xy; kp[p, :, 2] = np.where(inside, v[:, 2], 0)
    return k, np.asarray(im).transpose(2, 0, 1), seg, boxes, kp


def build(split):
    setup(split); n = len(G["imgs"]); out = DST / split.replace("2017", ""); out.mkdir(parents=True, exist_ok=True); mm = np.lib.format.open_memmap
    I, Sg, B, K = mm(out / "images.npy", "w+", np.uint8, (n, 3, S, S)), mm(out / "seg.npy", "w+", np.uint8, (n, 32, 32)), mm(out / "boxes.npy", "w+", np.float16, (n, NB, 5)), mm(out / "kpts.npy", "w+", np.float16, (n, NP, 17, 3))
    with Pool(12, initializer=os.nice, initargs=(19,)) as pool:
        for c, (k, im, sg, bx, kp) in enumerate(pool.imap_unordered(one, range(n), chunksize=64)):
            I[k], Sg[k], B[k], K[k] = im, sg, bx, kp
            if c % 20000 == 0: print(split, c, n, flush=True)
    for a in (I, Sg, B, K): a.flush()
    json.dump([G["cap"].get(r["id"], []) for r in G["imgs"]], open(out / "captions.json", "w"))
    json.dump(dict(n=n, image_ids=[r["id"] for r in G["imgs"]], classes=G["names"], crop="shorter side 128, centre crop", seg_cell=4), open(out / "info.json", "w")); print("done", split, n, flush=True)


if __name__ == "__main__":
    for sp in sys.argv[1:] or ("val2017", "train2017"): build(sp)
