"""π1's robot-aware vision encoder with all seven training goals, at unit scale. Gate G2+ in GATES.md.

  prep   MoGe-2 normals for robot frames (every 4th frame) and frozen SmolLM2 caption embeddings for COCO
  train  same ViT as model.py, trained on robot frames (actions, depth, normals) + COCO (captions, contrastive,
         boxes, keypoints, segmentation); then gate G2+ and save the encoder for train.py --vit-init
Run with PYTHONPATH=/media/skr/storage/envs/pi1_parity_deps (pycocotools, MoGe).
"""
import argparse, glob, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from data import CACHE, TOK, Data
from model import ADIM, H, LM, SDIM, ViT, shift
from gates import chunk, mse8, gate, save, results, OUT, CKPT

D = "cuda"; COCO = Path("/media/skr/storage/datasets/coco128"); NORM = CACHE / "normals_every4.npy"; CAPE = COCO / "train/caption_emb.npy"; CAPE_V = COCO / "val/caption_emb.npy"
NC, NK, CL = 80, 17, 24                                                                   # classes, keypoints, caption tokens


# --- targets that need a GPU, made once ---------------------------------------------------------------------------------------
@torch.no_grad()
def prep():
    if not NORM.exists():
        from moge.model.v2 import MoGeModel
        m = MoGeModel.from_pretrained(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Ruicheng--moge-2-vitl-normal/snapshots/*/model.pt"))[0]).to(D).half().eval()
        n = len(np.load(CACHE / "main.npy", mmap_mode="r")); idx = np.arange(0, n, 4); tmp = NORM.with_suffix(".part.npy"); out = np.lib.format.open_memmap(tmp, "w+", np.float16, (len(idx), 2, 16, 16, 3)); t0 = time.time()
        for c, cam in enumerate(("main", "wrist")):
            x = np.load(CACHE / f"{cam}.npy", mmap_mode="r")
            for j in range(0, len(idx), 32):
                y = torch.from_numpy(np.ascontiguousarray(x[idx[j:j + 32]])).to(D).float() / 255
                o = m.infer(F.interpolate(y, 256, mode="bilinear").half(), resolution_level=0, num_tokens=256, use_fp16=True)["normal"].float().permute(0, 3, 1, 2)
                out[j:j + 32, c] = F.normalize(F.adaptive_avg_pool2d(o, 16), dim=1).permute(0, 2, 3, 1).cpu().numpy()
                if j % 6400 == 0: print("normals", cam, j, len(idx), f"{time.time() - t0:.0f}s", flush=True)
        out.flush(); del out; np.save(CACHE / "normals_every4_index.npy", idx); tmp.rename(NORM)
    for split, path in (("val", CAPE_V), ("train", CAPE)):
        if path.exists(): continue
        from transformers import LlamaModel
        lm = LlamaModel.from_pretrained(LM, dtype=torch.float16).to(D).eval(); TOK.pad_token = TOK.pad_token or TOK.eos_token; caps = json.load(open(COCO / split / "captions.json")); flat = [(i, c) for i, cs in enumerate(caps) for c in cs[:5]]
        E = np.zeros((len(caps), 5, lm.config.hidden_size), np.float16); cnt = np.zeros(len(caps), int)
        for j in range(0, len(flat), 1024):
            part = flat[j:j + 1024]; t = TOK([c for _, c in part], return_tensors="pt", padding=True, truncation=True, max_length=40).to(D)
            h = lm(**t).last_hidden_state.float(); e = (h * t.attention_mask[..., None]).sum(1) / t.attention_mask.sum(1, keepdim=True)
            for (i, _), v in zip(part, F.normalize(e, dim=-1).cpu().numpy()): E[i, cnt[i]] = v; cnt[i] += 1
        np.save(path, E); np.save(str(path).replace(".npy", "_count.npy"), cnt); print("caption embeddings", split, E.shape, flush=True)


# --- the heads ------------------------------------------------------------------------------------------------------------------
class Heads(nn.Module):
    def __init__(s, d=384, td=576):
        super().__init__()
        s.normal = nn.Linear(d, 12); s.seg = nn.Linear(d, 16 * (NC + 1)); s.box = nn.Linear(d, NC + 4); s.kp = nn.Linear(d, NK + 2 * NK)
        s.img_proj, s.txt_proj = nn.Linear(d, 256), nn.Linear(td, 256); s.t, s.b = nn.Parameter(torch.tensor(math.log(10.))), nn.Parameter(torch.tensor(-10.))
        s.tok = nn.Embedding(len(TOK), d); s.pos = nn.Parameter(torch.randn(CL, d) * .02)
        s.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 6, 4 * d, 0., batch_first=True, norm_first=True), 2); s.out_norm = nn.LayerNorm(d)

    def caption_logits(s, f, ids):
        x = s.tok(ids) + s.pos[:ids.shape[1]]; L = ids.shape[1]
        return s.out_norm(s.dec(x, f, tgt_mask=torch.triu(torch.full((L, L), float("-inf"), device=ids.device), 1))) @ s.tok.weight.T


def grid_targets(boxes, kpts):
    """CenterNet-style targets on the 8x8 token grid: which class has a box centre in each cell, its box, and keypoint cells + offsets."""
    n = len(boxes); cls = torch.zeros(n, 64, NC, device=D); reg = torch.zeros(n, 64, 4, device=D); rm = torch.zeros(n, 64, device=D, dtype=torch.bool)
    b = boxes.float(); ok = b[..., 4] >= 1; cx, cy = (b[..., 0] * 8).clamp(0, 7.999), (b[..., 1] * 8).clamp(0, 7.999); cell = cy.long() * 8 + cx.long()
    ii, jj = ok.nonzero(as_tuple=True); c = cell[ii, jj]; cls[ii, c, b[ii, jj, 4].long() - 1] = 1
    reg[ii, c] = torch.stack([cx[ii, jj] % 1, cy[ii, jj] % 1, b[ii, jj, 2].clamp(1e-3).log(), b[ii, jj, 3].clamp(1e-3).log()], -1); rm[ii, c] = True
    k = kpts.float(); vis = k[..., 2] > 0; kx, ky = (k[..., 0] * 8).clamp(0, 7.999), (k[..., 1] * 8).clamp(0, 7.999); kc = ky.long() * 8 + kx.long()
    return cls, reg, rm, kc, torch.stack([kx % 1, ky % 1], -1), vis


def coco_losses(h, f, img_seg, boxes, kpts, cap_ids, cap_emb):
    n = len(f); out = {}
    out["seg"] = F.cross_entropy(h.seg(f).view(n, 8, 8, 4, 4, NC + 1).permute(0, 5, 1, 3, 2, 4).reshape(n, NC + 1, 32, 32), img_seg.long())
    cls, reg, rm, kc, koff, vis = grid_targets(boxes, kpts); p = h.box(f)
    out["box"] = F.binary_cross_entropy_with_logits(p[..., :NC], cls, pos_weight=torch.tensor(20., device=D)) + (F.smooth_l1_loss(p[..., NC:][rm], reg[rm]) if rm.any() else p.sum() * 0)
    q = h.kp(f); heat = q[..., :NK].permute(0, 2, 1)                                                     # (n, 17, 64): which cell holds each keypoint
    if vis.any():
        ii, pp, kk = vis.nonzero(as_tuple=True); out["kpt"] = F.cross_entropy(heat[ii, kk], kc[ii, pp, kk]) + F.smooth_l1_loss(q[..., NK:].view(n, 64, NK, 2)[ii, kc[ii, pp, kk], kk], koff[ii, pp, kk])
    else: out["kpt"] = q.sum() * 0
    lg = h.caption_logits(f, cap_ids[:, :-1]); out["caption"] = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), cap_ids[:, 1:].reshape(-1), ignore_index=0)
    zi, zt = F.normalize(h.img_proj(f.mean(1)), dim=-1), F.normalize(h.txt_proj(cap_emb.float()), dim=-1); lab = 2 * torch.eye(n, device=D) - 1
    out["contrastive"] = -F.logsigmoid(lab * (zi @ zt.T * h.t.exp() + h.b)).sum() / n                       # SigLIP's sigmoid loss
    return out


# --- training and gate G2+ ------------------------------------------------------------------------------------------------------
def caption_batch(caps, k, rng):
    txt = [caps[i][rng.integers(len(caps[i]))] if caps[i] else "" for i in k]; ids = TOK(txt, add_special_tokens=False, truncation=True, max_length=CL - 2).input_ids
    bos = TOK.bos_token_id if TOK.bos_token_id is not None else 1; eos = TOK.eos_token_id; ids = [[bos] + x + [eos] for x in ids]
    return torch.tensor([x + [0] * (CL - len(x)) for x in ids], device=D)


def train(steps, bs=128, cb=128, two=False):  # two: actions and depth only, same steps and robot batches (compute control)
    torch.manual_seed(0); rng = np.random.default_rng(0); data = Data(); st, tr = data.demo, data.train[0]
    if not two:
     nidx = np.load(CACHE / "normals_every4_index.npy"); NRM = np.load(NORM, mmap_mode="r"); pos = {int(v): i for i, v in enumerate(nidx)}; tr_n = np.array([t for t in tr if t % 4 == 0])
     C = {k: np.load(COCO / f"train/{k}.npy", mmap_mode="r") for k in ("images", "seg", "boxes", "kpts")}; caps = json.load(open(COCO / "train/captions.json")); CE = np.load(CAPE, mmap_mode="r"); CN = np.load(str(CAPE).replace(".npy", "_count.npy"))
     good = np.flatnonzero(CN > 0)
    vit, h = ViT().to(D), Heads().to(D); opt = torch.optim.AdamW(list(vit.parameters()) + list(h.parameters()), 3e-4, weight_decay=1e-4)
    take = lambda arr, t: torch.from_numpy(np.asarray(arr[np.sort(t)])[np.argsort(np.argsort(t))]).to(D)
    W = dict(act=.5, depth=.3, normal=.3, seg=.5, box=.5, kpt=.3, caption=.3, contrastive=.1); t0 = time.time(); run = {}
    for i in range(steps):
        t = rng.choice(tr, bs); a, valid = chunk(data, t); v = valid[..., None].float(); s = torch.from_numpy((st.m["state"][t] - data.stats["state_mean"]) / data.stats["state_std"]).float().to(D)
        if not two: tn = rng.choice(tr_n, bs // 2); k = rng.choice(good, cb)
        with torch.autocast(D, torch.bfloat16):
            ims = [take(st.img["main"], t), take(st.img["wrist"], t)] + ([] if two else [take(st.img["main"], tn), take(st.img["wrist"], tn), take(C["images"], k)])
            f = vit(shift(torch.cat(ims).float()) / 127.5 - 1)
            fm, fw, nm, nw, fc = f[:bs], f[bs:2 * bs], f[2 * bs:2 * bs + bs // 2], f[2 * bs + bs // 2:3 * bs], f[3 * bs:]
            L = {"act": ((vit.act(torch.cat([fm.mean(1), fw.mean(1), s], -1)).view(-1, H, ADIM).float() - a).abs() * v).sum() / v.sum() / ADIM}
            dep = lambda ff, y: F.smooth_l1_loss(vit.depth(ff).float(), y.view(len(y), 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(len(y), 64, 4).float())
            L["depth"] = (dep(fm, take(st.dep["main"], t)) + dep(fw, take(st.dep["wrist"], t))) / 2
            if not two:
              nt = torch.from_numpy(np.stack([NRM[pos[int(x)]] for x in tn])).to(D).float().view(len(tn), 2, 8, 2, 8, 2, 3).permute(1, 0, 2, 4, 3, 5, 6).reshape(2, len(tn), 64, 12)
              L["normal"] = sum((1 - F.cosine_similarity(h.normal(ff).float().view(-1, 64, 4, 3), y.view(-1, 64, 4, 3), dim=-1)).mean() for ff, y in ((nm, nt[0]), (nw, nt[1]))) / 2
              L.update(coco_losses(h, fc, take(C["seg"], k), take(C["boxes"], k), take(C["kpts"], k), caption_batch(caps, k, rng), torch.from_numpy(np.stack([CE[j, rng.integers(CN[j])] for j in k])).to(D)))
        loss = sum(W[n] * l for n, l in L.items()); loss.backward(); torch.nn.utils.clip_grad_norm_(list(vit.parameters()) + list(h.parameters()), 1.); opt.step(); opt.zero_grad()
        for n_, l in L.items(): run[n_] = run.get(n_, 0) + float(l)
        if (i + 1) % 250 == 0: print(i + 1, {n_: round(v_ / 250, 3) for n_, v_ in run.items()}, f"{time.time() - t0:.0f}s", flush=True); run = {}
    if two: torch.save(vit.state_dict(), CKPT / "vit2x.pt"); return
    torch.save(vit.state_dict(), CKPT / "vit7.pt"); torch.save(h.state_dict(), CKPT / "vit7_heads.pt"); evaluate(vit, h, data)


@torch.no_grad()
def evaluate(vit, h, data):
    vit.eval(); h.eval(); st = data.demo; E = {k: [] for k in ("act", "depth", "depth0", "normal", "normal0")}; nidx = np.load(CACHE / "normals_every4_index.npy"); NRM = np.load(NORM, mmap_mode="r")
    pos = {int(v): i for i, v in enumerate(nidx)}; mean_n = F.normalize(torch.from_numpy(NRM[::50].astype(np.float32)).mean(0), dim=-1).to(D)   # baseline: the average normal of every cell
    for j in range(0, len(data.val), 256):
        t = data.val[j:j + 256]; a, valid = chunk(data, t); s = torch.from_numpy((st.m["state"][t] - data.stats["state_mean"]) / data.stats["state_std"]).float().to(D)
        f = vit(torch.cat([torch.from_numpy(st.img[c][t]).to(D) for c in ("main", "wrist")]).float() / 127.5 - 1); fm, fw = f.chunk(2)
        E["act"].append(mse8(vit.act(torch.cat([fm.mean(1), fw.mean(1), s], -1)).view(-1, H, ADIM), a, valid)); y = torch.from_numpy(st.dep["main"][t].astype(np.float32)).to(D)
        E["depth"].append(F.smooth_l1_loss(vit.depth(fm), y.view(len(y), 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(len(y), 64, 4), reduction="none").mean((1, 2))); E["depth0"].append(F.smooth_l1_loss(torch.zeros_like(y), y, reduction="none").mean((1, 2)))
        tn = [x for x in t if int(x) in pos]
        if tn:
            y = torch.from_numpy(np.stack([NRM[pos[int(x)], 0] for x in tn]).astype(np.float32)).to(D); ff = fm[[list(t).index(x) for x in tn]]
            p = F.normalize(h.normal(ff).view(-1, 8, 8, 2, 2, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, 16, 16, 3), dim=-1)
            ang = lambda q: torch.rad2deg(torch.acos((q * y).sum(-1).clamp(-1, 1))).mean((1, 2)); E["normal"].append(ang(p)); E["normal0"].append(ang(mean_n[0].expand_as(y)))
    C = {k: np.load(COCO / f"val/{k}.npy") for k in ("images", "seg", "boxes", "kpts")}; CE = torch.from_numpy(np.load(CAPE_V)[:, 0].astype(np.float32)).to(D)
    caps = json.load(open(COCO / "val/captions.json")); rng = np.random.default_rng(1); seg_ok, seg_bg, box_ok, kp_ok, zi = 0, 0, [], [], []; nll = 0.; ntok = 0
    for j in range(0, 5000, 250):
        k = np.arange(j, j + 250); f = vit(torch.from_numpy(C["images"][k]).to(D).float() / 127.5 - 1); n = len(k)
        sg = torch.from_numpy(C["seg"][k]).to(D).long(); ps = h.seg(f).view(n, 8, 8, 4, 4, NC + 1).permute(0, 1, 3, 2, 4, 5).reshape(n, 32, 32, NC + 1).argmax(-1)
        seg_ok += int((ps == sg).sum()); seg_bg += int((sg == 0).sum())
        cls, reg, rm, kc, koff, vis = grid_targets(torch.from_numpy(C["boxes"][k]).to(D), torch.from_numpy(C["kpts"][k]).to(D)); pb = h.box(f)[..., :NC].argmax(-1)
        ii, cc = rm.nonzero(as_tuple=True); box_ok += (pb[ii, cc] == cls[ii, cc].argmax(-1)).tolist()
        ii, pp, kk = vis.nonzero(as_tuple=True); kp_ok += (h.kp(f)[..., :NK].permute(0, 2, 1)[ii, kk].argmax(-1) == kc[ii, pp, kk]).tolist()
        zi.append(F.normalize(h.img_proj(f.mean(1)), dim=-1)); ids = caption_batch(caps, k, rng); lg = h.caption_logits(f, ids[:, :-1]); m = ids[:, 1:] != 0
        nll += float(F.cross_entropy(lg[m].float(), ids[:, 1:][m], reduction="sum")); ntok += int(m.sum())
    zi = torch.cat(zi)[:1000]; zt = F.normalize(h.txt_proj(CE[:1000]), dim=-1); r1 = float(((zt @ zi.T).argmax(-1) == torch.arange(1000, device=D)).float().mean())
    tr_caps = json.load(open(COCO / "train/captions.json")); cnt = np.bincount(np.concatenate([TOK(c[0], add_special_tokens=False).input_ids for c in tr_caps[::20] if c] + [[0]]), minlength=len(TOK)) + 1
    uni = np.log(cnt / cnt.sum()); ids = caption_batch(caps, np.arange(5000), rng)[:, 1:].cpu().numpy(); ids = ids[ids != 0]; uni_ppl = math.exp(-uni[ids].mean()); ppl = math.exp(nll / ntok)
    allb = np.concatenate([C["boxes"][..., 4][C["boxes"][..., 4] >= 1]]).astype(int); maj_box = np.bincount(allb).max() / len(allb)
    e = {k: float(torch.cat(v).mean()) for k, v in E.items()}; g2 = json.loads((OUT / "G2.json").read_text())["_baselines"]; total = 5000 * 1024
    gate("G2+a depth", round(e["depth"], 4), f"<= 0.5 x predicting zero ({e['depth0']:.4f})", e["depth"] <= .5 * e["depth0"])
    gate("G2+b actions vs blind", round(e["act"], 4), f"< blind ({g2['blind']:.4f})", e["act"] < g2["blind"])
    gate("G2+c actions vs 2-goal encoder (G2)", round(e["act"], 4), f"<= 1.05 x G2 encoder ({g2['vit']:.4f})", e["act"] <= 1.05 * g2["vit"], blocking=False)
    gate("G2+d normals, mean angle error (deg)", round(e["normal"], 2), f"< average-normal baseline ({e['normal0']:.2f})", e["normal"] < e["normal0"])
    gate("G2+e COCO segmentation pixel accuracy", round(seg_ok / total, 3), f"> all-background ({seg_bg / total:.3f})", seg_ok / total > seg_bg / total)
    gate("G2+f COCO box-centre class accuracy", round(float(np.mean(box_ok)), 3), f"> most common class ({maj_box:.3f})", np.mean(box_ok) > maj_box)
    gate("G2+g COCO keypoint cell accuracy", round(float(np.mean(kp_ok)), 3), "> 1/64 chance x 5 (0.078)", np.mean(kp_ok) > 5 / 64)
    gate("G2+h COCO caption perplexity", round(ppl, 1), f"< word-frequency baseline ({uni_ppl:.1f})", ppl < uni_ppl)
    gate("G2+i COCO caption->image retrieval R@1 (1000)", round(r1, 3), "> 10 x chance (0.010)", r1 > .01)
    results["_values"] = e; save("G2plus")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("which", choices=["prep", "train"]); p.add_argument("--steps", type=int, default=3000); p.add_argument("--two", action="store_true"); a = p.parse_args()
    prep() if a.which == "prep" else train(a.steps, two=a.two)
