"""Batches for the unit π1: images from RAM, plus text targets built automatically from labels and trajectories."""
import json
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer
from model import ADIM, H, LM, NCOEF, NMEM, VOCAB, Pi1Unit

CACHE, ROLL = Path("/media/skr/storage/datasets/pi1_unit/libero10_128"), Path("/media/skr/storage/datasets/pi1_unit/rollouts")
CAMERA = json.loads((Path(__file__).parent / "camera.json").read_text())
SEC, BACK = 20, 24      # simulator steps per second; the "finished" list fed as input is this many steps old
TOK = AutoTokenizer.from_pretrained(LM); NL = TOK("\n").input_ids[-1]
_memo = {}


def enc(text):
    if text not in _memo: _memo[text] = TOK(text, add_special_tokens=False).input_ids
    return _memo[text]


def pixel(task, p):
    """Gripper position (world, metres) -> pixel in the 128-px main camera. The dataset image is mirrored, hence 255 - u."""
    h = np.asarray(CAMERA[task]) @ np.append(p, 1.); return int(np.clip((255 - h[0] / h[2]) / 2, 0, 127)), int(np.clip(h[1] / h[2] / 2, 0, 127))


def motion_text(task, s0, s1, grip0, grip1):
    d = np.round((s1[:3] - s0[:3]) * 100).astype(int); names = (("forward", "back"), ("right", "left"), ("up", "down"))
    parts = [f"{n[0] if v > 0 else n[1]} {abs(v)} cm" for v, n in zip(d, names) if v] or ["hold still"]
    parts.append("close gripper" if grip1 > 0 > grip0 else "open gripper" if grip1 < 0 < grip0 else "keep gripper closed" if grip1 > 0 else "keep gripper open")
    u, v = pixel(task, s1[:3]); return f"Motion: {', '.join(parts)}, to ({u}, {v})\n"


done_text = lambda names: ", ".join(names) or "nothing"
prompt_text = lambda task, done: f"Task: {task}\nFinished: {done_text(done)}\n"
plan_text = lambda done, nxt: f"Plan: finished {done_text(done)}; next {nxt}\n"


def meta_text(speed=None, q=None):
    return (f"Speed: {speed}\n" if speed else "") + (f"Advantage: p{q}\n" if q is not None else "")


class Store:
    """One source of episodes. Rollouts have no latents, depth or subtask labels; those targets are left out for them."""
    def __init__(s, root, names):
        m = np.load(root / "meta.npz"); s.m = {k: m[k] for k in m.files}; s.names = names
        s.img = {c: np.load(root / f"{c}.npy", mmap_mode="r") for c in ("main", "wrist")}; s.lat, s.dep = ({c: np.load(root / f"{c}_{k}.npy", mmap_mode="r") for c in ("main", "wrist")} for k in ("latent", "depth"))
        s.n = len(s.m["task"]); s.has_sub = "subtask" in s.m; start, end = s.m["ep_start"], s.m["ep_end"]; s.plan, s.before = [None] * s.n, [()] * s.n
        if s.has_sub:
            for a in np.unique(start):
                seq, b = [], end[a] + 1
                for i in range(a, b):
                    n = names["subtasks"][str(int(s.m["subtask"][i]))]
                    if not seq or seq[-1] != n: seq.append(n)
                    s.plan[i] = (tuple(seq[:-1]), n)
                for i in range(a, b): s.before[i] = s.plan[max(a, i - BACK)][0]
        length = end - start + 1; s.speed = np.full(s.n, None, object)           # E7: real speed label, thirds within each task, successes only
        for k in np.unique(s.m["task"]):
            r = (s.m["task"] == k) & s.m["success"]
            if r.any():
                lo, hi = np.quantile(length[r & (start == np.arange(s.n))], [1 / 3, 2 / 3]); s.speed[r] = np.where(length[r] <= lo, "fast", np.where(length[r] <= hi, "normal", "slow"))
        s.u = np.full(s.n, np.nan, np.float32)                                    # E6: latest advantage quantile of every frame


class Data:
    def __init__(s, rollouts=(), heldout=5, batch_frac=0.5):
        s.names = json.loads((CACHE / "info.json").read_text()); s.demo = Store(CACHE, s.names); s.stores = [s.demo] + [Store(ROLL / r, s.names) for r in rollouts]; s.frac = batch_frac
        m = s.demo.m; rng = np.random.default_rng(0); held = [e for k in np.unique(m["task"]) for e in rng.permutation(np.unique(m["episode"][m["task"] == k]))[:heldout]]
        s.heldout = sorted(int(e) for e in held); out = np.isin(m["episode"], s.heldout); s.train = [np.flatnonzero(~out)] + [np.arange(r.n) for r in s.stores[1:]]; val = [e for i, e in enumerate(held) if i % heldout < 2]   # per task: 2 episodes to steer decisions, 3 untouched until the end
        s.val, s.test = (np.flatnonzero(np.isin(m["episode"], list(x)))[::6] for x in (val, set(held) - set(val))); s.eval = s.val
        a, st = m["action"][~out], m["state"][~out]; am, sd = a.mean(0), a.std(0) + 1e-6; k = np.arange(H); ix = s.train[0][m["ep_end"][s.train[0]] - s.train[0] >= H - 1][::7]
        dct = np.stack([np.cos(np.pi / H * (k + .5) * i) * np.sqrt((1 if i == 0 else 2) / H) for i in range(NCOEF)]); c = np.einsum("kh,bhd->bkd", dct, (m["action"][ix[:, None] + k] - am) / sd)
        z = s.demo.lat["main"][s.train[0][::197]].astype(np.float32)
        s.stats = dict(act_mean=am, act_std=sd, state_mean=st.mean(0), state_std=st.std(0) + 1e-6, dct_lo=c.min(0) - 1e-3, dct_hi=c.max(0) + 1e-3, lat_mean=z.mean((0, 2, 3)), lat_std=z.std((0, 2, 3)) + 1e-3)

    def task(s, k): return next(n for i, n in s.names["tasks"].items() if int(i) == k)

    def rows(s, store, t, model_tokens, rng=None, plan=True, motion=True, speed="label", q="table", act=True):
        """Token ids and segments. rng given = training, with dropout; otherwise exactly what was asked for."""
        m, ids, seg, slot = store.m, [], [], []
        for j, i in enumerate(t):
            task = s.task(int(m["task"][i])); sp = store.speed[i] if speed == "label" else speed; u = store.u[i]; qq = None if q == "table" else q; p, mo = plan and store.plan[i] is not None, motion
            if rng is not None:
                if np.isfinite(u) and rng.random() > .15: qq = int(min(rng.random() * u, .99) * 10) * 10       # q ~ U[0, u]: p0 covers all data, p90 only the best
                if rng.random() < .15: sp = None
                r = rng.random(); p, mo = p and r > .2, mo and r > .35                                        # reasoning dropout: every level must also work without the next
            A = enc(prompt_text(task, store.before[i])); B = enc(meta_text(sp, qq)) if sp or qq is not None else []; P = enc(plan_text(*store.plan[i])) if p else []
            e = min(i + H, m["ep_end"][i]); g = m["action"][:, 6]; M = TOK(motion_text(task, m["state"][i], m["state"][e], g[max(i - 1, m["ep_start"][i])], g[e]), add_special_tokens=False).input_ids if mo else []
            T = (model_tokens[j] + VOCAB).tolist() if act else []; row = A + B + P + M + T
            ids.append(row); seg.append([1] * len(A) + [2] * len(B) + [3] * len(P) + [4] * len(M) + [5] * len(T)); slot.append([0] * (len(row) - len(T)) + list(range(len(T))))
        L = max(map(len, ids)); pad = lambda x, v: torch.tensor([r + [v] * (L - len(r)) for r in x]); return pad(ids, 0), pad(seg, -1), pad(slot, 0)

    def fetch(s, store, t, rng=None, **kw):
        m, end, start = store.m, store.m["ep_end"][t], store.m["ep_start"][t]; ix = t[:, None] + np.arange(H); valid = ix <= end[:, None]; a = torch.from_numpy((m["action"][np.minimum(ix, end[:, None])] - s.stats["act_mean"]) / s.stats["act_std"]).float()
        past = np.maximum(t[:, None] - SEC * np.arange(NMEM, 0, -1), start[:, None]); dct = np.stack([np.cos(np.pi / H * (np.arange(H) + .5) * i) * np.sqrt((1 if i == 0 else 2) / H) for i in range(NCOEF)])
        c = np.einsum("kh,bhd->bkd", dct, a.numpy()); tok = np.clip(np.floor((c - s.stats["dct_lo"]) / (s.stats["dct_hi"] - s.stats["dct_lo"]) * 128), 0, 127).astype(int).reshape(len(t), -1)
        ids, seg, slot = s.rows(store, t, tok, rng, **kw); f = np.minimum(t + H, end); T = torch.from_numpy; left = end - t
        return dict(main=T(store.img["main"][t]), wrist=T(store.img["wrist"][t]), mem=T(store.img["main"][past.ravel()]).view(len(t), NMEM, 3, 128, 128), state=T((m["state"][t] - s.stats["state_mean"]) / s.stats["state_std"]).float(),
                    action=a, valid=T(valid), ids=ids, seg=seg, act_slot=slot, latent=torch.cat([T(store.lat[c][f]).flatten(2).transpose(1, 2) for c in ("main", "wrist")], 1), main_depth=T(store.dep["main"][t]), wrist_depth=T(store.dep["wrist"][t]),
                    steps=T(np.minimum(left, H)).float(), done=T(left < H), reward=T(np.where((left < H) & m["success"][t], Pi1Unit_gamma ** left, 0.)).float())

    def batch(s, n, rng):
        """First half: random states. Second half: the same episodes one chunk later (bootstraps the value targets)."""
        half = n // 2; k = [half] if len(s.stores) == 1 else [half - int(half * s.frac)] + [int(half * s.frac) // (len(s.stores) - 1)] * (len(s.stores) - 1); k[0] += half - sum(k); parts, where = [], []
        for st, tr, c in zip(s.stores, s.train, k):
            t = rng.choice(tr, c); parts.append((st, t)); where.append(t)
        first = [s.fetch(st, t, rng) for st, t in parts]; second = [s.fetch(st, np.minimum(t + H, st.m["ep_end"][t]), rng) for st, t in parts]
        return collate(first + second), [(st, t) for st, t in parts] + [(st, np.minimum(t + H, st.m["ep_end"][t])) for st, t in parts]


Pi1Unit_gamma = 0.995


def collate(bs):
    L = max(b["ids"].shape[1] for b in bs); out = {}
    for k in bs[0]:
        v = [b[k] for b in bs]
        if k in ("ids", "seg", "act_slot"): v = [torch.nn.functional.pad(x, (0, L - x.shape[1]), value=-1 if k == "seg" else 0) for x in v]
        out[k] = torch.cat(v)
    return out
