"""Subunit gates for the unit π1. Pass marks are fixed in GATES.md before anything runs.

  python pi1_unit/gates.py G1                       action tokens (no training)
  python pi1_unit/gates.py G2 [--steps 3000]        vision encoder alone, against a blind baseline and frozen DINOv2
  python pi1_unit/gates.py R  --run r1 [--ref r1]   G3-G6, G8 from a training run's checkpoint (r1: --off video,value; r2: --off value)
  python pi1_unit/gates.py G7 --run r3 --rollouts valuecheck   value expert on held-out recorded episodes
Results: artifacts/pi1_unit/gates/<name>.json
"""
import argparse, json, re, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from data import ROLL, Data, Store, enc, meta_text, motion_text, pixel, plan_text, prompt_text
from model import ADIM, H, NCOEF, NMEM, SDIM, VOCAB, Pi1Unit, ViT, shift
NT = NCOEF * ADIM   # action tokens per chunk
import think

D = "cuda"; OUT = Path(__file__).resolve().parent.parent / "artifacts/pi1_unit/gates"; CKPT = Path("/media/skr/storage/checkpoints/pi1_unit")
DINO = sorted(Path.home().glob(".cache/huggingface/hub/models--facebook--dinov2-small/snapshots/*"))[-1]
results = {}


def gate(name, value, mark, passed, blocking=True):
    results[name] = dict(value=value, mark=mark, passed=bool(passed), blocking=blocking)
    print(f"{'PASS' if passed else 'FAIL'}{'' if blocking else ' (informative)'} {name}: {value} (mark: {mark})", flush=True)


def save(name):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.json").write_text(json.dumps(results, indent=1))
    blocking = [k for k, v in results.items() if not k.startswith("_") and v["blocking"]]; print(f"{name}: {sum(results[k]['passed'] for k in blocking)}/{len(blocking)} blocking gates pass")


def chunk(data, t):
    """Normalised action chunks and validity, as the model's training uses them."""
    m, end = data.demo.m, data.demo.m["ep_end"][t]; ix = t[:, None] + np.arange(H)
    a = (m["action"][np.minimum(ix, end[:, None])] - data.stats["act_mean"]) / data.stats["act_std"]
    return torch.from_numpy(a).float().to(D), torch.from_numpy(ix <= end[:, None]).to(D)


def mse8(pred, a, valid):
    """Per-frame error over the first 8 steps, in action standard deviations (train.py's metric)."""
    v = valid[:, :8, None].float(); return (((pred - a)[:, :8] ** 2 * v).sum((1, 2)) / v.sum((1, 2)) / ADIM)


# --- G1 ------------------------------------------------------------------------------------------------------------------------
def g1(data):
    t = data.val[data.demo.m["ep_end"][data.val] - data.val >= H - 1]; a, _ = chunk(data, t); s = {k: torch.as_tensor(v, device=D).float() for k, v in data.stats.items()}
    k = torch.arange(H, device=D); dct = torch.stack([torch.cos(np.pi / H * (k + .5) * i) * np.sqrt((1 if i == 0 else 2) / H) for i in range(NCOEF)]).float().float()
    c = torch.einsum("kh,bhd->bkd", dct, a); q = ((c - s["dct_lo"]) / (s["dct_hi"] - s["dct_lo"]) * 128).floor().clamp(0, 127); r = torch.einsum("kh,bkd->bhd", dct, (q + .5) / 128 * (s["dct_hi"] - s["dct_lo"]) + s["dct_lo"])
    raw = lambda x: x * s["act_std"] + s["act_mean"]; e = float(((r - a) ** 2).mean()); g = float(((raw(r)[..., 6] > 0) == (raw(a)[..., 6] > 0)).float().mean())
    gate("G1 reconstruction error", round(e, 4), "<= 0.01", e <= .01); gate("G1 gripper direction kept", round(g, 4), ">= 0.99", g >= .99); save("G1")


# --- G2 ------------------------------------------------------------------------------------------------------------------------
def g2(data, steps, bs=128):
    torch.manual_seed(0); rng = np.random.default_rng(0); st, tr = data.demo, data.train[0]; ntask = int(st.m["task"].max()) + 1; S = lambda t: torch.from_numpy((st.m["state"][t] - data.stats["state_mean"]) / data.stats["state_std"]).float().to(D)
    img = lambda c, t: torch.from_numpy(st.img[c][np.sort(t)][np.argsort(np.argsort(t))]).to(D).float()
    head = lambda d: nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, H * ADIM)).to(D)
    from transformers import AutoModel
    dino = AutoModel.from_pretrained(DINO).to(D).eval().half(); mu, sd = (torch.tensor(v, device=D).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
    @torch.no_grad()
    def dfeat(x): return dino(pixel_values=((F.interpolate(x, 224, mode="bilinear") / 255 - mu) / sd).half()).last_hidden_state[:, 1:].float().mean(1)
    vit = ViT().to(D); blind, probe = head(SDIM + ntask), head(2 * 384 + SDIM)
    opts = [torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4) for m in (vit, blind, probe)]; t0 = time.time()
    dep = lambda f, y: F.smooth_l1_loss(vit.depth(f).float(), y.view(len(y), 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(len(y), 64, 4).float(), reduction="none").mean((1, 2))
    for i in range(steps):
        t = rng.choice(tr, bs); a, valid = chunk(data, t); v = valid[..., None].float(); l1 = lambda p: ((p.view(-1, H, ADIM) - a).abs() * v).sum() / v.sum() / ADIM
        mi, wi, s = img("main", t), img("wrist", t), S(t); oh = F.one_hot(torch.from_numpy(st.m["task"][t]).to(D), ntask).float()
        with torch.autocast(D, torch.bfloat16):
            f = vit(shift(torch.cat([mi, wi])) / 127.5 - 1); fm, fw = f.chunk(2)
            yd = [torch.from_numpy(st.dep[c][t].astype(np.float32)).to(D) for c in ("main", "wrist")]
            loss = .5 * l1(vit.act(torch.cat([fm.mean(1), fw.mean(1), s], -1)).float()) + .3 * (dep(fm, yd[0]) + dep(fw, yd[1])).mean() / 2
            lb = l1(blind(torch.cat([s, oh], -1)).float()); lp = l1(probe(torch.cat([dfeat(mi), dfeat(wi), s], -1)).float())
        for o, l in zip(opts, (loss, lb, lp)): l.backward(); o.step(); o.zero_grad()
        if (i + 1) % 500 == 0: print(f"{i + 1} vit {float(loss):.3f} blind {float(lb):.3f} dino {float(lp):.3f} {time.time() - t0:.0f}s", flush=True)
    vit.eval(); E = {k: [] for k in ("vit", "blind", "dino", "depth", "depth0")}
    with torch.no_grad():
        for j in range(0, len(data.val), 256):
            t = data.val[j:j + 256]; a, valid = chunk(data, t); mi, wi, s = img("main", t), img("wrist", t), S(t); oh = F.one_hot(torch.from_numpy(st.m["task"][t]).to(D), ntask).float()
            f = vit(torch.cat([mi, wi]) / 127.5 - 1); fm, fw = f.chunk(2); yd = torch.from_numpy(st.dep["main"][t].astype(np.float32)).to(D)
            E["vit"].append(mse8(vit.act(torch.cat([fm.mean(1), fw.mean(1), s], -1)).view(-1, H, ADIM), a, valid)); E["blind"].append(mse8(blind(torch.cat([s, oh], -1)).view(-1, H, ADIM), a, valid))
            E["dino"].append(mse8(probe(torch.cat([dfeat(mi), dfeat(wi), s], -1)).view(-1, H, ADIM), a, valid)); E["depth"].append(dep(fm, yd)); E["depth0"].append(F.smooth_l1_loss(torch.zeros_like(yd), yd, reduction="none").mean((1, 2)))
    e = {k: float(torch.cat(v).mean()) for k, v in E.items()}; print({k: round(v, 4) for k, v in e.items()})
    gate("G2a depth from our encoder", round(e["depth"], 4), f"<= 0.5 x predicting zero ({e['depth0']:.4f})", e["depth"] <= .5 * e["depth0"])
    gate("G2b actions from our encoder", round(e["vit"], 4), f"< blind baseline, state + task id ({e['blind']:.4f})", e["vit"] < e["blind"])
    gate("G2c actions vs frozen DINOv2-small", round(e["vit"], 4), f"<= 1.1 x DINOv2 probe ({e['dino']:.4f})", e["vit"] <= 1.1 * e["dino"], blocking=False)
    results["_baselines"] = e; save("G2"); torch.save(vit.state_dict(), CKPT / "gate_G2_vit.pt")


# --- G3-G6, G8: one training run's checkpoint ----------------------------------------------------------------------------------
def load_model(run):
    ck = torch.load(CKPT / run / "model.pt", map_location="cpu", weights_only=False); m = Pi1Unit(ck["stats"], base=ck["args"].get("base", "text")); m.load_state_dict(ck["model"]); return m.float().to(D).eval(), ck


def plan_baseline(data):
    """Most common next subtask given task and the (stale) finished list, from training frames only."""
    st = data.demo; c = {}
    for i in data.train[0][::5]: c.setdefault((int(st.m["task"][i]), st.before[i]), Counter())[st.plan[i][1]] += 1
    return {k: v.most_common(1)[0][0] for k, v in c.items()}


GRIP = re.compile(r"(close gripper|open gripper|keep gripper closed|keep gripper open)"); PIX = re.compile(r"to \((\d+), (\d+)\)")


@torch.no_grad()
def run_gates(data, run, ref, qm=None, speed=None, tag=""):
    """q and speed: prompt metadata. Default none (as for r1/r2). --q 90 --speed fast is the deployment prompt; results go to R_<run><tag>."""
    model, ck = load_model(run); st, use = data.demo, set(("video", "value", "depth")) - set(filter(None, ck["args"]["off"].split(","))); base = plan_baseline(data); g = torch.Generator(D).manual_seed(0)
    R = {k: [] for k in ("tf", "tok_free", "flow", "flow0", "plan", "plan_nomem", "plan_base", "grip", "pix", "pix_base", "vid", "vid_copy")}; m = st.m
    for j in range(0, len(data.val), 64):
        t = data.val[j:j + 64]; a, valid = chunk(data, t); n = len(t)
        # G3: discrete action tokens, teacher-forced after the true plan and motion text
        b = {k: v.to(D) for k, v in data.fetch(st, t, None, plan=True, motion=True, q=qm, speed=speed).items()}
        with torch.autocast(D, torch.bfloat16): x, seg = model.embed(model.images(b), b); h, _ = model.backbone(x)
        pre = x.shape[1] - b["ids"].shape[1]; am = b["seg"] == 5; tok = model.act_head(h[:, pre - 1:-1][am].float()).argmax(-1).view(n, -1)
        R["tf"].append(mse8(model.tokens_to_action(tok), a, valid))
        # G4, G5, G6: generated text, then actions (and video) from noise, as at deployment
        b = {k: v.to(D) for k, v in data.fetch(st, t, None, act=False, plan=False, motion=False, q=qm, speed=speed).items()}
        with torch.autocast(D, torch.bfloat16): r = think.generate_text(model, b, 2)
        cache, fs = r["cache"], r["full_seg"]; xa = torch.randn(n, H, ADIM, device=D, generator=g); xv = torch.randn(n, 128, 128, device=D, generator=g) if "video" in use else None
        with torch.autocast(D, torch.bfloat16):
            for i in range(10):
                tt = torch.full((n,), 1 - i / 10, device=D); va, vv = model.generate(cache, fs, xa, tt, xv, tt if xv is not None else None); xa = xa - va / 10
                if xv is not None: xv = xv - vv / 10
        R["flow"].append(mse8(xa.float(), a, valid))
        if xv is not None:
            z = (b["latent"].float() - model.lat_mean) / model.lat_std; cur = torch.cat([torch.from_numpy(st.lat[c][t].astype(np.float32)).flatten(2).transpose(1, 2) for c in ("main", "wrist")], 1).to(D)
            R["vid"].append(((xv.float() - z) ** 2).mean((1, 2))); R["vid_copy"].append((((cur - model.lat_mean) / model.lat_std - z) ** 2).mean((1, 2)))
        # G5 (revised 2026-12-17): like with like. Flow started from zero noise vs tokens decoded from their own earlier tokens, both after generated text
        with torch.autocast(D, torch.bfloat16): R["flow0"].append(mse8(model.sample_actions(cache, fs, torch.zeros(n, H, ADIM, device=D)).float(), a, valid))
        rows = []
        for q, i in enumerate(t):
            A = enc(prompt_text(data.task(int(m["task"][i])), st.before[i])); B = enc(meta_text(speed, qm)) if speed or qm is not None else []; P, M = (r["ids"][q][r["seg"][q] == s_].tolist() for s_ in (3, 4)); k = len(A) + len(B) + len(P) + len(M)
            rows.append((A + B + P + M + [VOCAB] * NT, [1] * len(A) + [2] * len(B) + [3] * len(P) + [4] * len(M) + [5] * NT, [0] * k + list(range(NT))))
        L = max(len(x[0]) for x in rows); pad = lambda c, v: torch.tensor([x[c] + [v] * (L - len(x[c])) for x in rows], device=D)
        bt = dict(b, ids=pad(0, 0), seg=pad(1, -1), act_slot=pad(2, 0)); am = bt["seg"] == 5; slots = am.nonzero()[:, 1].view(n, -1)
        for k in range(NT):
            with torch.autocast(D, torch.bfloat16): x, _ = model.embed(model.images(bt), bt); h, _ = model.backbone(x)
            pre = x.shape[1] - L; bt["ids"][torch.arange(n), slots[:, k]] = model.act_head(h[:, pre - 1:-1][torch.arange(n), slots[:, k]].float()).argmax(-1) + VOCAB
        R["tok_free"].append(mse8(model.tokens_to_action(bt["ids"][am].view(n, -1) - VOCAB), a, valid))
        bm = dict(b, mem=b["main"][:, None].expand_as(b["mem"]).contiguous())
        with torch.autocast(D, torch.bfloat16): r0 = think.generate_text(model, bm, 1)
        for q, i in enumerate(t):
            task = data.task(int(m["task"][i])); dec = lambda rr, s_: model_tok.decode(rr["ids"][q][rr["seg"][q] == s_]).strip(); true = plan_text(*st.plan[i]).strip()
            R["plan"].append(dec(r, 3) == true); R["plan_nomem"].append(dec(r0, 3) == true); R["plan_base"].append(plan_text(st.before[i], base.get((int(m["task"][i]), st.before[i]), "")).strip() == true)
            e = min(i + H, m["ep_end"][i]); gg = m["action"][:, 6]; tm = motion_text(task, m["state"][i], m["state"][e], gg[max(i - 1, m["ep_start"][i])], gg[e]); mo = dec(r, 4)
            G, P, TP = GRIP.search(mo), PIX.search(mo), [int(v) for v in PIX.search(tm).groups()]
            R["grip"].append(bool(G) and G.group(1) == GRIP.search(tm).group(1)); R["pix"].append(np.hypot(*(np.array([int(v) for v in P.groups()]) - TP)) if P else 128.); R["pix_base"].append(np.hypot(*(np.array(pixel(task, m["state"][i][:3])) - TP)))
    f = lambda k: float(torch.cat(R[k]).mean()) if torch.is_tensor(R[k][0]) else float(np.mean(R[k])); blind = json.loads((OUT / "G2.json").read_text())["_baselines"]["blind"] if (OUT / "G2.json").exists() else float("nan")
    gate("G3 backbone action tokens (teacher-forced)", round(f("tf"), 4), f"< blind baseline ({blind:.4f})", f("tf") < blind)
    gate("G4 plan exact match (generated)", round(f("plan"), 3), f">= 0.8 and > stale-list baseline ({f('plan_base'):.3f})", f("plan") >= .8 and f("plan") > f("plan_base"))
    gate("G4 motion: gripper command right", round(f("grip"), 3), ">= 0.9", f("grip") >= .9)
    gate("G4 motion: target pixel error", round(f("pix"), 2), f"< 'gripper stays put' baseline ({f('pix_base'):.2f} px)", f("pix") < f("pix_base"))
    gate("G5 flow actions, zero noise, generated text", round(f("flow0"), 4), f"< tokens decoded from own tokens, generated text ({f('tok_free'):.4f}) and < blind ({blind:.4f})", f("flow0") < f("tok_free") and f("flow0") < blind)
    gate("G5 original: one random flow sample", round(f("flow"), 4), f"< G3 teacher-forced tokens ({f('tf'):.4f}); replaced 2026-12-17, see GATES.md", f("flow") < f("tf"), blocking=False)
    if R["vid"]: gate("G6 future latents from the video branch", round(f("vid"), 4), f"< copying the current frame ({f('vid_copy'):.4f})", f("vid") < f("vid_copy"))
    if ref:
        e0 = json.loads((OUT / f"R_{ref}.json").read_text())["G5 flow actions, zero noise, generated text"]["value"]; gate(f"G6 video does not hurt actions (vs {ref})", round(f("flow0"), 4), f"<= {ref} + 0.01 ({e0:.4f})", f("flow0") <= e0 + .01)
    gate("G8 memory frames are used", round(f("plan") - f("plan_nomem"), 3), "plan accuracy drops when past frames are blanked", f("plan") > f("plan_nomem"), blocking=False)
    save(f"R_{run}{tag}")


# --- G7 ------------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def g7(data, run, rollouts):
    model, ck = load_model(run); st = Store(ROLL / rollouts, data.names); m = st.m; t = np.arange(0, st.n, 4); V = []
    for j in range(0, len(t), 128):
        tt = t[j:j + 128]; b = {k: v.to(D) for k, v in data.fetch(st, tt, None, act=False, plan=False, motion=False, q=None, speed=None).items()}
        with torch.autocast(D, torch.bfloat16): x, seg = model.embed(model.images(b), b); _, kv = model.backbone(x); lv, _ = model.values(kv, seg, b["action"])
        V.append((lv.float().softmax(-1) * model.support).sum(-1).cpu())
    v, y = torch.cat(V).numpy(), m["success"][t]; r = np.argsort(np.argsort(v)) + 1; auc = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()) if y.any() and (~y).any() else float("nan")   # undefined without both outcomes
    late = (t - m["ep_start"][t]) / (m["ep_end"][t] - m["ep_start"][t] + 1); rise = float(v[y & (late > .8)].mean() - v[y & (late < .2)].mean()) if y.any() else float("nan")
    print(f"{int(y.sum())} success frames, {int((~y).sum())} failure frames, {len(np.unique(m['episode']))} episodes")
    gate("G7 V separates successful from failed episodes (AUC)", round(float(auc), 3), ">= 0.75", auc >= .75); gate("G7 V rises along successful episodes", round(rise, 3), "> 0", rise > 0); save(f"G7_{run}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("which", choices=["G1", "G2", "R", "G7"]); p.add_argument("--steps", type=int, default=3000); p.add_argument("--run"); p.add_argument("--ref"); p.add_argument("--rollouts"); p.add_argument("--q", type=int); p.add_argument("--speed"); p.add_argument("--tag", default=""); a = p.parse_args()
    from data import TOK as model_tok
    data = Data(); {"G1": lambda: g1(data), "G2": lambda: g2(data, a.steps), "R": lambda: run_gates(data, a.run, a.ref, a.q, a.speed, a.tag), "G7": lambda: g7(data, a.run, a.rollouts)}[a.which]()
