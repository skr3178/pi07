"""One check per π1 property. Run: python pi1_unit/tests.py"""
import sys, time
import numpy as np, torch
from data import *
from data import Data
import think
D = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0); data = Data(); model = Pi1Unit(data.stats).to(D).eval(); ok = True
def check(name, good, info=""):
    global ok; ok &= bool(good); print(("PASS " if good else "FAIL ") + name, info, flush=True)
raw, _ = data.batch(8, rng); b = {k: v.to(D) for k, v in raw.items()}; print("example text:\n" + TOK.decode([i for i in raw["ids"][0].tolist() if 0 < i < VOCAB]))
same = lambda p, q: float((p - q).abs().max())
with torch.no_grad():
    # give the zero-initialised time modulation some signal so conditioning paths are live
    x, seg = model.embed(model.images(b), b); _, kv = model.backbone(x); ta = torch.full((8,), .6, device=D); xa = torch.randn(8, H, ADIM, device=D); xv = torch.randn(8, 128, 128, device=D)
    a0, v0 = model.generate(kv, seg, xa, ta, xv, ta); a1, _ = model.generate(kv, seg, xa, ta, xv * -3 + 1, ta); a2, _ = model.generate(kv, seg, xa, ta); _, v1 = model.generate(kv, seg, xa + 1, ta, xv, ta)
    check("E4 actions ignore the video tokens", same(a0, a1) == 0, f"max diff {same(a0, a1):.1e}"); check("E4 dropping video at test time changes nothing", same(a0, a2) < 1e-4, f"{same(a0, a2):.1e}"); check("E4 video does see the actions", same(v0, v1) > 1e-3, f"{same(v0, v1):.1e}")
    c = dict(b); r = torch.randint(0, 128, b["ids"].shape, device=D) + VOCAB; c["ids"] = torch.where(b["seg"] == 5, r, b["ids"]); xx, sg = model.embed(model.images(c), c); _, k2 = model.backbone(xx)
    check("E3 action expert cannot read the discrete action tokens", same(a2, model.generate(k2, sg, xa, ta)[0]) < 1e-4)
    c["ids"] = torch.where((b["seg"] >= 2) & (b["seg"] <= 4), torch.randint(0, 40000, b["ids"].shape, device=D), b["ids"]); xx, sg = model.embed(model.images(c), c); _, k3 = model.backbone(xx); V, Q = model.values(kv, seg, b["action"]); V3, Q3 = model.values(k3, sg, b["action"]); V4, Q4 = model.values(kv, seg, b["action"] + 1)
    check("E6 value cannot read the advantage or reasoning text", max(same(V, V3), same(Q, Q3)) < 1e-3, f"{max(same(V, V3), same(Q, Q3)):.1e}"); check("E9/E10 action expert does read the reasoning text", same(a2, model.generate(k3, sg, xa, ta)[0]) > 1e-3)
    check("E6 V ignores the action, Q does not", same(V, V4) == 0 and same(Q, Q4) > 1e-3)
    p = torch.zeros(1, 51, device=D); p[0, 30] = 50; t = model.td_target(p, torch.zeros(1, device=D), torch.zeros(1, dtype=torch.bool, device=D), torch.full((1,), 16., device=D)); check("E6 value backup keeps the mean", abs(float((t * model.support).sum()) - .6 * .995 ** 16) < 1e-4)
    e = model.tokens_to_action(model.action_tokens(b["action"])) - b["action"]; check("E3 action tokens reproduce the chunk roughly", float(e[b["valid"]].pow(2).mean()) < .35, f"MSE {float(e[b['valid']].pow(2).mean()):.3f} (signal is 1)")
    f = {k: v[:1] for k, v in b.items()}; f["ids"], f["seg"], f["act_slot"] = (z.to(D) for z in data.rows(data.demo, np.array([1000]), None, act=False, plan=False, motion=False)); g = think.generate_text(model, f, 2, 12)
    full = torch.cat([f["ids"], g["ids"][:, f["ids"].shape[1]:]], 1); h = dict(f, ids=full, seg=torch.ones_like(full), act_slot=full * 0); y, _ = model.embed(model.images(h), h); lg = model.lm.lm_head(model.backbone(y)[0]); n = g["ids"].shape[1] - f["ids"].shape[1]; check("cached text generation equals a full pass", (lg[:, -n - 1:-1].argmax(-1) == full[:, -n:]).float().mean() >= .9, f"{n} tokens")
model.train(); L = model.losses(b); gen = L["act_flow"] + L["video"] + L["V"] + L["Q"]; gen.backward(); g = lambda m: sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None); check("E3 expert losses send no gradient to the language model or ViT", g(model.lm) + g(model.vit) == 0); check("E4/E6 experts do get gradients", g(model.gen) > 0 and g(model.val) > 0)
model.zero_grad(); L = model.losses(b); (L["act_tok"] + L["text"]).backward(); check("E1/E3 discrete action loss trains language model and ViT together", g(model.lm) > 0 and g(model.vit) > 0); model.zero_grad(); print({k: round(float(v), 3) for k, v in L.items() if k[0] != "_"})
if "--overfit" in sys.argv:
    opt = torch.optim.AdamW(model.parameters(), 2e-4, weight_decay=0); t0 = time.time()
    for i in range(400):
        with torch.autocast(D, torch.bfloat16): L = model.losses(b)
        sum(v for k, v in L.items() if k[0] != "_").backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); opt.zero_grad()
        if i % 100 == 99: print(i + 1, {k: round(float(v), 3) for k, v in L.items() if k[0] != "_"}, f"{time.time() - t0:.0f}s", flush=True)
    check("overfits one batch (text, tokens, flow)", L["text"] < .1 and L["act_tok"] < .2 and L["act_flow"] < .25)
print("ALL PASS" if ok else "SOMETHING FAILED")
