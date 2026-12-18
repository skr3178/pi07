"""Our modules against the public code they correspond to, on the same inputs. Run: python pi1_unit/parity.py

The reference code is executed, not copied: openpi's PI0Pytorch.forward and sample_actions drive our network, our expert runs
through pi-zero-pytorch's attention, and its BinnedValueLayer scores our value logits. Every comparison has a control that must fail.
Needs ../../pi_series (openpi, pi-zero-pytorch), DEPS (einx, beartype, torch_einops_utils, lark, frozendict) and DEPS/fast
(the physical-intelligence/fast tokenizer files).
"""
import ast, importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import ks_2samp

REF = Path(__file__).resolve().parents[2] / "pi_series"; DEPS = "/media/skr/storage/envs/pi1_parity_deps"; sys.path.append(DEPS)
import einx, einops
from data import Data
from model import ADIM, H, NBINS, NCOEF, VOCAB, Pi1Unit

D, ok = "cuda", True
def check(name, good, info=""):
    global ok; ok &= bool(good); print(("PASS " if good else "FAIL ") + name, info, flush=True)
rel = lambda a, b: float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def load_openpi():
    """The real file; only its imports of JAX Gemma and the patched transformers are stubbed, since our network takes their place."""
    for n in ("openpi", "openpi.models", "openpi.models.gemma", "openpi.models_pytorch", "openpi.models_pytorch.gemma_pytorch", "openpi.models_pytorch.preprocessing_pytorch"): sys.modules[n] = mock.MagicMock()
    return load("openpi_pi0_pytorch", REF / "openpi/src/openpi/models_pytorch/pi0_pytorch.py")


def load_value_layer():
    """BinnedValueLayer and its helpers, taken from the source file at run time (the full module needs about 20 packages)."""
    tree = ast.parse((REF / "pi-zero-pytorch/pi_zero_pytorch/pi_zero.py").read_text()); want = {"BinnedValueLayer", "straight_through", "exists", "default", "log", "identity"}
    tree.body = [n for n in tree.body if getattr(n, "name", "") in want]
    ns = dict(torch=torch, nn=nn, F=F, einx=einx, reduce=einops.reduce, Module=nn.Module, LinearNoBias=lambda a, b: nn.Linear(a, b, bias=False))
    exec(compile(tree, "pi_zero.py", "exec", flags=__import__("__future__").annotations.compiler_flag, dont_inherit=True), ns); return ns["BinnedValueLayer"]


torch.manual_seed(0); rng = np.random.default_rng(0); data = Data(); model = Pi1Unit(data.stats).to(D).eval()
nn.init.normal_(model.time[2].weight, std=.05)                        # zero at the start of training; time must matter for these checks
b = {k: v.to(D) for k, v in data.batch(8, rng)[0].items()}; n = 8; pi0 = load_openpi(); PI0 = pi0.PI0Pytorch

# --- 1. flow matching, openpi ---------------------------------------------------------------------------------------------------
seen, noises, gen, randn_like = {}, [], model.generate, torch.randn_like
def spy(kv, seg, xa, ta, xv=None, tv=None): seen.update(kv=kv, seg=seg, xa=xa, ta=ta); return gen(kv, seg, xa, ta, xv, tv)
def record(x, **k): noises.append(randn_like(x, **k)); return noises[-1]
with torch.no_grad(), mock.patch.object(model, "generate", spy), mock.patch("torch.randn_like", record): L = model.losses(b)
kv, seg, ta, ea = seen["kv"], seen["seg"], seen["ta"], noises[0]; ones = torch.ones(n, 1, dtype=torch.bool, device=D); rec = {}

def stub(**extra):
    lm = NS(layers=[NS(self_attn=NS(q_proj=NS(weight=torch.zeros(1))))], config=NS())
    return NS(_preprocess_observation=lambda o, train: (None, None, None, None, o.state), embed_prefix=lambda *a: (torch.zeros(n, 1, 1, device=D), ones, ~ones), _prepare_attention_masks_4d=lambda m: m,
              _apply_checkpoint=lambda f, *a: f(*a), config=NS(action_horizon=H, action_dim=ADIM), action_out_proj=lambda v: v, paligemma_with_expert=NS(paligemma=NS(language_model=lm), **extra))
def suffix(state, x_t, t): rec.update(x=x_t, t=t); return x_t, ones.expand(n, H), ~ones.expand(n, H), None
me = stub(forward=lambda **k: ((None, gen(kv, seg, rec["x"], rec["t"])[0]), None)); me.embed_suffix = suffix
valid = b["valid"][..., None].float(); mean = lambda e: float((e * valid).sum() / valid.sum() / ADIM)
with torch.no_grad():
    ref = mean(PI0.forward(me, NS(state=b["state"]), b["action"], noise=ea, time=ta)); same_x = rel(seen["xa"], rec["x"]); wrong = mean(PI0.forward(me, NS(state=b["state"]), b["action"], noise=ea, time=1 - ta))
ours = float(L["act_flow"]); check("flow: noisy actions equal openpi's", same_x < 1e-6, f"rel diff {same_x:.1e}"); check("flow: loss equals openpi's", abs(ours - ref) / ref < 1e-4, f"ours {ours:.5f}, openpi {ref:.5f}")
check("  control: reversed time gives another loss", abs(wrong - ref) / ref > 1e-2, f"{wrong:.5f}")

me = stub(forward=lambda **k: (None, kv)); me.denoise_step = lambda state, masks, cache, x_t, t: gen(cache, seg, x_t, t)[0]; z = torch.randn(n, H, ADIM, device=D)
with torch.no_grad(): s_ref = PI0.sample_actions(me, D, NS(state=b["state"]), noise=z, num_steps=10); s_our = model.sample_actions(kv, seg, z); s_bad = model.sample_actions(kv, seg, z, steps=5)
check("flow: 10-step sampling equals openpi's", rel(s_our, s_ref) < 1e-3, f"rel diff {rel(s_our, s_ref):.1e}"); check("  control: 5 steps gives other actions", rel(s_bad, s_ref) > 1e-2, f"{rel(s_bad, s_ref):.1e}")

N = 20000; fb = dict(state=torch.zeros(N, 8, device=D), ids=torch.tensor([[5, VOCAB]], device=D).expand(N, 2), seg=torch.tensor([[3, 5]], device=D).expand(N, 2), valid=torch.ones(N, H, device=D), action=torch.zeros(N, H, ADIM, device=D), latent=torch.zeros(N, 1, 128, device=D)); got = {}
def times(kv, seg, xa, ta, xv=None, tv=None): got.update(a=ta, v=tv); return torch.zeros_like(xa), torch.zeros_like(xv)
zero = torch.zeros(N, 1, 384, device=D); hid = torch.zeros(N, 3, 576, device=D)
with torch.no_grad(), mock.patch.multiple(model, images=lambda *a: (zero, zero, None), embed=lambda *a: (hid, fb["seg"]), backbone=lambda x: (hid, []), generate=times): model.losses(fb, use=("video",))
t_ref = PI0.sample_time(None, N, D); k1, k2 = ks_2samp(got["a"].cpu(), t_ref.cpu()), ks_2samp(got["v"].cpu(), t_ref.cpu())
check("flow: action noise levels follow openpi's distribution", k1.pvalue > .01, f"means {got['a'].mean():.3f} / {t_ref.mean():.3f}, KS p={k1.pvalue:.2f}"); check("  control: our video noise levels do not", k2.pvalue < 1e-6, f"mean {got['v'].mean():.3f}")

# --- 2. value as a distribution, pi-zero-pytorch; TD projection against a plain loop ---------------------------------------------
def loop_target(logits, r, done, steps, g):
    """C51's projection written out one atom at a time."""
    p, out, dz = logits.softmax(-1).double().cpu().numpy(), np.zeros((len(r), NBINS)), 1 / (NBINS - 1)
    for i in range(len(r)):
        for j in range(NBINS):
            x = min(max(float(r[i]) + (0. if done[i] else g ** float(steps[i])) * j * dz, 0.), 1.) / dz; l, u = int(np.floor(x)), int(np.ceil(x))
            if l == u: out[i, l] += p[i, j]
            else: out[i, l] += p[i, j] * (u - x); out[i, u] += p[i, j] * (x - l)
    return torch.tensor(out, dtype=torch.float32, device=D)
lv, lq = torch.randn(n, NBINS, device=D) * 2, torch.randn(n, NBINS, device=D) * 2; m = n // 2
b2 = dict(b, reward=torch.tensor([0., .9, 0., .3] * 2, device=D), done=torch.tensor([False, True, False, True] * 2, device=D), steps=torch.tensor([16., 5., 16., 2.] * 2, device=D))
layer = load_value_layer()(NBINS, min_value=0., max_value=1., num_bins=NBINS).to(D); layer.to_pred.weight.data = torch.eye(NBINS, device=D)
with torch.no_grad(), mock.patch.object(model, "values", lambda *a: (lv, lq)): L = model.losses(b2)
y = loop_target(lv[m:], b2["reward"][:m], b2["done"][:m], b2["steps"][:m], model.gamma)
with torch.no_grad():
    t = model.td_target(lv[m:], b2["reward"][:m], b2["done"][:m], b2["steps"][:m]); v_ref, q_ref, e_ref = layer.loss_fn(lv[:m], y, "mean"), layer.loss_fn(lq[:m], y, "mean"), layer(lv)
    check("value: expected value equals pi-zero-pytorch's", rel(L["_v"], e_ref) < 1e-5, f"rel diff {rel(L['_v'], e_ref):.1e}"); check("value: TD target equals the plain loop", float((t - y).abs().max()) < 1e-5, f"max diff {float((t - y).abs().max()):.1e}, sums to {float(t.sum(-1).min()):.4f}")
    check("value: V and Q losses equal pi-zero-pytorch's", max(rel(L["V"], v_ref), rel(L["Q"], q_ref)) < 1e-4, f"V {float(L['V']):.5f} / {float(v_ref):.5f}, Q {float(L['Q']):.5f} / {float(q_ref):.5f}")
    bad = loop_target(lv[m:], b2["reward"][:m], b2["done"][:m], b2["steps"][:m] * 0, model.gamma); check("  control: no discount gives another target", float((bad - t).abs().max()) > 1e-3, f"{float((bad - t).abs().max()):.1e}")
    i = torch.arange(NBINS, device=D); u = model.quantile(torch.zeros(NBINS, NBINS, device=D), F.one_hot(i, NBINS) * 60.); check("value: advantage quantile matches its definition on a flat distribution", float((u - (i + .5) / NBINS).abs().max()) < 2e-3, f"max diff {float((u - (i + .5) / NBINS).abs().max()):.1e}")

# --- 3. gradient blocking, pi-zero-pytorch ---------------------------------------------------------------------------------------
pz = load("pz_attend", REF / "pi-zero-pytorch/pi_zero_pytorch/attend.py"); xa, xv, tv = seen["xa"], torch.randn(n, 128, 128, device=D), torch.full((n,), .8, device=D)
def theirs(block):
    def att(q, k, v, attn_mask=None):
        Q, K = q.shape[2], k.shape[2]; g = pz.create_knowledge_insulation_grad_mask(K, 0, K - Q, q_offset=K - Q, device=q.device) if block else None
        return pz.attend(q, k, v, mask=attn_mask, grad_mask_k=g, grad_mask_v=g, use_triton=False if block else None)
    return att
def grads(attention, detach):
    model.zero_grad(); x, sg = model.embed(model.images(b), b); _, c = model.backbone(x); c = [(k.detach(), v.detach()) for k, v in c] if detach else c
    with mock.patch.object(F, "scaled_dot_product_attention", attention or F.scaled_dot_product_attention): a, v = model.generate(c, sg, xa, ta, xv, tv)
    (a.pow(2).mean() + v.pow(2).mean()).backward(); s = sum(float(p.grad.abs().sum()) for q in (model.lm, model.vit, model.proj) for p in q.parameters() if p.grad is not None)
    return a.detach(), v.detach(), s, torch.cat([p.grad.flatten() for p in model.gen.parameters()])
a0, v0, s0, g0 = grads(None, True); a1, v1, s1, g1 = grads(theirs(True), False); _, _, s2, _ = grads(theirs(False), False)
check("gradient blocking: same outputs as pi-zero-pytorch's attention", max(rel(a0, a1), rel(v0, v1)) < 1e-3, f"rel diff {max(rel(a0, a1), rel(v0, v1)):.1e}"); check("gradient blocking: same expert gradients", float((g0 - g1).norm() / g1.norm()) < 1e-3, f"rel diff {float((g0 - g1).norm() / g1.norm()):.1e}")
check("gradient blocking: backbone gets none in either", s0 == 0 and s1 == 0, f"{s0:.1e} / {s1:.1e}"); check("  control: without blocking it does", s2 > 0, f"{s2:.1e}"); model.zero_grad()

# --- 4. action tokens, FAST (a comparison, not a pass/fail check) ----------------------------------------------------------------
from transformers import AutoProcessor
fast = AutoProcessor.from_pretrained(DEPS + "/fast", trust_remote_code=True); M, A = data.demo.m, data.demo.m["action"]; am, sd = data.stats["act_mean"], data.stats["act_std"]
def chunks(t): t = t[M["ep_end"][t] - t >= H - 1]; return A[t[:, None] + np.arange(H)]
tr, va = chunks(data.train[0][::7]), chunks(data.val); lo, hi = np.quantile(A[data.train[0]], [.01, .99], axis=0); rows = []
def score(name, rec, tok, bits): e = (rec - va) / sd; rows.append(dict(name=name, tokens=float(tok), bits=float(bits), mse=float((e ** 2).mean()), arm_mse=float((e[..., :6] ** 2).mean()), gripper=float(((rec[..., 6] > 0) == (va[..., 6] > 0)).mean())))
x = torch.from_numpy((va - am) / sd).float().to(D); score(f"ours, {NCOEF} coefficients (in use)", model.tokens_to_action(model.action_tokens(x)).cpu().numpy() * sd + am, NCOEF * ADIM, NCOEF * ADIM * 7)
for K in (5, 6, 8, 16):
    B = np.stack([np.cos(np.pi / H * (np.arange(H) + .5) * i) * np.sqrt((1 if i == 0 else 2) / H) for i in range(K)]); c = np.einsum("kh,bhd->bkd", B, (tr - am) / sd); l, h = c.min(0), c.max(0); c = np.einsum("kh,bhd->bkd", B, (va - am) / sd)
    c = (np.clip(np.floor((c - l) / (h - l) * 128), 0, 127) + .5) / 128 * (h - l) + l; score(f"ours, {K} coefficients", np.einsum("kh,bkd->bhd", B, c) * sd + am, K * ADIM, K * ADIM * 7)
tok = fast((va - lo) / (hi - lo) * 2 - 1); score("FAST", (np.clip(fast.decode(tok, time_horizon=H, action_dim=ADIM), -1.5, 1.5) + 1) / 2 * (hi - lo) + lo, np.mean([len(t) for t in tok]), np.mean([len(t) for t in tok]) * 11)
print(f"\naction tokens on {len(va)} validation chunks (error in units of the action's standard deviation; FAST length {min(map(len, tok))}-{max(map(len, tok))})"); print(f"{'':34s}{'tokens':>8s}{'bits':>7s}{'MSE':>9s}{'arm MSE':>9s}{'gripper right':>15s}")
for r in rows: print(f"{r['name']:34s}{r['tokens']:8.1f}{r['bits']:7.0f}{r['mse']:9.4f}{r['arm_mse']:9.4f}{100 * r['gripper']:14.1f}%")
print("ALL PASS" if ok else "SOMETHING FAILED")
