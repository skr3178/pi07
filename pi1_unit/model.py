"""Unit-scale π1 (see ../pi1_lite_plan.md for the element numbers E1-E10).

images -> ViT from scratch -> SmolLM2-135M (text-only init) -> plan text, motion text, discrete action tokens
                                   | per-layer KV cache, gradient stopped (Knowledge Insulation)
                                   +-> generation expert: action chunk + future-video latents (video sees actions, not vice versa)
                                   +-> value expert: distributional V and Q

Token segments: 0 images+state | 1 task, finished list | 2 metadata, advantage | 3 plan | 4 motion | 5 discrete actions | -1 padding
The value expert sees segments <= 1 (never the advantage it produces); the generation expert sees <= 4.
"""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

LM = "/media/skr/storage/models/pi1_unit/SmolLM2-135M-Instruct"
VLM = "/media/skr/storage/models/pi1_unit/SmolVLM2-256M-Video-Instruct"   # base="vlm": π1's "pretrained VLM" ablation
H, ADIM, SDIM, NB, NCOEF, NBINS, VOCAB = 16, 7, 8, 128, 4, 51, 49152   # chunk, dims, action-token bins, DCT coefficients, value bins
NMEM, VID = 5, 128                                                     # past frames at 1 Hz; 2 cameras x 8x8 latent tokens


def shift(x, pad=4):
    n, c, h, w = x.shape; x = F.pad(x, (pad,) * 4, mode="replicate"); ar = torch.arange(h, device=x.device)
    iy, ix = torch.randint(0, 2 * pad + 1, (2, n), device=x.device)
    return x[torch.arange(n, device=x.device)[:, None, None], :, (iy[:, None] + ar)[:, :, None].expand(n, h, w), (ix[:, None] + ar)[:, None].expand(n, h, w)].permute(0, 3, 1, 2)


class ViT(nn.Module):
    """E2: from scratch, with action and depth heads used only in training."""
    def __init__(s, d=384, layers=8, heads=6):
        super().__init__(); s.heads = heads
        s.patch = nn.Conv2d(3, d, 16, 16); s.pos = nn.Parameter(torch.randn(1, 64, d) * .02)
        s.blocks = nn.ModuleList(nn.ModuleDict(dict(n1=nn.LayerNorm(d), qkv=nn.Linear(d, 3 * d), o=nn.Linear(d, d), n2=nn.LayerNorm(d),
                                                    m=nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d)))) for _ in range(layers))
        s.norm = nn.LayerNorm(d); s.depth = nn.Linear(d, 4); s.act = nn.Sequential(nn.Linear(2 * d + SDIM, 512), nn.GELU(), nn.Linear(512, H * ADIM))

    def forward(s, x):
        x = s.patch(x).flatten(2).transpose(1, 2) + s.pos; b, n, d = x.shape
        for k in s.blocks:
            q, kk, v = k["qkv"](k["n1"](x)).view(b, n, 3, s.heads, -1).permute(2, 0, 3, 1, 4)
            x = x + k["o"](F.scaled_dot_product_attention(q, kk, v).transpose(1, 2).reshape(b, n, d)); x = x + k["m"](k["n2"](x))
        return s.norm(x)


class VLMVision(nn.Module):
    """SmolVLM2's pretrained SigLIP encoder + connector. 128-px frames are upsampled to 512 px and come out as 64 tokens already in the language model's space."""
    def __init__(s, vlm, w):
        super().__init__(); s.enc, s.conn = vlm.model.vision_model, vlm.model.connector; s.enc.gradient_checkpointing_enable()   # 512-px frames: memory
        s.depth = nn.Linear(w, 4); s.act = nn.Sequential(nn.Linear(2 * w + SDIM, 512), nn.GELU(), nn.Linear(512, H * ADIM))

    def forward(s, x): return s.conn(s.enc(pixel_values=F.interpolate(x, 512, mode="bilinear")).last_hidden_state)


class Norm(nn.Module):
    """RMSNorm modulated by one shared time projection plus a zero-initialised per-layer offset (E4)."""
    def __init__(s, d): super().__init__(); s.off = nn.Parameter(torch.zeros(2, d))
    def forward(s, x, c=None):
        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).type_as(x)
        sc, sh = s.off if c is None else (c[0] + s.off[0], c[1] + s.off[1])
        return x * (1 + sc) + sh


class Expert(nn.Module):
    """Mixture-of-transformers expert: its queries attend to the backbone's cached keys/values and to its own."""
    def __init__(s, d, layers, heads=9, kv=3, hd=64):
        super().__init__(); s.h, s.kv, s.hd = heads, kv, hd
        s.L = nn.ModuleList(nn.ModuleDict(dict(n1=Norm(d), q=nn.Linear(d, heads * hd, False), k=nn.Linear(d, kv * hd, False), v=nn.Linear(d, kv * hd, False), o=nn.Linear(heads * hd, d, False),
                                               n2=Norm(d), up=nn.Linear(d, 6 * d, False), down=nn.Linear(3 * d, d, False))) for _ in range(layers))
        s.out = Norm(d)

    def forward(s, x, cache, mask, rope, c=None):
        b, n, _ = x.shape
        for l, (pk, pv) in zip(s.L, cache):
            y = l["n1"](x, c); sp = lambda t, h: t.view(b, n, h, s.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(sp(l["q"](y), s.h), sp(l["k"](y), s.kv), *rope); v = sp(l["v"](y), s.kv)
            k, v = torch.cat([pk.type_as(k), k], 2), torch.cat([pv.type_as(v), v], 2)
            x = x + l["o"](F.scaled_dot_product_attention(q, repeat_kv(k, s.h // s.kv), repeat_kv(v, s.h // s.kv), attn_mask=mask).transpose(1, 2).reshape(b, n, -1))
            u, g = l["up"](l["n2"](x, c)).chunk(2, -1); x = x + l["down"](u * F.silu(g))
        return s.out(x, c)


def temb(t, d=128):
    f = torch.exp(-math.log(1000) * torch.arange(d // 2, device=t.device) / (d // 2)); a = 1000 * t[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)


class Pi1Unit(nn.Module):
    def __init__(s, stats, dg=256, dv=128, video_skew=4.0, gamma=0.995, vision=None, base="text"):
        super().__init__(); s.video_skew, s.gamma, s.base = video_skew, gamma, base
        if base == "vlm":
            from transformers import AutoModelForImageTextToText
            vlm = AutoModelForImageTextToText.from_pretrained(VLM, dtype=torch.float32); cfg = vlm.config.text_config; cfg._attn_implementation = "sdpa"
            s.lm = LlamaForCausalLM(cfg); s.lm.model, s.lm.lm_head = vlm.model.text_model, vlm.lm_head; w = cfg.hidden_size; nl = cfg.num_hidden_layers
            s.vit = VLMVision(vlm, w); s.proj = nn.Identity(); del vlm
        else:
            s.lm = LlamaForCausalLM.from_pretrained(LM, dtype=torch.float32, attn_implementation="sdpa"); w = s.lm.config.hidden_size; nl = s.lm.config.num_hidden_layers
            s.vit = ViT() if vision is None else vision; dv_in = 384; s.proj = nn.Sequential(nn.Linear(dv_in, w), nn.GELU(), nn.Linear(w, w))
        s.view = nn.Parameter(torch.zeros(2 + NMEM, 1, w)); s.state_in = nn.Linear(SDIM, w)
        s.act_emb = nn.Embedding(NB, w); s.act_pos = nn.Parameter(torch.zeros(NCOEF * ADIM, w)); s.act_head = nn.Linear(w, NB); nn.init.normal_(s.act_emb.weight, std=.1)
        s.gen = Expert(dg, nl); s.a_in, s.a_out = nn.Linear(ADIM, dg), nn.Linear(dg, ADIM); s.v_in, s.v_out = nn.Linear(128, dg), nn.Linear(dg, 128)
        s.a_pos, s.v_pos = nn.Parameter(torch.randn(H, dg) * .02), nn.Parameter(torch.randn(VID, dg) * .02)
        s.time = nn.Sequential(nn.Linear(128, dg), nn.SiLU(), nn.Linear(dg, 2 * dg)); nn.init.zeros_(s.time[2].weight); nn.init.zeros_(s.time[2].bias)
        s.val = Expert(dv, nl); s.val_tok = nn.Parameter(torch.randn(2, dv) * .02); s.val_a = nn.Linear(ADIM, dv); s.val_pos = nn.Parameter(torch.randn(H, dv) * .02); s.val_out = nn.ModuleList([nn.Linear(dv, NBINS) for _ in range(2)])
        for k, v in stats.items(): s.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        s.register_buffer("support", torch.linspace(0, 1, NBINS)); k = torch.arange(H)
        s.register_buffer("dct", torch.stack([torch.cos(math.pi / H * (k + .5) * i) * math.sqrt((1 if i == 0 else 2) / H) for i in range(NCOEF)]))

    # --- discrete action tokens (low-frequency DCT + uniform bins: FAST without the byte-pair step)
    def action_tokens(s, a):
        c = torch.einsum("kh,bhd->bkd", s.dct, a.float()); return ((c - s.dct_lo) / (s.dct_hi - s.dct_lo) * NB).floor().clamp(0, NB - 1).long().flatten(1)

    def tokens_to_action(s, t):
        c = (t.view(-1, NCOEF, ADIM) + .5) / NB * (s.dct_hi - s.dct_lo) + s.dct_lo; return torch.einsum("kh,bkd->bhd", s.dct, c)

    # --- backbone
    def images(s, b, train=False):
        n = len(b["main"]); x = torch.cat([b["main"], b["wrist"], b["mem"].flatten(0, 1)]).float()
        f = s.vit((shift(x) if train else x) / 127.5 - 1); return f[:n], f[n:2 * n], f[2 * n:].view(n, NMEM, 64, -1)

    def embed(s, feats, b):
        main, wrist, mem = feats; n = len(main); m = F.avg_pool2d(mem.flatten(0, 1).transpose(1, 2).reshape(n * NMEM, -1, 8, 8), 4).flatten(2).transpose(1, 2)
        m = (s.proj(m).view(n, NMEM, 4, -1) + s.view[2:][None]).flatten(1, 2)
        ids = b["ids"]; text = s.lm.model.embed_tokens(ids.clamp(0, VOCAB - 1)); is_act = ids >= VOCAB
        act = s.act_emb((ids - VOCAB).clamp(0, NB - 1)) + s.act_pos[b["act_slot"]] if "act_slot" in b else s.act_emb((ids - VOCAB).clamp(0, NB - 1))
        text = torch.where(is_act[..., None], act.type_as(text), text)
        x = torch.cat([m, s.proj(main) + s.view[0], s.proj(wrist) + s.view[1], s.state_in(b["state"])[:, None], text], 1)
        pre = x.shape[1] - ids.shape[1]; return x, torch.cat([torch.zeros(n, pre, dtype=torch.long, device=x.device), b["seg"]], 1)

    def backbone(s, x):
        o = s.lm.model(inputs_embeds=x, use_cache=True); pk = o.past_key_values
        return o.last_hidden_state, [(l.keys, l.values) for l in pk.layers]

    def _rope(s, x, seg, thr, n, offs):
        base = ((seg >= 0) & (seg <= thr)).sum(1, keepdim=True); c, sn = s.lm.model.rotary_emb(x, base + offs[None]); return c, sn

    # --- generation expert (E4, E5)
    def generate(s, cache, seg, xa, ta, xv=None, tv=None):
        n, nv = len(xa), 0 if xv is None else VID; dev = xa.device
        x = s.a_in(xa) + s.a_pos; t = ta[:, None].expand(n, H)
        if nv: x = torch.cat([x, s.v_in(xv) + s.v_pos], 1); t = torch.cat([t, tv[:, None].expand(n, VID)], 1)
        vis = ((seg >= 0) & (seg <= 4))[:, None, None].expand(n, 1, H + nv, -1); own = torch.ones(H + nv, H + nv, dtype=torch.bool, device=dev); own[:H, H:] = False  # actions never see video
        offs = torch.cat([torch.arange(H, device=dev), torch.zeros(nv, dtype=torch.long, device=dev)])
        c = s.time(temb(t)).chunk(2, -1); x = s.gen(x, cache, torch.cat([vis, own[None, None].expand(n, 1, -1, -1)], -1), s._rope(x, seg, 4, n, offs), c)
        return s.a_out(x[:, :H]).float(), s.v_out(x[:, H:]).float() if nv else None

    # --- value expert (E6)
    def values(s, cache, seg, a):
        n = len(a); dev = a.device; x = torch.cat([s.val_tok[None].expand(n, -1, -1).type_as(a), s.val_a(a) + s.val_pos], 1); m = H + 2
        own = torch.ones(m, m, dtype=torch.bool, device=dev); own[0, 1:] = False; own[1:, 0] = False                     # V never sees the action
        vis = ((seg >= 0) & (seg <= 1))[:, None, None].expand(n, 1, m, -1); offs = torch.cat([torch.zeros(2, dtype=torch.long, device=dev), torch.arange(H, device=dev)])
        x = s.val(x, cache, torch.cat([vis, own[None, None].expand(n, 1, -1, -1)], -1), s._rope(x, seg, 1, n, offs)); return s.val_out[0](x[:, 0]).float(), s.val_out[1](x[:, 1]).float()

    def td_target(s, logits_next, reward, done, steps):
        """Categorical projection of r + gamma^steps * Z_next onto the support."""
        z = (reward[:, None] + (~done)[:, None] * s.gamma ** steps[:, None] * s.support[None]).clamp(0, 1) * (NBINS - 1); p = logits_next.softmax(-1); lo = z.floor().long().clamp(max=NBINS - 2); w = z - lo
        return torch.zeros_like(p).scatter_add_(1, lo, p * (1 - w)).scatter_add_(1, lo + 1, p * w)

    def quantile(s, v_logits, q_logits):
        """Where E[Q(s,a)] falls in the predicted return distribution of the state (our reading of the paper's quantile)."""
        q = (q_logits.softmax(-1) * s.support).sum(-1, keepdim=True); p = v_logits.softmax(-1); cdf = p.cumsum(-1) - p / 2
        i = (q * (NBINS - 1)).clamp(0, NBINS - 1 - 1e-4); lo = i.floor().long(); return (cdf.gather(1, lo) * (1 - i + lo) + cdf.gather(1, lo + 1) * (i - lo))[:, 0]

    # --- training
    def losses(s, b, use=("video", "value", "depth")):
        dev = b["state"].device; n = len(b["state"]); feats = s.images(b, True); x, seg = s.embed(feats, b); h, cache = s.backbone(x); out = {}
        ids, pre = b["ids"], x.shape[1] - b["ids"].shape[1]; hp, tgt, sg = h[:, pre - 1:-1], ids, b["seg"]
        tm = (sg == 3) | (sg == 4); am = sg == 5
        out["text"] = F.cross_entropy(s.lm.lm_head(hp[tm]).float(), tgt[tm]) if tm.any() else h.sum() * 0
        out["act_tok"] = F.cross_entropy(s.act_head(hp[am]).float(), tgt[am] - VOCAB)
        valid = b["valid"][..., None].float()
        pa = s.vit.act(torch.cat([feats[0].mean(1), feats[1].mean(1), b["state"]], -1)).view(n, H, ADIM).float(); out["vit_act"] = ((pa - b["action"]).abs() * valid).sum() / valid.sum() / ADIM
        if "depth" in use:
            d = lambda f, y: F.smooth_l1_loss(s.vit.depth(f).float(), y.view(n, 8, 2, 8, 2).permute(0, 1, 3, 2, 4).reshape(n, 64, 4).float()); out["depth"] = (d(feats[0], b["main_depth"]) + d(feats[1], b["wrist_depth"])) / 2
        kv = [(k.detach(), v.detach()) for k, v in cache]                                                         # E3: expert losses stop here
        ta = torch.rand(n, device=dev) ** (1 / 1.5) * .999 + .001; ea = torch.randn_like(b["action"]); xa = ta[:, None, None] * ea + (1 - ta[:, None, None]) * b["action"]; xv = tv = None
        if "video" in use:
            z = (b["latent"].float() - s.lat_mean) / s.lat_std; tv = torch.rand(n, device=dev) ** (1 / s.video_skew); ev = torch.randn_like(z); xv = tv[:, None, None] * ev + (1 - tv[:, None, None]) * z
        va, vv = s.generate(kv, seg, xa, ta, xv, tv); out["act_flow"] = ((va - (ea - b["action"])) ** 2 * valid).sum() / valid.sum() / ADIM
        if vv is not None: out["video"] = F.mse_loss(vv, ev - z)
        if "value" in use:                                                                                        # second half of the batch = states one chunk later
            m = n // 2; lv, lq = s.values(kv, seg, b["action"]); nxt = lv[m:].detach(); y = s.td_target(nxt, b["reward"][:m], b["done"][:m], b["steps"][:m]); ce = lambda l: -(y * l[:m].log_softmax(-1)).sum(-1).mean()
            out["V"], out["Q"] = ce(lv), ce(lq); out["_u"] = s.quantile(lv, lq).detach(); out["_v"] = (lv.softmax(-1) * s.support).sum(-1).detach()
        return out

    @torch.no_grad()
    def sample_actions(s, cache, seg, noise, steps=10):
        x = noise
        for i in range(steps): x = x - s.generate(cache, seg, x, torch.full((len(x),), 1 - i / steps, device=x.device))[0] / steps
        return x
