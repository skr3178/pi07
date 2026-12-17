"""Greedy generation of the plan and motion lines (E9, E10), batched, with the KV cache reused by the action expert."""
import torch
from data import NL


@torch.no_grad()
def generate_text(model, b, lines, max_new=80, first_seg=3):
    """Appends `lines` newline-terminated lines to b['ids']; returns ids, seg, cache and the full segment map the experts need."""
    x, seg = model.embed(model.images(b), b); n = len(x); pre = x.shape[1] - b["ids"].shape[1]; real = seg >= 0; length = real.sum(1)
    o = model.lm.model(inputs_embeds=x, attention_mask=real.long(), position_ids=torch.arange(x.shape[1], device=x.device)[None].expand(n, -1), use_cache=True); pk = o.past_key_values
    last = o.last_hidden_state[torch.arange(n), length - 1]; ids, sg, cur, alive = [b["ids"]], [seg], torch.full((n,), first_seg, device=x.device), torch.ones(n, dtype=torch.bool, device=x.device)
    for i in range(max_new):
        tok = model.lm.lm_head(last).argmax(-1); s = torch.where(alive, cur, -1); ids.append(torch.where(alive, tok, 0)[:, None]); sg.append(s[:, None]); real = torch.cat([real, alive[:, None]], 1)
        o = model.lm.model(inputs_embeds=model.lm.model.embed_tokens(tok)[:, None], attention_mask=real.long(), position_ids=(length + i)[:, None], past_key_values=pk, use_cache=True); pk = o.past_key_values; last = o.last_hidden_state[:, 0]
        cur = cur + (tok == NL).long(); alive = alive & (cur < first_seg + lines)
        if not alive.any(): break
    full = torch.cat(sg, 1); return dict(ids=torch.cat(ids, 1), seg=full[:, pre:], full_seg=full, cache=[(l.keys, l.values) for l in pk.layers])
