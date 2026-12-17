"""Add FLUX.2 latents and depth targets to recorded rollouts, so they train every element the demonstrations do (except subtask text)."""
import sys
import numpy as np, torch, torch.nn.functional as F
from build_data import load_depth, load_vae
from data import ROLL


@torch.no_grad()
def main(name):
    ae, da = load_vae(), load_depth(); mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
    for c in ("main", "wrist"):
        x = np.load(ROLL / name / f"{c}.npy", mmap_mode="r"); L, P = [], []
        for i in range(0, len(x), 64):
            y = torch.from_numpy(np.array(x[i:i + 64])).cuda().float(); L.append(ae.encode((y / 127.5 - 1).bfloat16()).float().cpu().numpy().astype(np.float16))
            with torch.autocast("cuda", torch.bfloat16): d = da(pixel_values=(F.interpolate(y, (252, 252), mode="bilinear") / 255 - mean) / std).predicted_depth.float()
            d = F.interpolate(d[:, None], (16, 16), mode="area").flatten(1); P.append(((d - d.median(1, True).values) / (d.std(1, keepdim=True) + 1e-3)).view(-1, 16, 16).cpu().numpy().astype(np.float16))
        np.save(ROLL / name / f"{c}_latent.npy", np.concatenate(L)); np.save(ROLL / name / f"{c}_depth.npy", np.concatenate(P)); print(c, len(x))


if __name__ == "__main__": main(sys.argv[1])
