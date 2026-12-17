"""One pass over LIBERO-10: 128-px frames, frozen FLUX.2 latents (future-video target) and Depth-Anything depth (encoder target)."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / "data/libero_10_subtask", Path("/media/skr/storage/datasets/pi1_unit/libero10_128")
CAMS = {"main": "observation.images.image", "wrist": "observation.images.image2"}
SIZE = 128


def load_vae():
    sys.path.insert(0, str(ROOT.parent / "ImageWAM/third_party/flux2/src"))
    from flux2.autoencoder import AutoEncoder, AutoEncoderParams
    from safetensors.torch import load_file
    ae = AutoEncoder(AutoEncoderParams()); ae.load_state_dict(load_file("/media/skr/storage/models/imagewam/flux2/FLUX.2-dev/ae.safetensors"))
    return ae.cuda().eval().to(torch.bfloat16)


def load_depth():
    from transformers import AutoModelForDepthEstimation
    return AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf", local_files_only=True).cuda().eval()


@torch.no_grad()
def main():
    DST.mkdir(parents=True, exist_ok=False)
    data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SRC / "data/**/*.parquet"), recursive=True))]).sort_values("index").reset_index(drop=True)
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(SRC / "meta/episodes/**/*.parquet"), recursive=True))]).sort_values("episode_index").reset_index(drop=True)
    n = len(data); assert (data["index"].to_numpy() == np.arange(n)).all()
    fps = json.loads((SRC / "meta/info.json").read_text())["fps"]; ae, da = load_vae(), load_depth()
    mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
    mm = lambda f, t, s: np.lib.format.open_memmap(DST / f, mode="w+", dtype=t, shape=s)
    for name, key in CAMS.items():
        img, lat, dep = mm(f"{name}.npy", np.uint8, (n, 3, SIZE, SIZE)), mm(f"{name}_latent.npy", np.float16, (n, 128, 8, 8)), mm(f"{name}_depth.npy", np.float16, (n, 16, 16))
        for (c, f), rows in eps.groupby([f"videos/{key}/chunk_index", f"videos/{key}/file_index"]):
            dec = VideoDecoder(str(SRC / f"videos/{key}/chunk-{c:03d}/file-{f:03d}.mp4")); assert len(dec) == rows["length"].sum()
            for _, e in rows.iterrows():
                first, a, b = int(round(e[f"videos/{key}/from_timestamp"] * fps)), int(e["dataset_from_index"]), int(e["dataset_to_index"])
                for s in range(0, b - a, 64):
                    k = min(s + 64, b - a); x = dec[first + s:first + k].cuda().float(); y = F.interpolate(x, (SIZE, SIZE), mode="area").round()
                    img[a + s:a + k] = y.byte().cpu().numpy()
                    lat[a + s:a + k] = ae.encode((y / 127.5 - 1).bfloat16()).float().cpu().numpy().astype(np.float16)
                    with torch.autocast("cuda", torch.bfloat16):
                        d = da(pixel_values=(F.interpolate(x, (252, 252), mode="bilinear") / 255 - mean) / std).predicted_depth.float()
                    d = F.interpolate(d[:, None], (16, 16), mode="area").flatten(1); d = (d - d.median(1, True).values) / (d.std(1, keepdim=True) + 1e-3)
                    dep[a + s:a + k] = d.view(-1, 16, 16).cpu().numpy().astype(np.float16)
            print(name, c, f, b, "/", n, flush=True)
    start, end = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for _, e in eps.iterrows():
        a, b = int(e["dataset_from_index"]), int(e["dataset_to_index"]); start[a:b], end[a:b] = a, b - 1
    sys.path.insert(0, str(ROOT))
    from section_v_data import SUBTASKS, SectionVIndex
    tasks = pd.read_parquet(SRC / "meta/tasks.parquet")["task_index"]
    np.savez(DST / "meta.npz", state=np.stack(data["observation.state"]).astype(np.float32), action=np.stack(data["action"]).astype(np.float32), episode=data["episode_index"].to_numpy(),
             task=data["task_index"].to_numpy(), subtask=SectionVIndex(SRC, None).subtasks, ep_start=start, ep_end=end, success=np.ones(n, bool))
    (DST / "info.json").write_text(json.dumps({"tasks": {int(v): k for k, v in tasks.items()}, "subtasks": SUBTASKS}, indent=1)); print("done", n, flush=True)


if __name__ == "__main__":
    main()
