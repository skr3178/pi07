"""Run pi1_unit training commands on a Modal GPU with the same paths as the local PC, so no code changes are needed.

  modal run --detach pi1_unit/modal_train.py --cmd "train.py --name full_novideo --steps 20000 --rollouts collect_r2 --off video"
Volumes: pi1-unit-data (robot data, rollouts), pi1-coco128, pi1-models (SmolLM2), pi1-ckpt (checkpoints + run reports, read back with
`modal volume get pi1-ckpt <run> <local dir>`). Simulator runs stay local.
"""
import shlex, subprocess
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent; ROOT = "/root/pi07_code"
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.7.1", "numpy==2.2.6", "transformers==4.56.1", "pandas", "scipy", "einops", "safetensors", "accelerate", extra_index_url="https://download.pytorch.org/whl/cu128")
         .env({"TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"})
         .add_local_dir(str(HERE), f"{ROOT}/pi1_unit", ignore=["__pycache__", "*.pyc"])
         .add_local_dir(str(HERE.parent / "artifacts/pi1_unit/gates"), f"{ROOT}/artifacts/pi1_unit/gates"))
vol = {"/vol/data": modal.Volume.from_name("pi1-unit-data"), "/vol/coco": modal.Volume.from_name("pi1-coco128"),       # copied to local disk at start (random reads)
       "/media/skr/storage/models/pi1_unit": modal.Volume.from_name("pi1-models"), "/media/skr/storage/checkpoints/pi1_unit": modal.Volume.from_name("pi1-ckpt")}
app = modal.App("pi1-unit-train")


@app.function(image=image, gpu="H100", volumes=vol, timeout=8 * 3600, cpu=16, memory=98304, ephemeral_disk=200 * 1024)
def run(cmd: str):
    a = shlex.split(cmd); rolls = a[a.index("--rollouts") + 1].split(",") if "--rollouts" in a else []; D = "/media/skr/storage/datasets"
    copy = [f"mkdir -p {D}/pi1_unit/rollouts", f"cp -r /vol/data/libero10_128 {D}/pi1_unit/"] + [f"cp -r /vol/data/rollouts/{r} {D}/pi1_unit/rollouts/" for r in rolls if r] + ([f"cp -r /vol/coco {D}/coco128"] if "vision7" in cmd else [])
    subprocess.run(" && ".join(copy), shell=True, check=True)
    name = a[a.index("--name") + 1] if "--name" in a else "vision7"
    log = Path(f"/media/skr/storage/checkpoints/pi1_unit/{name}"); log.mkdir(parents=True, exist_ok=True)
    with open(log / "cloud.log", "a") as f:
        p = subprocess.run(f"cd {ROOT}/pi1_unit && python {cmd}", shell=True, stdout=f, stderr=subprocess.STDOUT)
    subprocess.run(f"cp -r {ROOT}/artifacts/pi1_unit/* {log}/ 2>/dev/null; nvidia-smi >> {log}/cloud.log", shell=True)
    vol["/media/skr/storage/checkpoints/pi1_unit"].commit(); print("exit", p.returncode); return p.returncode


@app.local_entrypoint()
def main(cmd: str):
    print(run.remote(cmd))
