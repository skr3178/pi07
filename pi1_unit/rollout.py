"""LIBERO-10 episodes with many simulators in parallel. Reports success and task progress (share of goal conditions met).
--record stores every episode, failures included, as training data for the value expert."""
import argparse, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent; EXEC, PLAN_EVERY, MAX = 8, 24, 520
SPLITS = dict(dev=(0, 2), test=(2, 28), collect=(30, 15), valuecheck=(45, 5))   # first start, count; never overlapping. valuecheck: held-out episodes for gate G7


def worker(conn):
    sys.path.insert(0, str(ROOT)); from run_goal_development import LiberoEnv, _get_suite
    import cv2
    suite, env = _get_suite("libero_10"), None
    small = lambda o: [cv2.resize(np.ascontiguousarray(o["pixels"][k]), (128, 128), interpolation=cv2.INTER_AREA) for k in ("image", "image2")]
    def progress():
        d = env._env.env; g = d.parsed_problem["goal_state"]; return float(np.mean([bool(d._eval_predicate(x)) for x in g]))
    while True:
        msg = conn.recv()
        if msg is None: break
        if msg[0] == "reset":
            if env: env.close()
            env = LiberoEnv(suite, msg[1], "libero_10", obs_type="pixels_agent_pos", episode_index=msg[2], num_steps_wait=10); o, _ = env.reset(seed=1000 + msg[2]); conn.send((suite.get_task(msg[1]).language, small(o), o["agent_pos"].astype(np.float32)))
        else:
            fr, st, pr, ok, end = [], [], 0., False, False
            for a in msg[1]:
                o, _, term, trunc, info = env.step(np.clip(a, -1, 1).astype(np.float32)); fr.append(small(o)); st.append(o["agent_pos"].astype(np.float32)); pr = max(pr, progress()); ok = bool(info.get("is_success", False)); end = bool(term or trunc)
                if ok or end: break
            conn.send((fr, st, max(pr, float(ok)), ok, ok or end))


def main(a):
    import imageio.v2 as imageio, torch
    from PIL import Image, ImageDraw
    from data import BACK, NMEM, SEC, TOK, enc, meta_text, prompt_text
    from model import ADIM, H, Pi1Unit
    import think
    D = "cuda"; ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False); model = Pi1Unit(ck["stats"], base=ck["args"].get("base", "text")); model.load_state_dict(ck["model"]); model = model.float().to(D).eval(); S = {k: np.asarray(v, np.float32) for k, v in ck["stats"].items()}
    out = ROOT / "artifacts/pi1_unit/rollouts" / a.name; out.mkdir(parents=True, exist_ok=False); ctx = mp.get_context("spawn"); pipes, procs = [], []
    for _ in range(a.envs): c, w = ctx.Pipe(); p = ctx.Process(target=worker, args=(w,), daemon=True); p.start(); pipes.append(c); procs.append(p)
    jobs = [(t, i) for i in range(a.first_init, a.first_init + a.starts) for t in range(10)]; rows, rec = [], []; g = torch.Generator(D).manual_seed(a.seed); t0 = time.time(); think_s = act_s = 0.; calls = 0
    for w in range(0, len(jobs), a.envs):
        wave = jobs[w:w + a.envs]; E = []
        for c, j in zip(pipes, wave): c.send(("reset", *j))
        for c, j in zip(pipes, wave): lang, im, st = c.recv(); E.append(dict(job=j, task=lang, main=[im[0]], wrist=[im[1]], state=[st], act=[], done=False, ok=False, prog=0., plan="", mem=[()], log=[]))
        for step in range(0, MAX, EXEC):
            live = [k for k, e in enumerate(E) if not e["done"]]
            if not live: break
            ids, seg = [], []; fresh = step % PLAN_EVERY == 0
            for k in live:
                e = E[k]; old = e["mem"][max(0, len(e["mem"]) - 1 - BACK // PLAN_EVERY)]; A, B = enc(prompt_text(e["task"], old)), enc(meta_text(a.speed or None, a.q if a.q >= 0 else None)) if a.speed or a.q >= 0 else []
                P = enc(e["plan"]) if a.reason and not fresh and e["plan"] else (enc("Plan:") if a.reason and fresh and a.force_plan else []); ids.append(A + B + P); seg.append([1] * len(A) + [2] * len(B) + [3] * len(P))
            L = max(map(len, ids)); pad = lambda x, v: torch.tensor([r + [v] * (L - len(r)) for r in x], device=D); pick = lambda f: torch.from_numpy(np.stack([f(E[k]) for k in live])).to(D)
            b = dict(main=pick(lambda e: e["main"][-1].transpose(2, 0, 1)), wrist=pick(lambda e: e["wrist"][-1].transpose(2, 0, 1)), mem=pick(lambda e: np.stack([e["main"][max(0, len(e["main"]) - 1 - SEC * m)] for m in range(NMEM, 0, -1)]).transpose(0, 3, 1, 2)), state=pick(lambda e: (e["state"][-1] - S["state_mean"]) / S["state_std"]), ids=pad(ids, 0), seg=pad(seg, -1))
            with torch.no_grad(), torch.autocast(D, torch.bfloat16):
                torch.cuda.synchronize(); t1 = time.time()
                if a.reason:
                    r = think.generate_text(model, b, 2 if fresh else 1, first_seg=3 if fresh else 4); cache, fs = r["cache"], r["full_seg"]; new = r["ids"][:, L:].cpu(); ns = r["seg"][:, L:].cpu()
                    for j, k in enumerate(live):
                        if fresh:
                            p = ("Plan:" if a.force_plan else "") + TOK.decode(new[j][ns[j] == 3]); E[k]["plan"] = p; f = p.split("finished ")[-1].split("; next")[0].strip() if "finished " in p else None
                            E[k]["mem"].append(E[k]["mem"][-1] if f is None and a.force_plan else () if f in (None, "nothing") else tuple(f.split(", ")))   # no plan parsed: keep the memory (old code reset it)
                        E[k]["motion"] = TOK.decode(new[j][ns[j] == 4]).strip(); E[k]["log"].append((step, E[k]["plan"].strip(), E[k]["motion"]))
                else: x, fs = model.embed(model.images(b), b); cache = model.backbone(x)[1]
                torch.cuda.synchronize(); t2 = time.time(); act = model.sample_actions(cache, fs, torch.randn(len(live), H, ADIM, device=D, generator=g)).float().cpu().numpy() * S["act_std"] + S["act_mean"]; think_s += t2 - t1; act_s += time.time() - t2; calls += 1
            act[..., 6] = np.where(act[..., 6] > 0, 1., -1.)
            if a.noise: act[..., :6] += np.random.default_rng([a.seed, w, step]).normal(size=act[..., :6].shape) * a.noise * S["act_std"][:6]
            for j, k in enumerate(live): pipes[k].send(("step", act[j, :EXEC]))
            for j, k in enumerate(live):
                fr, st, pr, ok, end = pipes[k].recv(); e = E[k]; e["act"] += list(act[j, :len(fr)]); e["main"] += [f[0] for f in fr]; e["wrist"] += [f[1] for f in fr]; e["state"] += st; e["prog"] = max(e["prog"], pr); e["ok"] |= ok; e["done"] = ok or end or len(e["act"]) >= MAX
        for e in E:
            rows.append(dict(task=e["job"][0], init=e["job"][1], instruction=e["task"], success=e["ok"], progress=e["prog"], steps=len(e["act"]), text=e["log"][::3]))
            if a.record: n = len(e["act"]); rec.append((e["task"], np.stack(e["main"][:n]), np.stack(e["wrist"][:n]), np.stack(e["state"][:n]), np.stack(e["act"]).astype(np.float32), e["ok"]))
            if e["job"][1] < a.first_init + a.videos:
                v = imageio.get_writer(str(out / f"task{e['job'][0]}_init{e['job'][1]}.mp4"), fps=10, codec="libx264", quality=7, macro_block_size=8)
                for i in range(0, len(e["main"]), 2):
                    bar = Image.new("RGB", (640, 64), (20, 20, 20)); d = ImageDraw.Draw(bar); lg = e["log"][min(i // EXEC, len(e["log"]) - 1)] if e["log"] else (0, "", ""); last = i >= len(e["main"]) - 2
                    for q, (txt, col) in enumerate(((e["task"], (255,) * 3), (lg[1], (170, 220, 255)), (lg[2], (200, 255, 190)), (("SUCCESS" if e["ok"] else "NOT COMPLETED") + f", progress {e['prog']:.0%}" if last else f"step {i}", (255, 220, 150)))): d.text((5, 3 + 15 * q), txt[:110], fill=col)
                    up = lambda x: np.asarray(Image.fromarray(x).resize((320, 320), Image.Resampling.BICUBIC)); fr = np.concatenate([np.asarray(bar), np.concatenate([up(e["main"][i]), up(e["wrist"][i])], 1)], 0)
                    for _ in range(15 if last else 1): v.append_data(fr)
                v.close()
        s = np.mean([r["success"] for r in rows]); print(f"{len(rows)}/{len(jobs)} success {s:.3f} progress {np.mean([r['progress'] for r in rows]):.3f} {time.time() - t0:.0f}s", flush=True)
        (out / "report.json").write_text(json.dumps(dict(args=vars(a), successes=int(sum(r["success"] for r in rows)), total=len(rows), progress=float(np.mean([r["progress"] for r in rows])), text_ms=1000 * think_s / calls, action_ms=1000 * act_s / calls, wall_seconds=time.time() - t0, per_task={t: float(np.mean([r["success"] for r in rows if r["task"] == t])) for t in range(10) if any(r["task"] == t for r in rows)}, episodes=rows)))
    for c in pipes: c.send(None)
    if a.record:
        dst = Path("/media/skr/storage/datasets/pi1_unit/rollouts") / a.name; dst.mkdir(parents=True, exist_ok=False); names = json.loads(Path("/media/skr/storage/datasets/pi1_unit/libero10_128/info.json").read_text())["tasks"]; inv = {v: int(k) for k, v in names.items()}; n = [len(r[1]) for r in rec]; a0 = np.repeat(np.cumsum([0] + n[:-1]), n)
        for c, q in (("main", 1), ("wrist", 2)): np.save(dst / f"{c}.npy", np.concatenate([r[q] for r in rec]).transpose(0, 3, 1, 2))
        np.savez(dst / "meta.npz", state=np.concatenate([r[3] for r in rec]), action=np.concatenate([r[4] for r in rec]), episode=np.repeat(np.arange(len(n)), n), task=np.repeat([inv[r[0]] for r in rec], n), ep_start=a0, ep_end=a0 + np.repeat(n, n) - 1, success=np.repeat([r[5] for r in rec], n)); print("recorded", sum(n), "frames in", dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--name", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--split", choices=list(SPLITS), default="dev"); p.add_argument("--starts", type=int, default=0, help="0 = the whole split"); p.add_argument("--envs", type=int, default=20); p.add_argument("--q", type=int, default=90, help="-1 = leave out"); p.add_argument("--speed", default="fast"); p.add_argument("--force-plan", type=int, default=1, help="0 = old behaviour: the model may skip the plan line")
    p.add_argument("--reason", type=int, default=1); p.add_argument("--record", action="store_true"); p.add_argument("--noise", type=float, default=0.); p.add_argument("--videos", type=int, default=0, help="record videos for this many starts per task"); p.add_argument("--seed", type=int, default=0); a = p.parse_args(); a.first_init, n = SPLITS[a.split]; a.starts = min(a.starts or n, n)
    if a.record and a.split not in ("collect", "valuecheck"): p.error("episodes may only be recorded on the collect and valuecheck splits")
    main(a)
