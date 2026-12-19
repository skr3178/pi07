# π1 vs our unit version: one-to-one mapping

Written 2026-12-17. The π1 column comes from the paper (`../../pi1.pdf`), ours from the code in this folder.
**Status (2026-12-18): trained and tested; results in [RESULTS.md](RESULTS.md).** Plan: [../pi1_lite_plan.md](../pi1_lite_plan.md). What to borrow or write: [BORROW_OR_WRITE.md](BORROW_OR_WRITE.md). Architecture diagrams: [ARCHITECTURE.md](ARCHITECTURE.md).

**Match:** ✅ same mechanism · 🟡 simplified · ❌ missing

## Model

| Unit | π1 | Ours | Match | Our code |
|---|---|---|---|---|
| Language model | Qwen3-8B, text only | SmolLM2-135M-Instruct, text only | ✅ 60× smaller | `model.py` `Pi1Unit.lm` |
| Vision encoder | ViT-g/16 from scratch, variable image sizes | 15M ViT/16 from scratch, fixed 128 px | ✅ much smaller | `model.py` `ViT` |
| Vision training goals | captions, contrastive, actions, boxes/keypoints, depth, normals, segmentation | first model: actions, depth. Second model (`full_vit7`): all seven, from COCO, Depth-Anything-V2 and MoGe-2 | ✅ all seven in the second model | `ViT.act`, `ViT.depth`, `vision7.py` |
| Action tokens for the language model | discretized actions, method not stated | 28 tokens per chunk: 4 low-frequency DCT values × 7 action dimensions, 128 bins | ✅ our own choice | `action_tokens` |
| Gradient blocking (Knowledge Insulation) | yes | yes | ✅ | `losses` (`kv` detached) |
| Action generator | flow matching, size not given | flow matching, 29.5M, 16 actions per chunk, 8 executed | ✅ | `Expert`, `generate` |
| Time conditioning | one shared projection + zero-initialised per-layer offsets | same | ✅ | `Norm` |
| Position encoding | multi-view rotary (mRoPE) | plain rotary + learned positions | 🟡 | `_rope` |
| Future video | training only; video sees actions, never the reverse | same rule, but one future frame 0.8 s ahead, both cameras | 🟡 | `generate` |
| Frozen video encoder | Wan video VAE | FLUX.2 **image** autoencoder | 🟡 no motion inside it | `build_data.py` `load_vae` |
| Noise schedules | actions: π0's beta; video: heavily noise-skewed, exact values not given | actions: Beta(1.5, 1); video: Beta(4, 1) | ✅ video skew is our guess | `losses` |
| Extra video loss (self-flow) | yes | no | ❌ | – |
| Value expert | distributional V and Q, learned by TD | same, 10.3M, 51 bins | ✅ | `values`, `td_target` |
| Reward | not given | 1 for success, discounted 0.995 per step | 🟡 our guess | `data.py` `fetch` |
| Advantage input | quantile from 0 to 1 | same, in steps of 10% | 🟡 quantile formula is our guess | `quantile`, `meta_text` |

Total size: 8B for π1, 190M for ours.

## Prompt, memory and reasoning

| Unit | π1 | Ours | Match | Our code |
|---|---|---|---|---|
| Metadata | quality and speed | speed only (fast / normal / slow, from episode length) | 🟡 | `data.py` `Store.speed` |
| Visual memory | 5 past frames at 1 Hz, all cameras | same timing, main camera only, 4 tokens per frame | 🟡 | `embed` |
| Text memory | plan + list of objects and their state | list of finished subtasks | 🟡 | `prompt_text` |
| Task reasoning | every 1–2 s, with visual evidence | every 1.2 s: "finished X; next Y" | 🟡 | `plan_text` |
| Motion reasoning | every ~0.25 s, with contacts and pixel positions | every 0.4 s: direction in cm, gripper, target pixel | 🟡 | `motion_text` |
| Real-time tricks | adaptive thinking, speculative decoding, parallel processes | none; the simulator waits | ❌ on purpose | – |

## Data and testing

| Unit | π1 | Ours | Match | Our code |
|---|---|---|---|---|
| Robot data | large and diverse, size not given | 500 LIBERO-10 episodes (138,090 frames), 50 of them held out | 🟡 tiny | `build_data.py` |
| Failed attempts | its own robot runs | 150 attempts recorded in our simulator (starts 30–44) | 🟡 small, and without plan labels | `rollout.py --record` |
| Internet images and text | yes | COCO images and captions, for the vision encoder only; the language model never sees them | 🟡 | `vision7.py`, `build_coco.py` |
| Human first-person video | yes | none | ❌ | – |
| Robots | many real ones | one simulated arm | 🟡 | `rollout.py` |
| Test | 300+ tasks in 8 unseen places | 10 known tasks with varied starting positions | 🟡 | `rollout.py` |
| Score | progress, success per hour, task horizon | progress (share of goal conditions met) and success | 🟡 no horizon yet | `rollout.py` |

## π1's ablations

| Ablation | How we run it | Status |
|---|---|---|
| no video prediction | `train.py --off video` | run with both encoders: +0.7 points (two-goal), −1.8 points (seven-goal); both within noise |
| no reasoning | `rollout.py --reason 0` | run: −20.0 points (significant) |
| no advantage | `rollout.py --q 0` | run: −1.4 points (noise) |
| ready-made vision-language model as the base | SmolVLM2-256M, built on the same language model | code written; fits locally with `--accum 8`; **not run yet** (stopped by the night suspend, 2026-12-18) |

## The three gaps that matter most

1. **Little internet data.** π1 learns general vision and language alongside actions. Our vision encoder now sees COCO, but the language model learns only from robot scenes, so it will not understand new objects or answer questions.
2. **An image encoder instead of a video encoder.** FLUX.2 is kept for the first run because it is already cached and only one future frame is predicted. If future prediction helps, switching to Wan is the first upgrade. It needs a download and a partial cache rebuild.
3. **The SmolVLM2-256M comparison is missing.** It repeats π1's most important ablation and comes after the base model trains properly.
