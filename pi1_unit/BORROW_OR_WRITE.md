# π1 unit: what to borrow, what to write, and how to compare

Written 2026-12-17. Part-by-part comparison with π1: [MAPPING.md](MAPPING.md). Plan: [../pi1_lite_plan.md](../pi1_lite_plan.md).

Most standard parts can be borrowed. What we write ourselves is mainly what is new in π1, because Physical Intelligence has released no code beyond π0.5.

**Status (2026-12-17): all code checks below pass** (`tests.py`, `tests.py --overfit`, `parity.py`, end-to-end dry run). Nothing has been trained for real yet, so nothing is known about task success.

## Borrow or write

| Part | Verdict | Source | What we have now |
|---|---|---|---|
| Language model | Borrow as is | SmolLM2 through `transformers` | borrowed |
| Video encoder (frozen) | Borrow as is | FLUX.2 autoencoder, code bundled with ImageWAM | borrowed |
| Simulator and demonstrations | Borrow as is | LIBERO | borrowed |
| Action tokenizer | Borrow | FAST, used by openpi `models/tokenizer.py` | ours, simplified: 4 DCT coefficients × 7 action dimensions = 28 tokens |
| Flow-matching action expert | Adapt | openpi `models_pytorch/pi0_pytorch.py`; SmolVLA in LeRobot | ours, `model.py` `Expert`, `generate` |
| Blocking expert gradients from the backbone | Adapt | pi-zero-pytorch `knowledge_insulate` (no code for it found in openpi) | ours |
| Value predicted as a distribution | Adapt | pi-zero-pytorch `BinnedValueLayer` | ours, `model.py` `values` |
| Vision encoder | Borrow the design, train it ourselves | any standard ViT | ours, `model.py` `ViT` |
| Learning V and Q by TD | Write | pi-zero-pytorch learns from returns instead | ours, `td_target` |
| Advantage as a continuous number from 0 to 1 | Write | pi-zero-pytorch only has yes/no advantage | ours, `quantile` |
| Video that sees actions, never the reverse | Write | JAM is the closest local reference | ours, `generate` |
| Memory, plan and motion text | Write | no code found | ours, `data.py`, `think.py` |
| Data pipeline and joining it all | Write | – | ours, `data.py`, `train.py`, `rollout.py` |

**Licenses:** openpi and LeRobot are Apache-2.0; pi-zero-pytorch, JAM and ImageWAM are MIT. Copied code must keep its license notice, because this repository is public. Model weights have their own licenses and are not committed.

## Test 1: is our code correct?

Feed the same inputs to our module and to the reference, then compare the outputs.

Run with `python pi1_unit/parity.py`. It executes the reference code itself, and every comparison has a deliberately wrong control that must fail.

| Our part | Compared with | Result |
|---|---|---|
| Flow matching: noisy actions, loss, 10-step sampling, noise-level distribution | openpi `PI0Pytorch.forward`, `sample_actions`, `sample_time` | match (loss 3.18819 both; sampling rel. diff 1e-6) |
| Value bins, expected value, V and Q losses | pi-zero-pytorch `BinnedValueLayer` | match (rel. diff ≤ 1e-5) |
| TD target | a plain one-atom-at-a-time loop (no public reference) | match (max diff 1.5e-6) |
| Gradient blocking | pi-zero-pytorch `pizero_attend` with its knowledge-insulation mask | same outputs and expert gradients; backbone gets none |
| Parts new in π1 | `tests.py`: 13 behaviour checks, e.g. actions ignore the video | all pass |
| Learning at all | `tests.py --overfit`: one batch of 8, 400 steps | passes; video loss falls slowest (2.32 → 0.84) |

**Action tokens vs FAST** (824 validation chunks, error in action standard deviations):

| | Tokens per chunk | Error | Gripper right |
|---|---|---|---|
| ours, 4 coefficients (in use) | 28 | 0.0094 | 99.9% |
| ours, 8 coefficients | 56 | 0.0025 | 100% |
| FAST | 22 on average (9–44) | 0.0032 | 100% |

FAST is 3× more accurate with fewer tokens, so swapping it in is recommended. Not done yet.

**End-to-end dry run** (local RTX PRO 4000, 24 GB): train 20 steps → 10 simulator episodes recorded → targets added → train 10 steps on demos + recordings. Every step completes. 0/10 successes, as expected after 20 steps. A harmless EGL error appears when the simulators close.

**Speed and memory, local GPU:** batch 32 fits (16.5–18.5 GB, 0.38 s/step, 85 samples/s, about 2.1 h for 20,000 steps). Batch 48 and above run out of memory, so the default is now 32.

## Test 2: does each idea help?

Published results. The protocols differ, so compare only within a row.

| Test | Without | With |
|---|---|---|
| π1, video prediction (successes per hour, short tasks) | 44.0 | 49.9 |
| π1, reasoning (same measure) | 41.7 | 49.9 |
| π1, advantage (same measure) | 44.8 | 49.9 |
| π0.5 plus training-only video, LIBERO average | 96.85% | 98.05% |
| Same method, RoboTwin 2.0 average | 58.33% | 71.18% |
| SaiVLA-JEPA, future prediction, LIBERO-10 tasks in LIBERO-Plus | 77.45% | 73.84% |

**Why SaiVLA-JEPA matters most for our design**

| Version (LIBERO-Plus, 10,030 episodes each) | LIBERO-10 | Overall |
|---|---|---|
| No extra visual features | 53.12% | 71.63% |
| Extra visual features, no future prediction | 77.45% | 82.45% |
| Extra features + future prediction, loss weight 0.1 | 73.84% | 81.99% |
| Same, loss weight 0.3 | 75.98% | 82.70% |
| Same, loss weight 1.0 | 74.32% | 82.80% |

Comparing only the first and third rows looks like a 20-point gain from predicting the future. The second row shows the gain came with the extra features. The authors found no detectable overall benefit from future prediction at their training budget. Their method predicts visual features, not video frames, so it is related to π1's idea but not the same.

## What this changes in our plan

1. **Add a control to the video ablation:** train one version that predicts the *current* frame instead of the future one. Without it we could not say that predicting the future is what helped. Not built yet.
2. **Expect limited sensitivity:** our 280 test episodes detect differences of about 12 points. A 1.2-point gain would be invisible.

## Recommendation

Keep the current code and check it against the references rather than rewriting it. Swap in FAST only if it reproduces our actions better with a similar number of tokens. Run these checks and `tests.py` before any training.

## Sources

- Training-only video supervision on π0.5: https://arxiv.org/html/2610.34593 (only part of the page could be read; no π0.5 score for LIBERO-10 alone was found)
- SaiVLA-JEPA: https://arxiv.org/pdf/2610.38508 (Tables 2–4)
- π1: https://www.pi.website/blog/pi1 (numbers from the paper)
- Code: https://github.com/Physical-Intelligence/openpi · https://github.com/lucidrains/pi-zero-pytorch · https://github.com/y0urOy/JAM · https://github.com/yuyangalin/ImageWAM · https://github.com/huggingface/lerobot
