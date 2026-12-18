# π1-lite: a small local reproduction of π1's mechanisms

One-to-one comparison with π1: [pi1_unit/MAPPING.md](pi1_unit/MAPPING.md). Architecture diagrams: [pi1_unit/ARCHITECTURE.md](pi1_unit/ARCHITECTURE.md).

Written 2026-12-17. Source paper: `../pi1.pdf`. Builds on the small test in `toy/` (results in [todo.md](todo.md)).

**Question:** do π1's main design choices each help at small scale, in simulation?
**Not the question:** π1's 6 min 53 s task horizon, unseen homes or new robot bodies. Those need data and compute we don't have.

A clean negative result on any element counts as a result.

## 1. Essential elements

What makes a model "π1-like", what the paper says, and the smallest version that still tests it. "Gap" marks what the paper leaves out, so our choice there is a guess.

| # | Element | In the paper | In π1-lite | Stage |
|---|---|---|---|---|
| E1 | **Action-native training** | text-only LLM (Qwen3-8B) + vision encoder from scratch, trained jointly on vision, language and action | SmolLM2-360M (text only) + ViT-S from scratch, vs SmolVLM2-500M, which is built on the same text-model architecture | B |
| E2 | **Robot-aware vision encoder** | captioning and contrastive losses, plus action, boxes/keypoints, depth, normals and segmentation | action loss + depth from Depth-Anything-V2-Small. Segmentation from SAM 3 only if depth helps | B |
| E3 | **Knowledge Insulation** | experts read the backbone's cache, but their gradient does not reach it. The backbone learns actions from discrete action tokens | same: stop-gradient + discrete action-token loss on the backbone | B |
| E4 | **Action + future-video expert** | one flow-matching expert predicts the action chunk and future video latents. Video sees actions, never the reverse. Video is training-only | same, with frozen FLUX.2 autoencoder latents | A, B |
| E5 | **Separate noise schedules** | actions: π0's beta schedule. Video: heavily skewed towards noise. **Gap:** the exact skew | actions: Beta(1.5, 1), as now. Video: try two skews, keep the better one | A |
| E6 | **Value expert + advantage quantile** | distributional V and Q learned by TD. The policy is conditioned on a quantile q: 0 = plain cloning, towards 1 = near-best. **Gap:** rewards, discount, how q is sampled | small V and Q heads, success reward. For an action ranked at quantile u, sample q uniformly from [0, u], so q = 0 covers all data | A, B |
| E7 | **Metadata prompt** | optional quality and speed fields | already works in the small test | done |
| E8 | **Short visual memory** | current frame + 5 earlier ones at 1 Hz | same, as extra image tokens | C |
| E9 | **Task-level reasoning** | every 1–2 s: check progress, update plan and object memory, choose the next subtask | text target: done subtasks, open subtasks, next subtask. Built from LIBERO-10 subtask labels | B |
| E10 | **Motion-level reasoning** | every ~250 ms: describe the next few seconds of motion with pixel coordinates | automatic text from the recorded trajectory: direction, distance, gripper change, target pixel of the gripper | B |
| E11 | **Progress-based evaluation** | task progress, successes per hour, task horizon | progress and success in LIBERO, plus a chained-goal horizon test | C |

**Left out on purpose:** internet and human-video pre-training, the 8B backbone, ViT-g, video self-flow, speculative decoding, the reasoning-effort token and real robots. The simulator waits for the model, so the real-time tricks have nothing to prove here.

## 2. What is really on disk (checked 2026-12-17)

An earlier table in our chat listed several models as available. Their cache folders are empty.

| Item | Status |
|---|---|
| LIBERO-Goal, 433 episodes, 52,895 frames, 96 px cache | ready |
| LIBERO-10 with subtask labels, 500 episodes, 138,090 frames, 256 px | ready; every frame labelled, about 2 subtasks per episode |
| FLUX.2 autoencoder | ready; tested on our frames: 36.8 dB at 96 px, 40.8 dB at 128 px |
| DINOv2-small, Depth-Anything-V2-Small, SAM 3 | weights present |
| Qwen3-8B | complete, but too big to train here and not needed |
| Own recorded rollouts | 12 episodes, 2 successes: too few for E6, so Stage A collects more |
| **SmolLM2-360M-Instruct** | **download, 0.7 GB** |
| **SmolVLM2-500M** | **download, 2.0 GB** (only config files are here) |
| Qwen3-0.6B, Qwen3-VL-2B/8B, Wan2.2, LTX-Video, DROID, full LIBERO | not here, not needed |

**Why SmolLM2 and not Qwen3:** π1's key ablation compares equal-sized models. SmolVLM2-500M and SmolLM2-360M share the same text architecture (960 wide, 32 layers), so the pair is nearly size-matched. Qwen3-0.6B against Qwen3-VL-2B is not.

**Code to reuse:**
- `toy/`: data cache, training loop, simulator rollouts, comparison videos
- `../pi_series/pi-zero-pytorch` (MIT): advantage tokens, binned value layer, `recap/`
- `../pi_series/openpi` (Apache-2.0): action tokenizer (`models/tokenizer.py`)
- `section_v_data.py`: corrected LIBERO-10 subtask text

## 3. Stage A: single mechanisms in the 11M test

No downloads. Dataset: LIBERO-Goal. Every arm gets three seeds.

**A0. Baseline.** Replace the current MLP action head with a small transformer expert, because E4's one-way attention needs tokens.
Gate: matches the current instruction-only error (0.315–0.319). If not, fix this first.

**A1. Future prediction (E4, E5).**

| Arm | Extra training target |
|---|---|
| none | – |
| future latents | FLUX.2 latents of future frames (π1) |
| future features | frozen DINOv2 features of future frames (JAM's idea) |
| **control** | FLUX.2 latents of the *current* frame |

The control separates "predicting the future helps" from "any extra image loss helps".
Gate: future beats both *none* and *control*.

**A2. Advantage conditioning (E6).**
1. Collect about 1,000 simulator episodes from deliberately under-trained policies, keeping successes and failures.
2. Train V and Q on demonstrations + these episodes.
3. Compare: demonstrations only; everything mixed, no label; mixed + success label; mixed + quantile (asked for q = 0, 0.5, 0.9).

Check before training the policy: Q must rank successful held-out episodes above failed ones.
Gate: q = 0.9 beats q = 0, *and* beats demonstrations only. Our synthetic quality labels never passed that second test.

**A3. Combine** the winners of A1 and A2 and check that the gains add up.

## 4. Stage B: the ~460M π1-lite model

Datasets: LIBERO-10 (with subtasks) + LIBERO-Goal, 128 px, two cameras.

```
 2 cameras ─► ViT-S (from scratch) ─┐
 instruction, metadata, q ──────────┼─► SmolLM2-360M ─► text: plan + next subtask (E9)
 robot state ───────────────────────┘        │                motion description (E10)
                                             │                discrete action tokens (E3)
                              cache, no gradient back
                                  ┌──────────┴──────────┐
                                  ▼                     ▼
                        action + video expert      value expert
                        16 actions │ future        V and Q
                                   │ latents       (training only)
                                   └ training only
```

**B0. Build and overfit.** One batch must reach near-zero loss on every output. Test that changing the video tokens leaves the actions bit-identical, and that no expert gradient reaches the backbone.

**B1. Vision encoder warm-up (E2).** Train the ViT alone with action and depth losses. Score it like the paper: freeze it, then predict actions on held-out episodes, against frozen DINOv2 and SmolVLM2's encoder.

**B2. Pilot.** One seed each of the native model and the SmolVLM2 version.
Gate: native reaches a sensible error and its curve has flattened. If it is still falling, lengthen *all* runs equally.

**B3. π1's ablation table, scaled down.** Same robot samples for every model, three seeds each:

| Model | Needs its own training? |
|---|---|
| full π1-lite | yes |
| no video prediction | yes |
| SmolVLM2 base instead of native | yes |
| no reasoning (instruction goes straight to action) | no, switched off at test time |
| no advantage (q = 0) | no, switched off at test time |

**Expected result:** the SmolVLM2 version may well win. π1's native model saw a huge mix of images, text and robot data; ours sees about 190,000 robot frames. If it wins, the conclusion is that action-native training needs that data, not that π1 is wrong.

## 5. Stage C: longer tasks

Only with a Stage B model that works.

**C1. Chained goals (E11).** All ten LIBERO-Goal tasks share one scene. Give 1, 2, 3, 4… goals in a row without a reset and count completed goals. The horizon is the chain length, in demonstration seconds (about 6 s per goal), at which half the episodes complete more than half their goals. This is our own stand-in for π1's metric and the numbers are not comparable. Chains that undo each other or cannot physically follow are excluded beforehand.

**C2. Memory (E8, E9).** On those chains: no memory, 5 past frames, text plan, both.

## 6. How we decide

- **Offline:** action error on held-out episodes, three seeds, episode-level confidence intervals. Seeds currently differ by about 0.003.
- **Simulator starts (50 per task) are split and never shared:** 0–1 development, 2–29 final test, 30–49 collecting training episodes. Corrected 2026-12-17: the first version used all 50 for testing.
- **Simulator test:** 28 starts × 10 tasks = **280 episodes per condition**, same starts for all. That detects differences of roughly 12 points.
- **Held-out demonstrations (5 per task):** 2 for validation during development, 3 for the final test.
- **Simulator success decides** when the two disagree.
- Arms, gates and main metric are fixed before each stage runs. Failed arms are reported too.

## 7. Cost

Measured on this GPU:

| Measurement | Value |
|---|---|
| 11M policy, 6,000 steps, running alone | 2.3 min (7–18 min when sharing the GPU) |
| FLUX.2 latents for both LIBERO-Goal cameras at 96 px | 845 frames/s, so about 2 min and 1 GB |
| Simulator with the 11M policy | about 57 steps/s per process, three in parallel |
| 460M model, 128 px, batch 32, with video | 81 samples/s, 20.4 of 24 GB |
| Same at 224 px, batch 16, with video | **out of memory**, hence 128 px |

Estimates from those numbers:

| Stage | GPU time |
|---|---|
| A: about 25 small runs + 280-episode evaluations | 5–8 h (the transformer expert's speed is not measured yet) |
| B2: 2 pilot runs of 480,000 samples | 3.3 h |
| B3: 9 runs of 480,000 samples | 15 h; up to 46 h if runs need 1.5M samples, as the small test did |
| B and C simulator runs | to be measured; text generation will slow them |

Writing the code takes minutes per stage; GPU time dominates.

## 8. Order and stop rules

1. A0 → A1 → A2 → A3.
2. **After A:** if neither A1 nor A2 passes, write that up and stop. E1 alone can still be tested with B2.
3. B0 → B1 → B2. **After B2:** commit to the 15–46 h of B3 only if both pilots learn the tasks.
4. C only if B3 gives a model that completes single tasks reliably.

**First step:** A0 and the latent cache, then the four A1 arms.
