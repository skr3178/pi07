# π1 unit replication: results

Final, 2026-12-18 09:35; two more runs added 2026-12-19 (no video and a second seed, both with the seven-goal ViT). Every arm is tested on the same 280 held-out simulator starts.

**In one line:** the best model, all π1 parts plus a seven-goal vision encoder, solves **67.5%** of LIBERO-10 test episodes. Removing its reasoning text costs 20 points, the clearest result of the study and the same direction as π1.

## What was tested

- **Model:** Pi1Unit, 190M parameters (SmolLM2-135M text model, our 15M ViT trained from scratch, generation expert for actions and video, value expert). See [ARCHITECTURE.md](ARCHITECTURE.md).
- **Training:** 20,000 steps, batch 32, on LIBERO-10 demonstrations plus 150 recorded attempts of our own (collect starts 30–44), on one RTX PRO 4000 (24 GB), about 2.5 h per model.
- **Test:** the LIBERO-10 simulator, 10 tasks × 28 starts (starts 2–29) = 280 episodes per arm, never seen in training. The same 280 starts for every arm, so differences are paired.
- **Gates:** every subunit passed its gate before the assembled test ([GATES.md](GATES.md)). Two gate changes were made after results; both are recorded there and both were approved by the user.

## Main table

| Model | Arm | Success (95% CI) | Task progress | Change vs its full arm, same starts (95% CI) |
|---|---|---|---|---|
| **seven-goal ViT** (`full_vit7`) | **full** | **67.5% (61.8–72.9)** | 77.9% | – |
| | no reasoning | 47.5% (41.8–53.2) | 63.1% | **−20.0 (−26.4 to −13.6)** |
| | no advantage (q = 0) | 66.1% (60.4–71.4) | 77.9% | −1.4 (−6.8 to +3.9) |
| | no video (trained without it) | 65.7% (60.0–71.1) | 76.2% | −1.8 (−8.2 to +4.6) |
| | full, second seed (seed 1) | 66.4% (61.1–71.8) | 78.2% | −1.1 (−7.1 to +5.0) |
| two-goal ViT (`full`) | full | 41.8% (36.1–47.5) | 55.7% | – |
| | no reasoning | 28.6% (23.6–33.9) | 47.0% | **−13.2 (−19.6 to −7.1)** |
| | no advantage (q = 0) | 39.6% (33.9–45.4) | 55.4% | −2.1 (−7.1 to +2.9) |
| | no video (trained without it) | 42.5% (36.4–48.2) | 59.1% | +0.7 (−5.4 to +6.8) |
| seven-goal vs two-goal ViT | full vs full | | | **+25.7 (+19.3 to +32.5)** |

- **Task progress:** counts finished subtasks, with half credit for one of two.
- **Test-time switches:** "no reasoning" and "no advantage" reuse the same checkpoint with the text or the advantage switched off when the model runs.
- **Plan fix:** all arms with text use the plan fix described below.
- **Seed spread:** the same model trained with another seed scores 1.1 points lower, so differences of 1–2 points between arms are within seed noise.
- **Gradient in pieces:** the no-video and second-seed runs were trained with `--accum 4`, so they fit beside other programs on the GPU (about 8 GB, 3.6 h per model). Each batch of 32 is computed in 4 pieces whose summed gradient equals the one-piece gradient (checked: cosine 0.998, losses equal to 4 decimals with 2 pieces).

Success per task, full arms:

| Task | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| two-goal ViT | 18% | 21% | 89% | 71% | 39% | 39% | 32% | 32% | 11% | 64% |
| seven-goal ViT | 82% | 68% | 86% | 89% | 71% | 57% | 36% | 79% | 32% | 75% |

## Compared with π1

π1's ablations measure successes per hour on short real-robot tasks; ours measure success rate on LIBERO-10. The measures differ, so compare the direction and relative size only.

| Removed part | π1: full → without | π1 relative change | Ours, seven-goal ViT | Ours, two-goal ViT | Significant in ours? |
|---|---|---|---|---|---|
| reasoning text | 49.9 → 41.7 | −16% | 67.5 → 47.5 (−30%) | 41.8 → 28.6 (−32%) | **yes, both** |
| advantage conditioning | 49.9 → 44.8 | −10% | 67.5 → 66.1 (−2%) | 41.8 → 39.6 (−5%) | no |
| video prediction | 49.9 → 44.0 | −12% | 67.5 → 65.7 (−3%) | 41.8 → 42.5 (+2%) | no |

**Matches π1:**
- Reasoning text is the largest single gain, significant for both encoders.
- A vision encoder trained from scratch on many vision goals is a large gain, in line with π1's own from-scratch ViT trained on many goals. Our encoder adds normals, segmentation, boxes, keypoints and captions to depth and actions, for +25.7 points.
- Advantage conditioning points the same way as in π1 on both models, but by 1–2 points, too small to detect with 280 episodes.

**Does not match π1:** training-only video prediction gives no detectable gain with either encoder. With the seven-goal ViT, removing it costs 1.8 points, the same direction as π1 but no larger than the seed spread (1.1). Possible reasons:
- one frame 16 steps ahead is a weak target;
- 150 recorded attempts is a small amount of data.

SaiVLA-JEPA also found future prediction no better than current-frame features on LIBERO-10 (73.84% vs 77.45%).

**Memory:** the seven-goal model is the first whose plans use the past frames. Blanking them lowers plan accuracy by 0.095 (gate G8); for every earlier model the change was zero or negative.

**Differences in protocol:**
- Our "no reasoning" and "no advantage" arms use the full model's checkpoint, with the text or the advantage switched off at test time. π1 may have trained separate models.
- Our "no video" arm is a separately trained model.
- The seven-goal ViT had 3,000 extra pre-training steps on COCO and MoGe-2 normals, so part of its gain may be extra compute and data, not the goals themselves. No control with the same steps on two goals was run.
- Two seeds for the full seven-goal model (67.5% and 66.4%); one seed for every other model.

## Bug found and fixed: plan skipping

The first test of the full model scored **33.6%**. In 35% of plan steps the model wrote a motion line where the plan should be (41% in failed episodes, 13% in successful ones).

- **Cause:** the recorded attempts have no plan labels, so in training the model saw motion lines with no plan in front of them, and learned that skipping is allowed. The r2 model, trained without them, never skipped.
- **Second fault:** when the plan was missing, the rollout code reset the "finished subtasks" memory to *nothing*.
- **Fix, at test time only, no retraining** (`rollout.py --force-plan 1`, now the default): every plan step starts with the text "Plan:", and the memory is kept when no plan can be read.
- **Effect on the same model:** 33.6% → 41.8%, a gain of +8.2 points (95% CI +3.2 to +13.6).

| Same full checkpoint | Success | Plan steps without a plan |
|---|---|---|
| before the fix | 33.6% | 35% |
| after the fix | 41.8% | 0% |
| no advantage, before / after | 31.1% / 39.6% | 35% / 0% |

The no-reasoning arm writes no text, so the fix does not affect it. The no-video arm was tested only after the fix.

A training-side fix would add plan labels to the recorded attempts. It has not been run.

## Offline gates of the full model

All 7 blocking gates pass with the deployment prompt (`Advantage: p90`, `Speed: fast`). Without any metadata line, plan accuracy drops to 0.798 and gripper accuracy to 0.836. Details are in [GATES.md](GATES.md).

| | full |
|---|---|
| plan exact match (generated) | 0.979 |
| gripper command right | 0.911 |
| target pixel error | 4.6 px |
| flow action error, zero noise | 0.380 (blind 0.626) |
| future video latent error | 0.553 (copy-current 0.698) |
| value: AUC success vs failure (r3) | 0.795 |

## Seven-goal vision encoder (stage 2, gate G2+)

π1 trains its ViT from scratch on many vision goals. Our stage-2 ViT (the same 15M size) was trained for 3,000 steps on all seven goals: depth, normals (from MoGe-2), segmentation, boxes, keypoints, contrastive caption matching and captioning (COCO at 128 px), plus actions. All 8 blocking checks pass.

| Check | Value | Mark |
|---|---|---|
| depth error | 0.051 | ≤ 0.5 × predicting zero (0.448) |
| actions, probe | 0.374 | < blind (0.626), ≤ 1.05 × two-goal encoder (0.376) |
| normals, mean angle error | 8.5° | < average normal (16.7°) |
| COCO segmentation pixel accuracy | 0.728 | > all background (0.670) |
| COCO box-centre class accuracy | 0.423 | > most common class (0.294) |
| COCO keypoint cell accuracy | 0.207 | > 5 × chance (0.078) |
| COCO caption perplexity | 35.3 | < word frequency (893.8) |
| COCO caption → image retrieval, R@1 of 1000 | 0.069 | > 10 × chance (0.010) |

The full model started from this ViT (`full_vit7`) passes all 7 blocking offline gates with the deployment prompt: plan 0.978, gripper 0.913, pixel error 4.5 px, flow action error 0.365 (the lowest of all models). Its simulator results are in the main table.

## Cost of reasoning at test time

| | Text generation per call | Action generation per call |
|---|---|---|
| with reasoning | 812 ms | 161 ms |
| without | 28 ms | 143 ms |

## Not done

| Item | Why |
|---|---|
| SmolVLM2 base (π1's "VLM base" comparison) | now fits locally with `--accum 8` (about 9.5 GB, about 33 h); not started, because the GPU lost CUDA after the PC's night suspend on 2026-12-18 |
| current-frame control (SaiVLA-JEPA) | not built |
| two-goal ViT with 3,000 extra steps (compute control for the seven-goal gain) | the encoder is pre-trained (`vit2x.pt`); the policy run was stopped at step 1,800 of 20,000 by the night suspend on 2026-12-18 |
| FAST tokenizer | recommended in [BORROW_OR_WRITE.md](BORROW_OR_WRITE.md), not swapped in |
| plan labels for recorded attempts | the training-side fix for plan skipping; not run |

The tables are reproduced with `python pi1_unit/results.py full_vit7_test full_vit7_test_noreason full_vit7_test_q0`, `python pi1_unit/results.py full_vit7_test full_vit7_novideo_test full_vit7_s1_test` and `python pi1_unit/results.py full_test_fp full_test_noreason full_test_q0_fp full_test_novideo full_vit7_test`. Videos (one per task, start 2) are in `artifacts/pi1_unit/rollouts/full_test_fp/` and `fp_dev/`; the seven-goal test recorded none.
