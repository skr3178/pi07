# π1 unit: gates for each subunit, then the assembled test

Written 2026-12-17, **before** any gate ran. Pass marks are not changed after results come in. Script: `gates.py`. Results: `artifacts/pi1_unit/gates/*.json`.

Code-correctness checks (`tests.py`, `parity.py`, dry run) come first and already pass; see [BORROW_OR_WRITE.md](BORROW_OR_WRITE.md). The gates below ask a different question: **does each subunit learn its job on data it has not seen?**

All gates use the 20 held-out validation demonstrations (2 per task, every 6th frame, 876 frames in all). The 30 test demonstrations and the 280 test simulator starts are kept for the assembled test. Action error = mean squared error over the first 8 steps of the chunk, in action standard deviations (the same measure `train.py` reports).

**Blocking** gates must pass before the assembled test. **Informative** gates are reported but do not block.

## Order

```
 G1 action tokens ──► G2 vision encoder alone ──► run r1 (backbone + action expert)  ──► G3 G4 G5 G8
     (no training)        (3,000 steps)              train.py --off video,value          │
                                                     6,000 steps                         ▼
                                                  run r2 (+ video)                    ──► G6
                                                     train.py --off value, 6,000 steps   │
                                                                                         ▼
                                       record attempts with r2 on collect (starts 30–44)
                                       and valuecheck (starts 45–49), add targets
                                                                                         ▼
                                                  run r3 (+ value, on the recordings) ──► G7
                                                                                         ▼
                                                                   ASSEMBLED TEST
```

## Subunit gates

| Gate | Subunit | Question | Pass mark | Baseline it must beat | Type |
|---|---|---|---|---|---|
| G1 | Action tokens | Do 28 tokens keep the action chunk? | error ≤ 0.01 and gripper direction ≥ 99% | – | blocking |
| G2a | Vision encoder | Does it see depth? | depth loss ≤ 0.5 × predicting zero | predicting zero | blocking |
| G2b | Vision encoder | Do its features carry action information? | action error < blind model | MLP on robot state + task id, no images | blocking |
| G2c | Vision encoder | How does it compare with a strong pretrained encoder? | ≤ 1.1 × frozen DINOv2-small probe | DINOv2-small, same head and steps | informative |
| G3 | Backbone (SmolLM2) | Has it learned actions as tokens? | teacher-forced decoded error < blind model | G2's blind model | blocking |
| G4 | Backbone, task reasoning | Does it write the right plan? | exact match ≥ 0.8 **and** > baseline | most common next subtask given task and the finished list | blocking |
| G4 | Backbone, motion reasoning | Right gripper command? | ≥ 0.9 | – | blocking |
| G4 | Backbone, motion reasoning | Right target pixel? | error < baseline | "the gripper stays where it is" | blocking |
| G5 | Action expert (flow) | Are its actions good, using its own generated text? | **revised:** zero-noise flow error < tokens decoded from their own earlier tokens (both after generated text), and < blind model | free-running tokens, G2 blind model | blocking |
| G6 | Video branch | Does it predict the future frame? | latent error < copying the current frame | current frame | blocking |
| G6 | Video branch | Does video training hurt actions? | r2 action error ≤ r1 + 0.01 | r1 | blocking |
| G7 | Value expert | Does V tell success from failure? | AUC ≥ 0.75 on held-out recorded episodes | chance = 0.5 | blocking |
| G7 | Value expert | Does V rise as a successful episode progresses? | last fifth − first fifth > 0 | – | blocking |
| G8 | Visual memory | Is it used? | plan accuracy drops when past frames are replaced by the current frame | – | informative |

Notes:
- G3 is teacher-forced (it sees the true earlier tokens), so it flatters the tokens. G5 must still beat it.
- G8 is informative because LIBERO plans may be readable from the current image plus the finished list; a fail then means "memory not needed here", not a bug.
- G7 needs failures. Simulator starts 30–49 were all for collection; they are now split: 30–44 for training data, 45–49 held out for G7 (`rollout.py --split valuecheck`).

## Changes after results

**G5, 2026-12-17, approved by the user.** The original G5 failed on run r1: one random flow sample scored 0.536, against 0.274 for the teacher-forced tokens of G3. A diagnosis on the same 876 frames with the true text showed the comparison was unequal:

| Read-out from r1 (true text) | Error |
|---|---|
| tokens, teacher-forced (G3's measure) | 0.274 |
| tokens, each from the model's own earlier tokens | 0.324 |
| flow, one random sample | 0.433 |
| flow, mean of 8 samples | 0.285 |
| flow, started from zero noise | 0.275 |
| half the squared gap between two flow samples (random spread) | 0.166 |

Teacher forcing flatters the tokens, and one random sample adds the sampling spread. The revised G5 compares like with like (zero-noise flow vs free-running tokens, both after the model's own text). The original measure stays in the results as an informative line. G6's "video does not hurt actions" now uses the same zero-noise measure. Pass marks of all other gates are unchanged.

**Prompt for the full model's offline gates, 2026-12-18, approved by the user the same day.** The gates prompted every run with no metadata. That is right for r1/r2, which have no value expert. The full model, though, is deployed with `Advantage: p90` and `Speed: fast` in its prompt, and saw a prompt with no metadata in only about 15% of training. On that prompt, two G4 checks failed:

| Full model, 876 held-out frames | no metadata (as r1/r2) | deployment prompt (p90, fast) | mark |
|---|---|---|---|
| G3 tokens, teacher-forced | 0.3065 | 0.3164 | < 0.6257 |
| G4 plan exact match | **0.798 (fail)** | 0.979 | ≥ 0.8 and > 0.918 |
| G4 gripper command | **0.836 (fail)** | 0.911 | ≥ 0.9 |
| G4 target pixel error | 12.5 | 4.58 | < 14.04 |
| G5 zero-noise flow | 0.3736 | 0.3801 | < free tokens and < 0.6257 |
| G6 video latents | 0.5581 | 0.5532 | < 0.6977 |
| G6 video does not hurt actions | 0.3736 | 0.3801 | ≤ 0.3852 |

The chain now gates the full model with the deployment prompt (`gates.py R --q 90 --speed fast`, file `R_full_deploy.json`). The pass marks are unchanged. Both results are kept, and the no-metadata failure is a real finding: without its metadata line the full model writes worse plans. Approved by the user on 2026-12-18.

## If a gate fails

Stop, find the cause, fix it, and re-run **that gate and every later one**. Report the failed attempt too. A blocking fail that cannot be fixed means the assembled model is built without that subunit, and the write-up says so.

## Assembled test

Only after every blocking gate passes.

1. **Full model**, all parts on, trained 20,000 steps on demonstrations + recorded attempts (local GPU: about 2.1 h at batch 32; or a Hugging Face GPU).
2. **Offline check:** action error and plan accuracy no worse than r1/r2 by more than 0.01 / 0.05.
3. **Simulator, development:** 20 episodes (starts 0–1), to catch failures before the expensive test.
4. **Simulator, final test:** 280 episodes (starts 2–29, 10 tasks). Success rate and task progress.
5. **π1's ablations** on the same 280 starts:

| Arm | How | Needs training? |
|---|---|---|
| full | – | yes (step 1) |
| no video | `train.py --off video` | yes |
| no reasoning | `rollout.py --reason 0` | no |
| no advantage | `rollout.py --q 0` | no |
| current frame instead of future (control, from SaiVLA-JEPA) | not built yet | yes |

280 episodes detect differences of about 12 points; smaller ones are reported as "no detectable difference".
