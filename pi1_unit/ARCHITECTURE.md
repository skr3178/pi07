# π1 architecture: the paper vs our unit version

Written 2026-12-17. Sources: the π1 paper (`../../pi1.pdf`) and `model.py`, `data.py`, `rollout.py` in this folder.
Part-by-part table: [MAPPING.md](MAPPING.md). Borrowed code and tests: [BORROW_OR_WRITE.md](BORROW_OR_WRITE.md).

## π1 (paper)

```
 INPUTS
 cameras (now) + 5 past frames at 1 Hz     task · text memory · metadata (incl. advantage q) · robot state
            │                                              │
            ▼                                              │
 ┌──────────────────────────────┐                          │
 │ ViT-g/16, from scratch       │  trained with 7 goals:   │
 │ variable image sizes (NaViT) │  captions, contrastive,  │
 └──────────────┬───────────────┘  actions, boxes/keypts,  │
                │                  depth, normals, segm.   │
                ▼                                          ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │ BACKBONE: Qwen3-8B (text-only start), mRoPE                         │
 │ writes: task reasoning / plan (every 1–2 s)                         │
 │         motion reasoning with pixel coordinates (about every 250 ms)│
 │         discrete action tokens                                      │
 └───────────────┬─────────────────────────────────┬───────────────────┘
                 │ per-layer keys/values           │ per-layer keys/values
                 │ ✂ no gradient back (KI)          │ ✂ no gradient back
                 ▼                                 ▼
 ┌───────────────────────────────────┐   ┌───────────────────────────────┐
 │ GENERATION EXPERT (flow matching) │   │ VALUE EXPERT                  │
 │  action chunk  ◄─── never sees ─┐ │   │ distributional V(s), Q(s,a)   │
 │  future video latents (Wan VAE) ┘ │   │ learned by TD                 │
 │  video sees actions; video is     │   │ → advantage quantile q ∈[0,1] │
 │  training only                    │   │   fed back as metadata        │
 │  one shared time projection +     │   └───────────────────────────────┘
 │  zero-init per-layer offsets      │
 └───────────────┬───────────────────┘
                 ▼
          robot actions
```

## Ours (unit version, 190.4M parameters)

```
 INPUTS
 main + wrist camera, 128 px               task · "finished" list · metadata (speed, "Advantage: p90")
 + 5 past main frames at 1 Hz (4 tokens each)              · robot state (8 numbers)
            │                                              │
            ▼                                              │
 ┌──────────────────────────────┐                          │
 │ ViT/16, 15.0M, from scratch  │  trained with 2 goals:   │
 │ fixed 128 px, 8 layers       │  actions (head), depth   │
 └──────────────┬───────────────┘  (Depth-Anything-V2 as  │
                │                   teacher) + LM losses   │
                ▼                                          ▼
 ┌─────────────────────────────────────────────────────────────────────┐
 │ BACKBONE: SmolLM2-135M-Instruct (text-only start), 1-D RoPE         │
 │ writes: plan (every 24 sim steps = 1.2 s)                           │
 │         motion: cm + gripper + target pixel, e.g. "left 3 cm,       │
 │         close gripper, to (64, 80)" (every 8 steps = 0.4 s)         │
 │         discrete action tokens: 4 DCT coefficients × 7 = 28 tokens  │
 └───────────────┬─────────────────────────────────┬───────────────────┘
                 │ per-layer keys/values           │ per-layer keys/values
                 │ ✂ detached (KI)                  │ ✂ detached
                 ▼                                 ▼
 ┌───────────────────────────────────┐   ┌───────────────────────────────┐
 │ GENERATION EXPERT, 29.5M, w 256   │   │ VALUE EXPERT, 10.3M, w 128    │
 │  action chunk, 16 steps ◄─ never ┐│   │ 51 bins, V and Q, TD          │
 │  future latents: FLUX.2 AE,      ┘│   │ gamma 0.995 (our guess)       │
 │  1 frame 16 steps ahead,          │   │ → q = where E[Q] falls in V's │
 │  2 cams × 64 tokens               │   │   distribution (our reading)  │
 │  video noise skewed high (guess)  │   └───────────────────────────────┘
 │  shared time proj + zero-init     │
 │  per-layer offsets                │
 └───────────────┬───────────────────┘
                 ▼
     actions, 10 flow steps, 8 executed
```

## Substitutions

| Piece | π1 | Ours | Why |
|---|---|---|---|
| Vision encoder | ViT-g/16 (~1B), from scratch | ViT/16, 15M, from scratch | same approach, fits one GPU |
| Vision training goals | 7 | 2 (actions, depth) | no internet image data on disk |
| Image size | variable (NaViT) | fixed 128 px | speed, memory |
| Language model | Qwen3-8B | SmolLM2-135M-Instruct | 60× smaller; both text-only to start |
| Positions | mRoPE | 1-D RoPE with offsets | simpler |
| Discrete action tokens | yes (tokenizer not detailed) | own DCT tokens; FAST measured 3× more accurate, swap recommended | |
| Video encoder | Wan VAE | FLUX.2 image autoencoder | already cached; one future frame only |
| Video length | multiple future frames | 1 frame | memory |
| Motion reasoning | pixel coordinates, ~250 ms | cm directions + gripper + target pixel of the gripper, 0.4 s | from simulator state and camera |
| Value / advantage | distributional V, Q by TD; continuous quantile | same idea; gamma, bins and quantile rule are our guesses | paper gives no numbers |
| Data | large multi-robot + web data | LIBERO-10 demos + our own recorded attempts | what we have |

Unchanged in mechanism: text-only language model start, from-scratch vision, KI gradient blocking, video seeing actions but not the reverse, video used only in training, value expert hidden from the advantage and reasoning text, visual memory of 5 past frames at 1 Hz.

SigLIP 2 and Qwen3-VL's encoder are π1's comparison points, not parts of π1; a SigLIP 2 run is a possible later comparison.
