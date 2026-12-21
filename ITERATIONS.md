# Breaking the V10 plateau on an RTX 4060

[Predeclared screens](PLATEAU.md) · [V3–V18 history](EXPERIMENTS.md)

The target is eight 125 ms forecasts from observed latents and chronological controls. No spatial warp, flow, grid sampling or external renderer is used by the new predictors. The decoded target is the frozen VAE's reconstruction. Error is mean absolute difference in 0–255 RGB units. Alignment is cosine similarity of horizontal and vertical gradients. Edges are the ratio of mean absolute gradients across the clip. Motion is signed similarity of pooled changes including the transition from the last observation. Higher is better for the last three.

## V19 · Where does information disappear?

All four readouts fit the 32 training windows. Their final latent errors were 0.066, 0.055, 0.035 and 0.143 against 0.285 for frozen reconstruction and 0.449 for frozen forecasting. Each fresh head then trained for 2,000 updates on the same 4,096 balanced training windows, 32 frames per update. Each had 720,528 parameters with identical initialization and a common 96-channel input. Codes were multiplied by four and the 80-channel continuous input was zero-padded. This matches nominal parameter count, although the padded channels never carry signal.

| Readout | Sees target | Clip MAE ↓ | Clip alignment ↑ | 1 s MAE ↓ | Edges ↑ |
|---|---|---:|---:|---:|---:|
| Frozen posterior | Yes | 15.24 | .138 | 15.45 | 54.1% |
| A hard posterior | Yes | 14.05 | .141 | 14.27 | 64.3% |
| B posterior probabilities | Yes | 12.29 | .179 | 12.40 | 73.9% |
| C continuous encoder | Yes | 5.43 | .679 | 5.41 | 95.3% |
| Frozen forecast | No | 25.03 | .062 | 30.87 | 42.2% |
| D forecast readout | No | 25.30 | .060 | 30.74 | 34.2% |

C reduced reconstruction error 61% relative to A. B also cleared the 10% relative gain criterion. D lost detail while barely changing endpoint error. Continuous observation features retain structure that the hard posterior discards. Recovering structure from a seen image and forecasting that structure are separate problems. This motivated replacing both the transition and decoder.

## V20 · Learn continuous dynamics

Four observed latents initialize a 16×28 state with 32 appearance and 64 memory channels per site. Each step uses the preceding prediction, a gated convolutional update, action conditioning and 8×14 global attention. A shared readout emits a complete latent. Both variants reconstruct the last observation during training. The teacher variant also compares predicted appearance at steps 2, 4 and 8 to detached encodings of those targets. No future image enters the rollout. The model is deterministic and borrows the training distinction between observed and imagined states from Dreamer. It does not implement a stochastic Dreamer agent.

Both variants have 896,764 parameters, train from scratch with batch four, seed 20 and the same 32,768-window balanced training pool, and use EMA weights for evaluation. Graph capture and bfloat16 kept peak training reservation near 1.53 GiB. The 25k run took 288 seconds in the training loop including latent diagnostics, excluding startup, cache assembly and decoded evaluation.

| Model | 1 s MAE ↓ | Long travel ↓ | 1 s alignment ↑ | Edges ↑ | Motion ↑ | Mean frame change |
|---|---:|---:|---:|---:|---:|---:|
| Last observation | 32.64 | 43.95 | .129 | 96.7% | .000 | 0 |
| V10 coarse | 30.87 | 37.45 | .048 | 42.2% | .073 | 2.02 |
| V15 coarse | 30.06 | 37.52 | .086 | 43.5% | .079 | 2.62 |
| V10 final, sampling seed 17 | 27.37 | 34.76 | .119 | 70.3% | .099 | 7.53 |
| V20 teacher 5k | 28.47 | 35.64 | .115 | 49.3% | .085 | 2.48 |
| V20 direct 5k | 28.43 | 35.73 | .116 | 50.2% | .097 | 2.63 |
| V20 direct 25k | **26.34** | **33.10** | **.135** | 50.7% | .181 | 3.66 |

Both 5k candidates cleared the coarse screen. Direct had lower endpoint error, stronger signed motion and simpler training. Only direct advanced. The 25k model also improved endpoint error against raw RGB to 27.03 from seed 17's 28.09. Its correctly timed signed motion (.181) beat a one-step temporal shift (.054). The existing turn reader recovered 37/82 recorded large turns and 30/82 both ways, up from 21/82 and 3/82 at 5k. It reads 76/82 from real targets. The low motion magnitude and turn response remain major limitations.

Against the earlier **two-seed** V10 mean of 27.49, direct won 41/64 windows. The endpoint difference was −1.14 (−4.16%), median −1.31, with a 95% round bootstrap interval of [−2.29, +0.15]. On long travel (at least 100 units), it won 21/30 with a difference of −1.64 (−4.73%), interval [−4.29, +0.99]. Both intervals include zero. The worst decile averaged 64.74 for direct. The bootstrap resamples nine rounds within one validation match, averaging sampling seeds within each window.

### Drift

For the same 60 validation endpoints with four seconds of valid preceding controls, restart four real context frames at each lead time and forecast continuously from there. The one-step row uses real history immediately before the target. The 2 s and 4 s forecasts extrapolate beyond training. Here edges are at the endpoint only.

| Lead | V20 MAE ↓ | Repeat ↓ | Alignment ↑ | Edges ↑ |
|---|---:|---:|---:|---:|
| 125 ms | 14.77 | 15.22 | .307 | 66.3% |
| 1 s | 25.57 | 31.44 | .143 | 43.1% |
| 2 s | 30.00 | 34.91 | .104 | 37.3% |
| 4 s | 34.04 | 42.10 | .061 | 31.9% |

The model improves on repetition as the horizon grows but loses both detail and placement. Any renderer has to handle the state's own errors.

## V21 · Does subframe timing matter?

Three new 909,436-parameter models used identical initial outputs and the same 5k sample sequence. All kept the original aggregate controls and received a zero-initialized extra projection. Aggregate repeated the movement flags and evenly divided camera deltas. Summary used first, mean, last and aggregate flags plus first, mean, last and mean absolute camera deltas. Ordered preserved all four 32 Hz samples per transition. All predicted at 8 Hz. Raw button and angle aggregation were checked against cached labels. Reversal negated both total yaw and all four substeps.

| Arm | 1 s MAE ↓ | Long travel ↓ | Changed ↓ | Stable ↓ | Ambiguous ↓ | Both turn signs ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Aggregate | 28.14 | 35.16 | 21.60 | 21.56 | 21.05 | 12/82 |
| Summary | 28.28 | 35.64 | 21.55 | 21.62 | 20.56 | 8/82 |
| Ordered | 28.08 | 35.14 | 21.55 | 21.52 | 20.89 | 9/82 |

Changed covers 185 intervals in 57 windows with nonconstant movement inputs. Stable covers 327 intervals. Ambiguous is a subset of 29 intervals in 21 windows where the OR combination never occurred. These are errors of the corresponding predicted frames within continuous rollouts. Timing improved error by just 0.22% for ordered and 0.25% for summary on changed intervals. Neither met 5%, and turn reversal got worse. Keep V20's simpler control path. This screen does not isolate angular timing from movement timing or rule out benefits for rare camera transitions.

## V22 and V23 · Can a renderer recover detail without flicker?

V22 froze V20 direct at 25k and regenerated its open-loop appearance states and latents online from training windows. Each new 416,900-parameter readout saw the current state, predicted latent, preceding prediction (last observation at step one), last observed latent and per-step control embedding. The deterministic readout learned a residual with L1 and pooled L1. The diffusion readout learned a noise-conditioned residual with EDM preconditioning and eight Euler sampling steps. Both trained for 5k updates on identical windows. The deterministic arm receives zeros on the noise channels. No sampled frame is fed back into the V20 state.

V23 tested the hypothesis that independently denoising frames explains excess temporal change. Both arms use one noise level per clip during training with independent per-frame noise, and add four learned 1×1 projections to the decoder. Local reads the same frame. Temporal takes the preceding frame's hidden features at each block, using its own features at the boundary. Both start with zero projection weights, have 433,284 parameters and trained for 5k steps. This is a causal temporal connection at fixed sites. Neither renderer uses warped features.

| Model | 1 s MAE ↓ | Long travel ↓ | 1 s alignment ↑ | Edges ↑ | Motion ↑ | LPIPS ↓ | Static excess ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| V10 final | 27.49 | 34.75 | .120 | 70.5% | .097 | **.270** | 4.35 |
| V20 direct | **26.34** | **33.10** | **.135** | 50.7% | .181 | .380 | 1.36 |
| V22 deterministic | 26.61 | 33.31 | .127 | 45.2% | .182 | .419 | 1.33 |
| V22 diffusion 65% | 27.16 | 34.09 | .109 | 58.8% | .135 | .323 | 7.20 |
| V22 diffusion full | 29.80 | 37.65 | .088 | 83.0% | .094 | .285 | 13.71 |
| V23 local | 29.81 | 37.67 | .086 | 82.3% | .097 | .286 | 13.83 |
| V23 temporal | 29.37 | 37.05 | .088 | 81.9% | .113 | .291 | 10.80 |

These are the historical 64 validation windows. Stochastic pixel metrics average seeds 17 and 42. LPIPS uses lpips 0.1.4, calibration v0.1 and SqueezeNet 1.1 on decoded 224×128 RGB scaled to [−1, 1]. Static excess averages the positive difference between generated and true frame-to-frame absolute RGB changes wherever the true mean channel change is below 3/255. Average over the seven within-forecast transitions per window, then across windows. The perceptual script regenerates both V10 and V22 with paired initial noise, so its per-window draws can differ from the V22 screen. All V20–V23 training runs used one initialization seed. Sampling seeds are repeated draws for the same scenes.

- V22 deterministic reduced edge strength further. Full diffusion restored texture while placing edges less accurately, and exceeded V10's endpoint error by 2.32 [0.97, 3.68]. The 65% blend kept only 29% of V20's gain over V10 and missed the edge and flicker thresholds. In the seed-17 reversal test, full and 65% got 55/82 large turns correct versus 37/82 for V20.
- V23 temporal reduced static excess by 21.9% against local and improved endpoint error by 0.44. It recovered 52/82 large turns versus 59/82 for local. It still had 2.48× V10's static excess and added 1.88 endpoint error [0.71, 3.09] versus V10. Stop this renderer series. No renderer passed the screen for a 25k continuation.
- V20 direct is the strongest **coarse predictor** in this series. V10 remains the selected visual model. V20 failed the 70% detail requirement, LPIPS, motion magnitude, and the margin over persistence in alignment. The new 512-window balanced panel was reserved before training with nonoverlapping targets within each POV and a four-frame guard around the old 64/256 panels and the fit audit. It remained unscored through V23. The V25 confirmation below used it once. No test windows were used. The project still lacks independent new matches, multiple training seeds, a separate action reader and blind human preference data for promotion.

### Next decision

Test a training-only layout objective on V20 before investing in another decoder. First check whether an isolated low-resolution target layout diagnostic improves long-travel error. Keep future labels out of deployed inference. If the diagnostic helps, compare an action-conditioned predicted layout against a parameter-matched RGB-only control. Require at least 5% lower long-travel error with predicted inputs and no loss of edge placement or signed motion. Reject the extra branch if only the diagnostic works. Another priority is additional independent matches to measure generalization.

## Reproduction

Use the existing CUDA environment, Tiny shards, prepared latent and RGB caches, V10/V15 checkpoints and prior plateau JSON. For the LPIPS comparison install the pinned package into the ignored data directory. The first metric call downloads the SqueezeNet weights there. Training commands assume fresh output names. Skip training if the checkpoints are already present. V21–V23 accept `--evaluate` to score existing runs.

```powershell
$py = ".\.vae-venv\Scripts\python.exe"
& $py -m pip install --no-deps --target data/metrics/site lpips==0.1.4
& $py screen.py
& $py train_v19.py
& $py train_v20.py
& $py evaluate_v20.py
& $py train_v20.py --arm direct --resume --steps 25000
& $py evaluate_v20.py
& $py horizons_v20.py
& $py experiment_v21.py
& $py experiment_v22.py
& $py perception.py
& $py experiment_v23.py
& $py compare_screens.py v20-20-25000-5000 direct
& $py compare_screens.py v23-20-5000 "temporal 17" "temporal 42"
& $py test_v20.py
& $py preview_iterations.py --index 5352 --seed 17
```

The last command draws 125, 250, 500 and 1,000 ms predictions for a historical validation index with new matched noise. Look in `data/audit/spatial-dreamer/` for grids, per-window metrics and learning curves. Checkpoints remain local under `data/checkpoints/`. The V20 trainer stores optimizer and sampler state for resume. V22/V23 checkpoints contain EMA weights for inference. All runs were serialized on one RTX 4060. Peak PyTorch training reservation across these screens was 1,656 MiB, excluding the desktop, driver and other processes.

## V24–V26 · Follow-up screens

These tests reuse the 25k V20 direct EMA and update the full predictor with a fresh optimizer for another 5k steps per arm. Each pair shares a seed, the same balanced pool, initialization and batch order. The seeds are 24, 25 and 26 respectively. These comparisons isolate the intervention within each pair. Cross-version comparisons also reflect training order. No V22 or V23 renderer participates.

### V24 · Global appearance and spatial layout

A diagnostic replaced a 4×7 average-pooled component of the forecast **after** rollout with part of the target. The global component contains four channel means. The spatial component subtracts those means. This tests access to a coarse latent map, which carries appearance information as well as geometry. It does not establish the value of depth labels.

| Access to future information | 1 s MAE ↓ | Long travel ↓ | 1 s alignment ↑ |
|---|---:|---:|---:|
| None, V20 | 26.34 | 33.10 | .135 |
| Four channel means | 21.31 | 25.63 | .133 |
| Centered 4×7 spatial map | 22.79 | 28.19 | .153 |
| Both | 16.31 | 18.52 | .151 |

The actual predictors only received observations and controls. Two 1,010,468-parameter branches predicted a 4×7 map inside each recurrent transition. A learned projection, initially zero, fed that map into the dynamics. Only the supervised arm added separate training losses on the predicted means and centered map. Both initially matched V20 exactly. Supervision increased long-travel error by 0.18 [−0.21, +0.59] against the same-size free branch. At one second the supervised model's output had mean-channel error .1080 and spatial error .1570 compared with V20's .1047 and .1566. Reject this branch. A correct coarse map is informative, but the auxiliary task did not make one predictable.

### V25 · Regional appearance

The original V4 used sparse, pointwise ResNet features to train a refiner. V25 instead trains the recurrent model itself. Once per update, decode one predicted latent and the corresponding target through the frozen VAE. Rotate the supervised horizon from 1 through 8. Sort activations separately per channel and quadrant at two scales of a frozen ResNet-18. This measures a difference in local feature distributions while tolerating small displacements. The latent forecast loss still anchors position. Evaluate separately with SqueezeNet LPIPS. Compare to the unchanged V20 objective for equal additional updates. Seek at least 5% lower LPIPS with no more than 1% extra endpoint error and no more than .01 lower alignment.

### V26 · Memory during turns

V20's MAE on long travel without large turns was 30.22 against V10's 33.09. On the 18 large-turn windows V20 was essentially tied at 36.47 versus 36.49. Test whether absolute camera changes and an enduring observation help. At every step, condition attention queries on current and cumulative camera changes. The control builds its keys and values from the current recurrent appearance. The challenger uses the last real observation's encoded appearance throughout. All features and tokens have fixed spatial indices. There is no coordinate transformation. This matches the information available at step one and isolates the memory source thereafter.

Require at least 5% lower endpoint error on the 18 windows with cumulative yaw excursions of at least 30°, a gain of at least five percentage points for both-direction sign recovery on the 82 large single-step turns, and at most 1% extra endpoint error on the 46 remaining windows. All comparisons are paired against the evolving-memory arm. This is an exploratory screen on one match.

### Locked V25 check

V25 cleared its paired screening rule. The distribution variant reached 26.00 endpoint error against 26.19 plain and .268 clip LPIPS against .382. Confirm that exact checkpoint on the previously reserved 512 windows. Compare V10 at strength .75 with sampling seeds 17 and 42, V20 direct, V25 plain and V25 distribution. Do not choose strength, checkpoint or hyperparameters on this panel. Evaluate **only the one-second endpoint**, using decoded MAE as primary and endpoint LPIPS, alignment and relative edge strength as secondary. Report paired round clusters, and treat this as a check within the same match. It cannot substitute for an independent test. The stress panel has 128 windows per group with turns taking precedence. Its long-travel stratum therefore excludes large turns.

### Follow-up results on the original 64

| Model | 1 s MAE ↓ | Long travel ↓ | 1 s alignment ↑ | Edges ↑ | LPIPS ↓ | Both turn signs ↑ |
|---|---:|---:|---:|---:|---:|---:|
| V20 direct | 26.34 | 33.10 | .135 | 50.7% | .380 | 30/82 |
| V24 free | 26.41 | 33.22 | .134 | 50.5% | .384 | 36/82 |
| V24 layout | 26.46 | 33.40 | .134 | 50.4% | .383 | 37/82 |
| V25 plain | 26.19 | 33.09 | .137 | 50.5% | .382 | 34/82 |
| V25 distribution | **26.00** | 33.29 | .133 | **67.4%** | **.268** | 29/82 |
| V26 evolving | 26.44 | 33.09 | .134 | 50.4% | .381 | 35/82 |
| V26 observed | 26.57 | 33.30 | .135 | 50.5% | .382 | 34/82 |

V25 won 44 of the 64 endpoint comparisons against V10, a difference of −1.49 [−2.61, −0.35]. Against the stronger plain continuation the difference was −0.19 [−0.42, +0.03]. Most of the advantage over V10 comes from V20's dynamics. The added objective's largest contribution is perceptual quality. It improves feature statistics without needing an extra network at inference. Some large movements still produce repeated patterns, especially on walls. The feature objective trains on regional texture and can reward plausible features in the wrong location.

V26 failed its screen. On turns, observed memory raised error from 36.62 to 36.70 and recovered one fewer paired reversal. On other windows it raised error from 22.46 to 22.60. The intervention did not establish that access to the latest observed features is what was missing.

### Reserved 512-window results

| Model | Short MAE | Medium MAE | Long MAE | Turn MAE | Balanced MAE ↓ | Endpoint LPIPS ↓ | Alignment ↑ | Endpoint edges ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V10 | 12.88 | 23.32 | 30.95 | 34.51 | 25.42 | **.3181** | .122 | **65.3%** |
| V20 | 12.85 | 22.65 | 28.42 | 31.92 | 23.96 | .4503 | .138 | 43.6% |
| V25 plain | 12.66 | 22.30 | 28.13 | 32.06 | 23.79 | .4498 | **.139** | 43.7% |
| V25 distribution | 12.55 | 22.02 | 27.84 | 32.07 | **23.62** | .3334 | .134 | 56.8% |

The confirmation run checked the locked sample IDs, ticks and disjoint target intervals within each POV. The panel is now scored. Endpoint LPIPS and edges here cover only the final frame. The preceding table averages those metrics across eight frames.

- Against V10, V25 distribution won MAE on 338/512 windows. The mean difference was −1.80 [−2.16, −1.49], a 7.1% reduction. Endpoint LPIPS was **worse** by .0152 [.0113, .0197]. V25 won LPIPS on only 142 windows.
- Against V25 plain, distribution won MAE on 299/512. The difference was −0.168 [−0.272, −0.063]. Its LPIPS gain was much larger, −.1165 [−.1281, −.1069], about 25.9% better, winning 498/512. Turn MAE was effectively unchanged.
- This is one validation match, nine rounds and one training seed per comparison. Intervals resample rounds within this match. The result supports V25 as a compact accuracy candidate. Keep V10 as the visual default. V25 missed the visual quality and movement requirements. Before promotion, check new match coverage and reproduce across training seeds. Use an independent action reader and review matched clips for repeated textures and motion errors. Do not tune on this 512-window panel.

### Run the follow-ups

Use the environment above. V25 uses the same frozen ResNet-18 weights as V4 during training. All V24–V26 models are initialized from the 25k V20 direct checkpoint. New checkpoints include its SHA-256 digest. V25's extra training objective costs 372 seconds per 5k updates versus 57 seconds plain. Peak PyTorch training reservation was 2,646 MiB. The deployed V25 model still has 896,764 parameters. It uses no image warp, no renderer or ResNet at inference and no future observation.

```powershell
& $py layout_diagnostic.py
& $py experiment_v24.py
& $py experiment_v25.py
& $py experiment_v26.py
& $py compare_screens.py v25-25-5000 distribution --baseline plain
& $py confirm_v25.py
& $py verify_iterations.py
& $py preview_iterations.py --v25 --index 5352
```

For trained checkpoints add `--evaluate` to each experiment command to avoid retraining. The V25 comparison uses `data/checkpoints/video-v25-distribution-25.pt` with the EMA weights. The preview goes to `data/audit/spatial-dreamer/v25-rollout-5352-17.png`. Checkpoint files, local LPIPS dependencies and images are excluded from Git.
