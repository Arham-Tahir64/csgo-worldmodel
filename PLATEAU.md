# Why the world model plateaued

**Decision, December 13, 2026.** Keep V10 as the reference. Stop adding modules to its output. Spend the next training budget testing whether a compact, directly supervised spatial predictor can replace the current coarse Dreamer readout and the chain of corrections. Keep the no-warp constraint and the RTX 4060.

The strongest evidence is a failure to preserve and update **where things are**. V10 can lower average color error while placing edges less accurately than repeating the last frame. The coarse branch loses substantial information even with access to the current observation. During open-loop prediction it loses more. Legacy filtering then removes much of the benefit of a better prediction. The individual causes are not additive, and no single intervention establishes a unique explanation.

Read the [experiment plan](#experiment-plan) for the next runs, [full historical tables](EXPERIMENTS.md) for V3–V18 and [research notes](RESEARCH.md) for the earlier decoder review.

| Decision | Decisive measurement | Next action |
|---|---|---|
| Test what the recurrent state retains first | Coarse reconstruction retains just 55% of edge strength at the last frame, even with the target available | Compare a new readout, soft state and pre-compression features |
| Train a direct spatial challenger | By 1 s the coarse predictor scores 30.87 MAE vs 21.13 given the real preceding frames | Separate predictive uncertainty and state drift with short controlled rollouts |
| Deprioritize isolated trajectory improvements | True XYZ lowered final long-travel MAE by just 0.09 | Test action timing and how motion changes the spatial state |
| Require evidence outside the current panel | All six round-resampled ranges include zero | Freeze criteria, collect new matches and use independent training seeds |

## Evidence from new measurements

All new probes used local checkpoints with weights frozen. The main panel uses the existing 64 fixed validation windows from one match and diffusion seeds 17 and 42 at strength 0.75. Seeds are averaged within a window. Errors are mean absolute errors on a 0–255 scale against VAE-decoded targets unless stated otherwise. One second is prediction eight. The two V10 runs reproduced the saved means of 20.869748 and 20.977442. No new test-split evaluation or training was performed.

### 1. The coarse path loses detail even with the correct observation

I separated three routes through the **same** spatial state model and decoder embedded in V10. All codes use their most probable categories. The last two routes deliberately use real future data to localize losses and must never count as forecasts.

| What the coarse model gets | 125 ms MAE | 1 s MAE | 1 s edge strength | 1 s edge alignment |
|---|---:|---:|---:|---:|
| Initial context and recorded controls only | 18.59 | 30.87 | 38.9% | 0.048 |
| Prior with the real preceding frames at each step | 18.59 | 21.13 | 48.2% | 0.083 |
| Posterior also sees the frame being reconstructed | 15.07 | 15.45 | 55.1% | 0.138 |

**Implications.** Even after seeing the target, the coarse state plus readout retains only about half of target gradient magnitude. Giving the predictor real preceding observations substantially reduces late error. That 9.74-pixel gap includes newly available information about the world as well as accumulated model error. Calling all of it exposure bias would overstate the evidence. Likewise, this experiment alone cannot distinguish insufficient decoder capacity from insufficient state information. The first proposed experiment separates them.

The four 16-way posterior groups use the equivalent of 5.9, 6.6, 5.9 and 5.7 categories by empirical mode entropy. The one-step prior uses 4.1, 4.0, 2.0 and 3.4. Its mode agrees with the posterior 25.5% of the time across sites and groups. This suggests checking whether hard decisions discard useful uncertainty. It does **not** demonstrate total codebook collapse, since the deterministic state also carries information and these measurements concern modes.

The outer VAE matters less for the large one-second gap. Re-encoding and decoding the actual recorded targets costs 6.27 pixels on average against the resized RGB and retains about 87% of gradient magnitude. V10 costs 21.87 pixels against that RGB and 20.92 against the decoded reference. These MAEs are not additive. Fine-tuning the outer VAE alone is a weak first investment.

### 2. Color accuracy and visual structure disagree

| V10 horizon | V10 MAE | Repeat-last MAE | V10 edge ratio | V10 alignment | Repeat-last alignment | Difference between V10 seeds |
|---|---:|---:|---:|---:|---:|---:|
| 125 ms | 13.30 | 13.77 | 85.4% | 0.269 | 0.286 | 5.16 |
| 250 ms | 16.19 | 17.61 | 74.3% | 0.203 | 0.215 | 6.14 |
| 500 ms | 20.38 | 23.66 | 69.6% | 0.132 | 0.145 | 8.05 |
| 1 s | 27.49 | 32.64 | 64.3% | 0.120 | 0.129 | 9.25 |

Repeating the last decoded frame has **higher mean gradient cosine at all eight horizons**. At one second it wins on pixel error in 19 out of 64 cases, including eight of ten short-travel windows. On long travel V10 clearly helps color prediction (34.75 vs 43.95), yet edge alignment is only 0.018 versus 0.032 for persistence. Cosine is sensitive to even small misplacements. A frozen frame can preserve stationary texture while getting motion wrong. Use the two measures together with low-resolution layout, temporal and action-response tests.

The difference between seeds is the mean absolute difference of two generated frames, not the standard error of MAE. It reaches 12.71 pixels for large turns at one second. The target has only one realized future. Pixel losses reward conditional averages, and sample diversity is only valuable when it represents plausible alternatives. Keep matched noise and measure both accuracy and diversity.

### 3. Controls matter, but more precise XYZ alone has little leverage

| Intervention on V10 | All 1 s | Long travel 1 s | Large turn 1 s | Mean change | Signed similarity |
|---|---:|---:|---:|---:|---:|
| Recorded inputs | 27.485 | 34.748 | 36.491 | 7.57 | 0.0967 |
| Zero seven future movement buttons | 28.341 | 36.860 | 37.080 | 6.28 | 0.0751 |
| Zero future yaw and pitch | 28.247 | 35.929 | 38.570 | 4.25 | 0.0403 |
| Use at most eight preceding frames | 27.315 | 34.582 | 36.461 | 7.58 | 0.0978 |
| Supply actual future displacement to both movement heads, diagnostic only | 27.387 | 34.661 | 36.503 | 7.63 | 0.0971 |

Long travel means at least 100 game units net displacement (30 windows). Large turn means at least 30 degrees of peak cumulative yaw (18 windows). The groups overlap. The normal sampling path receives no future pose. The diagnostic replaces both velocity outputs, leaving hidden features and all other controls intact. It changes predictions by only 1.16 pixels at one second on average. Removing movement controls changes them by 7.21 pixels. These interventions test input dependence, not physical correctness under unknown counterfactual targets.

On the 61 full-history windows, truncating the history from 16 to eight changes one-second error from 26.53 to 26.35. Longer history has not justified itself **in the present routing**. The main sampler already sees at most eight frames. This is not evidence against a learned persistent map or a different memory design.

### 4. Data quantity has been overstated

- The Tiny cache has three training matches on one map. Its 287,980 frames at 8 fps represent about 10 aggregate POV-hours, with multiple views of the same rounds. There are 270,684 eligible 16+8 windows. The validation panel is 59 POV clips across just nine rounds. The previous test match has been consulted repeatedly.
- V13's 32,768 windows contain 173,226 unique target frames, compared with 58,983 in the early 8,192-window cache. The increase is 2.94× by this count. **83.6%** of the larger cache windows share at least one target frame with another selected window in the same POV. The later 8,192 V15 pairs cover 58,934 target frames and one cached noise draw per window. Replaying these pairs does not generate new trajectories.
- The saved training audit found zero yaw MAE at the chosen label offset, versus about 0.55° at either neighboring offset. The aggregated yaw and pitch changes agree with recorded state differences. This checks labels against state, not visual latency. A recurring one-frame timing error is not the leading hypothesis.
- [The importer](prepare_data.py) reduces four 32 Hz samples to one 8 Hz action. Across 282,784 valid training edges, the first seven movement bits changed within 104,450 intervals (36.9%). On 12,354 (4.37%), the OR-combined pattern did not occur at any sampled instant. On 27,399 (9.69%), opposing directional bits co-occurred in the merged record. Those may be legitimate overlaps. The missing duration and order are the issue.
- Camera zoom changes occur on 952 training edges and in only two of the 64 validation windows. The larger V13 failure, window 15521, is one. As a sensitivity check, excluding both would change V16's one-second difference from +0.343 to −0.112. **Keep both in the score.** Report a dedicated slice and use more examples before claiming a solution. Raw state is available for training labels, not as required deployment input.

### 5. Simple memorization does not explain the whole plateau

A separate check used 1,024 full-history windows per cohort, equally divided between three travel bins and turns. Uncached training windows had no target overlap with the V13 cache in the same POV. They can still share history and may have been used to train upstream models. The validation cohort is another sample from the same validation match.

| Coarse latent MAE | Frozen V10 base | V15 | Reduction |
|---|---:|---:|---:|
| In training cache | 0.4530 | 0.4022 | 0.0507 |
| Other training windows | 0.4604 | 0.4118 | 0.0486 |
| Validation | 0.4613 | 0.4108 | 0.0506 |

V15's coarse gain transfers across these samples. Most of the validation gain is on short travel (0.3505 → 0.2441), compared with 0.4994 → 0.4729 for non-turning long travel. On the original 64-window panel, [stage measurements](EXPERIMENTS.md#where-the-gains-disappeared) show a 1.50-pixel V15 advantage before diffusion, 0.66 after diffusion, 0.20 after spatial filtering and a 0.04 disadvantage at the end. The downstream stages were trained for different input distributions. Removing them blindly also failed in V18. Compare new candidates at the earliest stage where the intended effect should appear.

### 6. We cannot rank small improvements reliably

These are candidate minus V10 one-second MAE differences. Negative favors the candidate. The descriptive 95% intervals resample nine whole validation rounds with replacement 20,000 times after averaging the two seeds per window. They reflect within-match sensitivity only. They omit training-seed uncertainty, other matches and repeated selection.

| Model | Mean Δ | Median Δ | Round bootstrap interval |
|---|---:|---:|---:|
| V13 | +0.702 | −0.084 | [−0.172, +1.744] |
| V14 | +0.090 | −0.093 | [−0.296, +0.451] |
| V15 | +0.027 | −0.074 | [−0.137, +0.219] |
| V16 | +0.343 | −0.192 | [−0.349, +1.083] |
| V17 | −0.162 | −0.091 | [−0.468, +0.097] |
| V18 | +0.141 | +0.184 | [−0.347, +0.586] |

All six ranges include zero. V17's mean remains favorable when any single round is removed, but motion falls from 7.57 to 6.80 versus a recorded 14.97 and relative edges fall from 70.5% to 67.1%. A static output scores 14.97 on the legacy frame-change error by definition, better than V10's 17.18. This metric alone rewards inactivity. The turn probe also helped train V3, so it is not an independent evaluator. The separate 256-window turn panel uses individual transitions, unlike the 64-window cumulative-turn slice.

## Architecture and training review

### Where capacity and gradients go

1. [SpatialDreamer](spatial_dreamer.py) reduces a 224×128 observation to the VAE's 4×16×28 latent, then maintains a 32-channel deterministic state and four 16-way codes per 8×14 site. A local convolutional recurrence receives a spatially broadcast action. During imagination it commits to the modal categories. Large viewpoint changes must be inferred by this recurrence or recovered by the downstream adapter. The presence of global attention later does not ensure that the recurrent state retains geometry.
2. [VideoModel](video_model.py) adds an image residual denoiser and a four-block, width-384 causal video adapter with spatial attention, per-site temporal attention and observation memory. [V3](video_v3.py) adjusted the adapter and a subset of recurrent weights, while keeping the visual encoder, posterior and decoder frozen. Its [training loop](train_video.py) samples half a batch from turns and half unrestricted, so actual turn exposure exceeds 50%. It optimizes denoising, differences, a probe loss and paired yaw ranking. That is different from directly fitting full sampled trajectories.
3. In the evaluated V15 model, the original world model has 198,808 parameters, the video adapter 12,280,200 and the full model 14,352,164 excluding the external VAE. **85.6% of parameters are in the adapter.** V15 trained 202,224 new parameters, about 1.4% of the deployed stack. V13–V16 did not jointly retrain the original Dreamer transition, posterior, adapter and decoder. Training six variants for 150,000 aggregate steps does not give any single end-to-end model 150,000 updates.
4. [V10's sampler](video_v8.py) and [V13–V16](video_v13.py) change the coarse image but keep the original 96-channel state in both denoisers. This may present conflicting conditioning. The [frozen 20% state blend](audit_state.py) shifted mean error by only +0.0002, so a hand-designed state interpolation is not a fix. A consistent state and decoder trained together is a materially different test.
5. [The mixers](video_v5.py) impose same-location temporal reuse and hard-coded reductions with speed and turn. They are good at reducing local noise but can preserve stale appearances. In [V14](video_v13.py) the correction weight at 100 units of predicted displacement is about 0.24 and at 200 units about 0.073. V15 suppresses the low-frequency component even more aggressively. The learned correction has the least influence in hard motion regimes by design.
6. [V16 training](train_v13.py) backpropagated through a single high-noise estimate on one update in eight. Sampling still involves eight steps plus two filters. V17 and V18 used fixed V15 sources at one strength. The model can optimize a proxy without controlling the output that matters. The fixed caches make matched tests cheap, but they restrict both upstream gradients and the variety of upstream errors.
7. One training-loop edge case is worth fixing before reusing V3 with a single-item batch. [The sampler](train_video.py) selects `batch_size // 2` turn examples, while [the contrast loss](video_v3.py) always takes at least one. At batch size one, that example is unrestricted. This does not explain the batch-four results.

### What previous runs established

| Experiments | Evidence | Consequence |
|---|---|---|
| Spatial reconstruction, rollout and detail | The archived 11k control scored 44.30 at 1 s. Rollout training reached 31.15 with 28.5% edges. Contrast brought it to 30.49 and 52.0%. | Explicit forecasting helped. Reconstruction-only training and extra contrast have already been tried. |
| V2–V3 | The archived V2 diagnostic had 42/82 large-turn sign hits and only 8/82 correct for both signs at 0.75. V3 later reached 79.9% and 64.0% across two seeds. | Preserve causal controls and matched reversals. These are different run summaries, not a pure single-factor attribution. |
| V4–V7 | V4 lowered change error while reducing turn sign to 29.3%. V5 recovered edges but increased motion error. V7 traded both off. | Low temporal error, edge energy and correct motion are separate objectives. |
| V8–V10 | V8 barely responded to zeroing XYZ. Explicitly weighting layout corrections in V9/V10 helped long travel. | An input being present does not mean it is used. Keep paired interventions. |
| V11–V12 | More change and apparent sharpness did not improve overall accuracy. V12 introduced grid artifacts. | Reject detail gains that do not improve alignment or perception. |
| V13–V16 | Coarse gains survived new samples but weakened after decoding, with large failures at rare state changes. | Test the observation bottleneck and train a matched decoder. Avoid another movement-gate sweep. |
| V17–V18 | V17 suppressed motion. V18 preserved 2×2 means, yet produced 55% edge strength and 73.8% turn sign. | Local high-frequency synthesis cannot repair a wrong scene. Retire both as default candidates. |

### Cost and efficiency

Warm V15 timings on this RTX 4060, batch four, eight output frames per window, 24 repetitions after three warm-ups, BF16 where the repository uses it, excluding disk and VAE decoding, were about **13 ms** to prepare the recurrent sampler, **77 ms** through diffusion and **78 ms** for the full latent forecast. Subtracting independently timed means gives an approximate 64 ms for sampling. These are batch timings, not interactive frame rates or training estimates.

- Keep the batched GPU cache, fused AdamW, BF16, EMA and CUDA graphs where the shape is fixed. Existing V16 resume checks matched eager weights. The main performance opportunity is eliminating unnecessary denoising passes during architecture screening.
- [V13 training](train_v13.py) draws CPU indices and copies them per update. It also runs a nonfinite gradient check every step. Profile synchronizations before changing them. Avoid optimizing a 90-second cache training run while ignoring the more expensive cache construction and evaluation.
- Measure total time from cache creation to decision. Cache only outputs from frozen components, with source hashes, data revision, context, seed, strength and schema version. Some current caches check weights and indices but do not verify all preprocessing or sampling settings. Stream full-data batches from CPU when gradients move upstream. Save intermediate evaluations, compute train/validation curves and compare equal examples **and** elapsed GPU time.
- Previous add-on training peaked at 3,138 MiB reserved. A trainable backbone retains different activations and optimizer states. Start at batch one or two with accumulation to four, record peak allocated and reserved memory after warm-up, and leave desktop headroom. Do not extrapolate full-model capacity from adapter memory.

## Research and design choices

The proposed small experiments adapt published ideas. None of the external scores is a performance target for this dataset.

| Evidence | Design consequence |
|---|---|
| [DreamerV3](https://arxiv.org/pdf/2301.04104) separates representation, prediction and dynamics losses. [PlaNet §4](https://proceedings.mlr.press/v97/hafner19a/hafner19a.pdf) explores multi-step latent supervision and reports that its final recurrent model did not require it. | Use a detached teacher and explicit state tests as an ablation. More multi-step loss on the current readout is not automatically useful. |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) investigates predictive representations and action-conditioned forecasting. [Compression Forcing](https://arxiv.org/abs/2611.04028), a November 2026 preprint, studies compressing history for predictive utility. | Test local continuous features and context utility before scaling history length. Perceptually invariant features alone cannot guarantee reconstructable fine detail. |
| [DIAMOND §6 and appendices](https://arxiv.org/pdf/2405.12399) studies frame conditioning and diffusion for games. Its CS:GO experiment used about 5M training frames and 381M parameters. [Vid2World](https://arxiv.org/abs/2505.14357) studies causalization and action guidance in pretrained video models. | Build a compact causal control baseline at native latent resolution. A full video foundation-model fine-tune is a poor first fit for this machine. |
| [Diffusion Forcing](https://arxiv.org/abs/2407.01392) trains with individual token noise levels. [GameNGen §5.2.2](https://arxiv.org/html/2408.14837v1) studies noise augmentation for repeated feedback. [Self Forcing](https://arxiv.org/abs/2506.08009) trains on self-generated contexts. | Use short feedback rollouts if a teacher-context gap survives the representation fix. The current fixed-context eight-frame sampler is not an autoregressive RGB loop. V18 detail noise was not a full implementation of these methods. |
| [Decoupling Appearance and Geometry](https://arxiv.org/abs/2610.20625) reports depth-first results on CS:GO Dust 2. [CS:WM](https://arxiv.org/abs/2612.08155) separates world state from observation rendering. Both are recent 2026 preprints with substantially different supervision. | Consider a predicted scene layout or depth bottleneck. Avoid requiring future geometry, other players' actions or engine state at inference. No frame reprojection is required. Test whether predicted geometry helps before scaling. |
| [LPIPS](https://arxiv.org/abs/1801.03924) studies perceptual similarity and [VBench](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Huang_VBench_Comprehensive_Benchmark_CVPR_2024_supplemental.pdf) separates motion and flicker. | Add a fixed perceptual metric and blind paired clips, retaining independent motion and static-region stability checks. Avoid one distribution score on 64 overlapping viewpoints. |

## Experiment plan

These are proposed engineering thresholds, not published standards or observed gains. Fix them before training. Keep the task as action-conditioned forecasting from past images and controls only, at 8 fps, without warping, flow resampling or recorded future poses. The competing models may use supervision that is unavailable at deployment, but their evaluated forward paths may not.

### Priority and cost

Cost bands are planning estimates for a single 8 GB RTX 4060. Low means cached labels or small supervised probes. Medium means a new 1–5M parameter network or several matched runs. High means repeated sampler gradients, substantial data preparation or a new representation. Profile each branch for 200 steady-state updates before making a runtime commitment. At the measured throughput, projected training minutes equal milliseconds per update × planned updates / 60,000, plus cache and validation time.

| Order | Experiment | Expected impact | Compute | Implementation | Decision |
|---|---|---|---|---|---|
| 0 | Lock evaluation and holdouts | High for reliable decisions | Low initially, more storage for new matches | Low–medium | Required for promotion |
| 1 | Separate readout vs state loss | High diagnostic value | Low | Low | Determines what to replace |
| 2 | Direct spatial predictor vs recurrent-state teacher | Highest model upside | Medium | Medium–high | Select the simplest competitive backbone |
| 3 | Preserve ordered actions and camera-state transitions | Medium, potentially high on failures | Low–medium | Medium | Keep only with paired gains |
| 4 | Train for rollout errors and refit a single renderer | High if stages 1–3 pass | Medium–high | High | Replace the chain if it erases gains |
| 5 | Predicted geometry or feature memory | High upside, uncertain | High | High | Escalate only if layout still fails |

### 0 · Lock a falsifiable evaluation

- Keep the 64/256 panel for continuity. Preselect at least 512 additional windows from validation, with no overlapping targets within a POV and a guard around previously scored windows. Sample by round and POV, stratify by travel and turn, and include a separate census of camera-state transitions. Report a naturally weighted panel separately from balanced stress tests. More windows from the same match increase precision for that match only.
- Before claiming generalization, reserve at least two genuinely unused matches if available. The local release has none left. Check [the dataset inventory](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset) for compatible additional matches, deduplicate by match identifiers, keep every viewpoint of a round together and verify preprocessing and usage terms. If unavailable, report exploratory results and use grouped cross-validation for newly trained models. Do not use a backbone already trained on a held-out fold as a clean control.
- Record train seed, sample IDs, checkpoint hash, model and preprocessing versions, sampling strength, wall time and memory. Use the same clips and noise at 125, 250, 500 and 1,000 ms. Evaluate at least three training seeds for finalists. Report paired differences, medians, worst decile and round-cluster intervals, with match-level results when available. Do not count sampling seeds as independent scenes. Freeze the selection rule before reviewing the new panel.
- Always include persistence, V10, the immediate unfiltered source and a capacity-matched control. Log RGB and decoded-target MAE, gradient cosine and magnitude, a fixed LPIPS implementation with documented input normalization, 8×8 pooled signed temporal similarity, excess change on near-static target regions, action reversal and large-travel scores. Use a new held-out action reader or blind human checks in addition to the existing probe. Check causal invariance by altering only later controls and noise, and require target-free inference.

### 1 · Locate the information bottleneck before building V19

**Hypothesis.** The existing decoder wastes information in the state, or the state has already discarded the detail. Train equal-capacity readouts on frozen features, with no sampler or temporal filter. Use a common 8×14 grid and independent training labels.

| Probe | Input | Question |
|---|---|---|
| A | Current posterior h and hard z | Can a new decoder recover detail the frozen readout missed? |
| B | Same h and posterior probabilities | Does hard selection discard texture or spatial evidence? |
| C | Observation encoder features plus h | Is the bottleneck downstream of the encoder? |
| D | Prior state generated without future images | Does recoverable detail survive prediction? |

Cache training features only. Use identical shallow convolutional heads with parameter-matched projections, latent reconstruction and a common validation VAE. Start with 2,000 updates per head, one seed and evaluation every 500 steps. Require successful overfit on 32 windows first. If training cannot drive latent error substantially below the frozen baseline on these, debug the readout and targets before interpreting a negative result.

**Decision.** A reduction of at least 20% in posterior reconstruction MAE (15.24 → ≤12.20) with ≥0.20 alignment is meaningful headroom. If A succeeds, refit the state readout and test D before replacing the recurrence. If B or C beats A by ≥10% with better alignment, preserve continuous spatial features. If A–C all fail after fitting the tiny subset, use the full 16×28 VAE grid as the next state. None of A–C qualifies as a forecast.

### 2 · Run a controlled architectural fork

**Hypothesis.** A trainable, spatially detailed state plus matched decoder will preserve scene structure better than a frozen coarse estimate plus post-filters.

- **Direct challenger.** Use the four most recent observed latents at 16×28 and one recurrent feature map. Keep per-site features at full resolution, use a low-resolution global attention path for wide turns, and inject per-step controls into every transition. Predict the complete next latent and update the state only with the model's own prediction and action. Unroll eight steps. Do not attach V4–V18 processing. This is the control for whether the existing categorical bottleneck and diffusion stack earn their cost.
- **Dreamer challenger.** Match capacity and action inputs. Jointly train the transition and a compatible readout. Use a detached observation branch for multistep targets at steps 2, 4 and 8. Preserve posterior reconstruction or a variance constraint to deter collapse. Compare with and without state supervision using the same sampled windows. A deterministic hidden target at step 1 is redundant because its inputs are identical. Use posterior probabilities or continuous features if probe B or C warrants it. No teacher observation enters the open-loop state.
- **Screen.** Compare each with the frozen V10 coarse branch and V15 coarse output. Use 5,000 updates at effective batch four, shared training sequence order and equal examples. Log per-horizon gradients and validation curves. Continue the winner toward 25,000 only with a positive signal. Keep the raw predictor if it wins. A gain purchased solely by more smoothing fails.

**Advance** if one-second coarse MAE ≤28.55 (about 5% below V15's 30.06) and edge alignment improves ≥0.02 over a freshly measured V15 coarse baseline, with long-travel MAE improved and signed motion preserved. Stop if only posterior reconstruction improves, or if the continuous challenger and teacher produce equivalent outcomes and the simpler one is cheaper.

### 3 · Test control information independently

**Hypothesis.** Timing and view transitions matter more than small improvements to predicted XYZ. Replace OR aggregation with an ordered four-substep embedding, retaining the same 8 Hz output cadence. Test duration and first/last values as a cheap ablation. Measure the fraction of affected windows and losses on ambiguous vs stable intervals. In a separate arm, add a training-only camera-state transition target derived from raw labels. Infer it at test time from history and permitted controls. Keep all other layers, samples and processing fixed.

**Advance** with at least 5% lower error on affected windows, no more than 1% degradation on ordinary windows and an improvement on long travel or signed motion. Count rare transitions and defer a claim if underpowered. Do not tune to window 15521. Do not build another isolated XYZ head unless stronger conditioning has first increased the value of the trajectory control.

### 4 · Separate error propagation from image synthesis

**Hypothesis.** A matched renderer trained on actual imperfect rollouts can preserve predictable layout and model uncertain details. First evaluate the winning coarse model over 1, 2 and 4 seconds using chronological controls and no observation resets, alongside a teacher-context diagnostic. Compare detached self-generated context training to uncorrupted history. Only then test corruption with an explicit noise-level embedding. Keep the prediction target and context corruption separate.

Train a single small conditional renderer on fresh or periodically regenerated forecasts from the winning model. Include per-frame state and controls. Compare a deterministic learned readout against a conditional denoiser with causal history. If using diffusion, train on noise levels and history qualities consistent with inference, evaluate the final sampled sequence and check every intermediate stage. Use a short differentiable sampling window or checkpointing only after a measured gap. V16's isolated first-step gradient and V18's fixed-mean tiles are not sufficient controls for this test.

**Advance** only if the renderer retains at least half the candidate's coarse improvement relative to the matched baseline pipeline, improves perceptual distance by ≥5%, and meets the motion and detail guardrails below. If gains vanish at a stage, bypass that stage and test the same inputs. Do not train another compensating filter.

### 5 · Escalate only for persistent geometry failures

If scene layout still collapses during long travel, train an auxiliary low-resolution depth or semantic-layout predictor with a small verified subset of aligned labels or frozen pseudo-labels. Test true-layout conditioning **only as an isolated diagnostic**, then evaluate with predicted layouts. Compare against a same-size RGB-only control. Require ≥5% improvement on long travel with the predicted input and no extra deployment labels. If only the diagnostic wins, the learned layout predictor is the bottleneck. If neither wins, avoid the cost of scaling this branch.

### Promotion rule and stopping point

Use V10 on the same evaluation set as the reference. The following thresholds reflect the goal of less blur with usable action response. They are proposed decision boundaries, not confidence guarantees.

- **Accuracy route.** At least 3% lower one-second MAE and 5% lower long-travel MAE. On the historical set these correspond to ≤26.66 and ≤33.01. Require a paired interval favoring the new model on the primary endpoint and no deterioration in perceptual distance.
- **Visual route.** At least 5% lower LPIPS, one-second MAE no more than 1% worse and ≥60% blind preference on at least 100 randomized matched clip pairs with an interval above chance. Inspect the same failure strata and check that extra detail appears in the right places.
- **Both routes.** One-second edge alignment must exceed the stronger of V10 and persistence by ≥0.01, whole-clip relative edges must stay ≥70%, signed similarity must rise ≥10% over V10, and motion magnitude must not fall. Require real timing to outperform shifted timing. Cap static-region excess change at 5% above V10 and turn-sign deterioration at two percentage points. Confirm using independent matches and training seeds before promotion. If intervals remain too wide, collect evidence rather than declaring a tie or tuning thresholds.
- **Stop.** If neither architecture improves coarse open-loop predictions after successful small-set fitting, stop spending GPU time on decoder variants. Expand scene and camera-state coverage, validate the input/output contract and revisit the state representation. A model may fit a stochastic future without recovering the unique recorded future.

## Reproduce the audit

Run from the repository root in the existing CUDA environment with the local Tiny shards, prepared caches, V10 and V15 checkpoints, and original V10 and V13–V18 evaluation JSONs. No network or training is required for the diagnostics. The sampling and fit scripts rely on the local cache naming and shard layout. Results and the viewer are written under `data/audit/spatial-dreamer/`. The diagnostic labels stay isolated from the production sampler.

```powershell
$python = ".\.vae-venv\Scripts\python.exe"
foreach ($script in "audit_sampling.py","audit_plateau.py","audit_state_capacity.py","audit_fit.py","summarize_plateau.py","plot_plateau.py") {
    & $python $script
    if ($LASTEXITCODE) { throw "$script failed" }
}
```

Open `plateau.html` in a browser. The input panel changes by horizon and subgroup. The coarse-model and bootstrap panels always refer to all 64 windows. The scripts reproduce summary statistics and local sensitivity checks. They do not reproduce old training curves, which were not recorded as a complete series in the available artifacts.
