# Research notes for V18

The V13–V17 runs exposed two problems. A better recurrent prediction could lose its advantage in later filters. Lower frame-change error could also accompany less useful movement. This review led to a decoder experiment and a change in evaluation. See [the measured results](EXPERIMENTS.md).

## Dynamics and memory

[DreamerV3](https://arxiv.org/pdf/2301.04104) trains predicted latent distributions against representations inferred from observations. [PlaNet, section 4](https://proceedings.mlr.press/v97/hafner19a/hafner19a.pdf) studies multi-step latent supervision and reports mixed benefits across dynamics models. This project already unrolls eight steps with image-latent supervision. The interesting difference is *which* state is supervised.

In `prepare_sampler`, the V15 branch adjusts the decoded coarse estimate but the diffusion adapter still reads the original 96-channel Dreamer state. That is a possible mismatch. The stage audit showed a clear loss in the later filters, so address those first. A separate experiment could adjust just the 32 deterministic channels, holding the categorical state fixed. Compare against a zero correction at matched noise. If training such a branch, use detached posterior labels at steps 2, 4 and 8 and keep all observed future frames out of inference. At step 1, the deterministic state precedes the first future observation.

## Decoder design

[DIAMOND](https://arxiv.org/pdf/2405.12399) investigates conditioning by stacking frames, including comparisons with attention in Appendix M, and separates low-resolution dynamics from higher-resolution image generation in its game experiments. [ResDiff](https://arxiv.org/abs/2303.08714) learns a diffusion residual over an initial image. [WaveDiff](https://openaccess.thecvf.com/content/CVPR2023/html/Phung_Wavelet_Diffusion_Models_Are_Fast_and_Scalable_Image_Generators_CVPR_2023_paper.html) studies frequency separation for image generation. The last two studies concern images. Their results alone cannot establish temporal consistency here.

**Implemented in V18.** Keep the V15 rollout through diffusion. Bypass the V4 spatial refiner, V5 mixer, V7 temporal filter and V17 blend for candidate inference. Compare directly with the unfiltered V15 source and the original complete V10. Older models remain loadable. Train a separate small diffusion model on the difference between the recorded and generated latent detail. A 2×2 mean subtraction isolates the detail component. It is a simple projection, not a full wavelet transform.

The denoiser stacks the current and two preceding source forecasts, padding with the final observation. Its other inputs are predicted velocity, camera changes, residual noise and the noise level. It uses three Euler updates and a fixed 0.30 output scale. Project again after bounding to enforce identical tile averages. This guarantee applies to latents only, since VAE decoding is nonlinear. The second noise stream is deterministically seeded per clip from the first stream to keep control comparisons paired.

[GameNGen](https://arxiv.org/abs/2408.14837) and [Diffusion Forcing](https://arxiv.org/abs/2407.01392) motivate training for corrupted history or mixed noise levels in long rollouts. These ideas are most relevant when generated frames feed back as observations. The present evaluation is one second with a fixed context. V18 uses independently sampled training noise levels on detail residuals but does not implement a full diffusion-forcing model.

## Avoid selecting a frozen or noisy forecast

[VBench](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Huang_VBench_Comprehensive_Benchmark_CVPR_2024_supplemental.pdf) distinguishes motion from flicker. [TecoGAN](https://arxiv.org/abs/1811.09393) evaluates temporal changes relative to the reference. [Mathieu et al.](https://arxiv.org/abs/1511.05440) explore gradient-based training for sharp video prediction. These motivate measuring several properties together. The following inexpensive diagnostics are local adaptations.

* Existing change MAE covers only the seven transitions between predictions. A frozen clip scores the recorded change magnitude by construction. On validation this is 14.97, lower than both V10 and V17. Choosing only by change error would reward a static forecast.
* For scalar changes p and t, the same-sign overlap is `(|p| + |t| − |p−t|) / 2`. Averaging gives a value recoverable from previous reports. Subtract it from predicted change to obtain unmatched change. Random noise can still match the sign by chance.
* New evaluations also pool decoded frames in 8×8 neighborhoods and measure `2〈p,t〉 / (‖p‖² + ‖t‖² + ε)` across all eight transitions, including the last observation to the first forecast. Compare against the same predicted differences shifted by one time step. This is signed intensity-change similarity, not a physical displacement estimate.
* Keep median and paired-window errors, edge alignment, motion magnitude and direction tests alongside visual inspection. Treat an increase in motion accompanied by poor alignment as a possible sign of flicker.
