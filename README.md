# CS2 world-model data

**Scene structure experiments V32–V36** are in [GEOMETRY.md](GEOMETRY.md). V35 and V36 improved coarse scene layout modestly. V31 remains the motion reference. With the local checkpoints, export the one-second comparisons and slow versions using

```powershell
.\.vae-venv\Scripts\python.exe geometry_review.py --previews-only
```

Open `data/audit/spatial-dreamer/geometry-5352.mp4` for the original movement clip or `geometry-0.mp4` for a large turn.

**Movement experiments V27–V31** are in [MOTION.md](MOTION.md). V31 improved sustained motion and turn response, with more flicker than V25. To compare their one-second predictions on the original clip using local checkpoints, run

```powershell
.\.vae-venv\Scripts\python.exe motion_review.py --compact --index 5352
```

Open `data/audit/spatial-dreamer/movement-25-31-5352.mp4` or its `-slow.mp4` companion.

**V19-V26 results** are in the [RTX 4060 experiment report](ITERATIONS.md). On 512 reserved validation windows, V25 lowered one-second error from 25.42 to 23.62 compared with V10. V10 had better perceptual distance and remains the default for previews. V25 is the compact no-warp accuracy candidate. Compare them with the local checkpoints using the command below.

```powershell
.\.vae-venv\Scripts\python.exe preview_iterations.py --v25 --index 5352
```

See the [plateau analysis and experiment plan](PLATEAU.md) for the controlled V10 comparisons, state reconstruction audit, data coverage, research, and proposed criteria for the next architecture.

**Selected checkpoint** — V10 after 25,000 updates on top of V9. V17 had the lowest mean pixel error in this round but generated less motion and weaker edges. See the [RTX 4060 experiment report](EXPERIMENTS.md) for the V3–V18 comparison, limitations and commands, and the [research review](RESEARCH.md) for the decoder and evaluation decisions. Model weights, cached data and generated previews stay in the ignored `data/` directory.

```powershell
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v10.pt --strength 0.75 --seed 17
```

The pinned Dust II Tiny release provides synchronized RGB, controls and game state. The local importer uses its official match splits and treats each POV independently. The public data is available under CC BY-NC 4.0 subject to the dataset publisher's stated terms. [Dataset and attribution](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset)

## Load training examples

### Train the Dreamer-style world model

The recurrent state-space model observes four cached VAE latents, then imagines eight steps (one second) using only the recorded actions. A GRU carries a 384-value memory and a categorical state has 16 groups of 16 classes. A decoder maps this state to a full latent frame. The frozen VAE renders it for inspection. All image information passes through the recurrent model's state.

Training uses 12-frame sequences with posterior reconstruction and balanced prior/posterior KL losses. Validation initializes the state with the first four frames and evaluates all eight open-loop predictions against held-out frames. Previews use the most probable category in each group for repeatable comparisons. This implements the predictive world-model component of Dreamer for offline gameplay. [DreamerV3](https://danijar.com/dreamer3)

```powershell
.\.vae-venv\Scripts\python train.py --model dreamer --steps 1000
.\.vae-venv\Scripts\python train.py --model dreamer --resume --steps 10000
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/dreamer.pt
```

The preview GIF shows the final observation, imagined future and decoded reference at each time step. Dreamer weights are stored in `data/checkpoints/dreamer.pt`.

### Experimental diffusion decoder

The small decoder trains separately on top of a frozen spatial Dreamer checkpoint. For each eight-step rollout it estimates the residual between Dreamer's coarse latent and the recorded latent at each step. The optional reference input contains the fourth observed latent and the cumulative turn to that step. The model generates each residual independently. Its only temporal memory comes from Dreamer.

Run these commands from the repository root with the cached latents, CUDA PyTorch environment and `data/checkpoints/spatial-detail.pt` available. Pass `--base` for another spatial checkpoint. The new checkpoint contains a snapshot of the frozen world model and the decoder's moving-average weights.

```powershell
.\.vae-venv\Scripts\python diffusion_decoder.py --steps 2000
.\.vae-venv\Scripts\python diffusion_decoder.py --reference --checkpoint data/checkpoints/diffusion-ref.pt --steps 2000
.\.vae-venv\Scripts\python evaluate_diffusion.py --checkpoint data/checkpoints/diffusion-ref.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/diffusion-ref.pt --strength 1 --seed 17
```

Use `--resume --steps 4000` on the training command to extend the selected checkpoint to 4,000 total updates. Evaluation compares Dreamer, 50% and 75% latent corrections, and the full eight-step diffusion sampler. It averages two noise seeds over 64 fixed validation windows at 125 ms and one second. Results and image grids go to `data/audit/spatial-dreamer/`. Preview GIFs appear next to the checkpoint. Inspect both edge alignment and pixel error because extra texture can increase edge strength even when it appears in the wrong place.

### Causal video diffusion on the RTX 4060

The video experiment keeps the spatial Dreamer and reference diffusion weights frozen. It trains a separate 11.93M-parameter adapter on eight observations and eight future steps at 8 fps. Each step can attend to patches from the observed frames and the noisy predictions up to that step. Four attention blocks use camera changes and controls. Sampling starts from noise and uses no future images, pixel copying operation or frame warping.

Training uses cached latents, BF16 attention, full precision for Dreamer, and four sequences per batch. Half of each default batch is drawn from clips with at least 30 degrees of cumulative yaw excursion. An auxiliary network learns to infer turn direction from real frame pairs. It provides a yaw loss during training. Pitch remains an input. The other losses measure denoising error and error in the change between consecutive latents.

For a fresh run, prepare the latent cache and a reference diffusion checkpoint as above. The default base is `data/checkpoints/diffusion-ref-extended.pt`. Set `--base data/checkpoints/diffusion-ref.pt` to use the shorter example run. The probe command reuses existing weights and reports validation accuracy.

```powershell
.\.vae-venv\Scripts\python turn_probe.py
.\.vae-venv\Scripts\python train_video.py --batch-size 4 --steps 2000
```

With an existing `data/checkpoints/video.pt`, skip training and run the checks directly. The checkpoint includes the frozen models, moving average, optimizer and random states. Resume with `train_video.py --resume --steps 5000` to reach 5,000 total updates. Checkpoints are replaced every 500 updates and at the final step. The base checkpoint stays untouched.

```powershell
.\.vae-venv\Scripts\python test_video.py
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video.pt
.\.vae-venv\Scripts\python evaluate_video.py
.\.vae-venv\Scripts\python evaluate_video.py --seed 42
```

The GIF shows frame diffusion, video diffusion and the decoded recorded target. The evaluator compares them on 64 fixed validation windows using identical initial noise and the same target ticks. The baseline sees four frames. Video sees eight when valid history exists, otherwise four. The JSON and large-turn images are in `data/audit/spatial-dreamer/`.

Errors use a 0–255 pixel scale. Compare frame-to-frame error (delta_mae) with motion magnitude (change) because a model can reduce error by moving too little. For turns of at least 30 degrees, the evaluator also zeros and reverses future yaw while holding everything else fixed. Compare recorded and reversed error at the point of maximum cumulative turn. Similar scores give little evidence that the model follows turn direction.

### V3 camera attention and paired turns

V3 starts from the moving-average weights in `data/checkpoints/video.pt`. It saves a separate `video-v3.pt` and embeds the original V2 inference weights for matched comparisons. The V3 step counter starts at zero. A new run needs the training latent cache and a V2 checkpoint. It reuses the turn probe stored in V2.

- Camera attention learns from each patch's position and the accumulated yaw and pitch relative to the last observation. These features change the attention queries and keys. The model never moves the patch coordinates, warps frames or uses future poses.
- For turn-focused examples, the model also denoises the same initial noise twice at the first diffusion noise level. The second pass reverses only future yaw. A margin loss encourages the recorded controls to match the target's coarse latent layout more closely. It downweights turns close to 0 or 180 degrees where opposite directions can give the same orientation.
- The video adapter trains at 5e-5, the new camera layers at 2e-4, and Dreamer's control embedding, recurrent gates, candidate and prior at 1e-5. The observation encoder, posterior, spatial decoder, reference diffusion network and turn probe stay frozen. Training uses BF16 for attention and full precision for recurrent updates.

Start a new run from V2 with the following command. An existing V3 checkpoint is protected against accidental replacement.

```powershell
.\.vae-venv\Scripts\python train_video.py --v3 --steps 5000 --batch-size 4
```

For an existing run, use `--v3 --resume --steps 10000` to reach 10,000 V3 updates in total. To train an independent variant, supply a different `--checkpoint` path. The default model has 12,393,800 trainable parameters. Reduce the batch size to two if other applications need GPU memory.

```powershell
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v3.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v3.pt
.\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v3.pt
.\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v3.pt
```

Run the GPU checks one at a time on an 8 GB card. The preview columns show V2, V3 and the decoded recording. In `evaluate_video.py` the JSON fields starting with `baseline_` refer to the embedded V2 checkpoint and `video_` refers to V3. The 64-window test compares pixel errors at the same ticks with matched noise. Its 30-degree threshold applies to cumulative yaw. The `-yaw.png` grid shows the recorded and reversed controls side by side. Compare relative edge strength with gradient cosine to see whether detail lands in the right place.

`evaluate_turns.py` uses 256 validation windows and scores individual transitions at 5 and 30 degrees. It counts how often the probe detects the requested sign under recorded controls, reversed controls and both on the same example. Neutral predictions count as misses. The probe also supplies a training loss, so use these counts alongside the pixel metrics and visual examples. Both tests cover a single held-out match. For a smaller evaluation batch use `evaluate_turns.py --batch-size 2`.

### V4 movement and detail

V4 freezes a trained V3 and adds a causal refiner. The refiner reads 16 observations compressed to 28 patches each and predicts eight local XYZ increments from past images and controls. Displacement and acceleration follow by summation and differencing. The motion loss uses recorded positions only as labels. Learned attention and local convolutions refine the V3 latents without warping. At round boundaries the evaluator falls back to eight or four valid observations, keeping V3's target ticks fixed.

Use the CUDA environment with torchvision matching PyTorch (tested with torch 2.7.0 and torchvision 0.22.0). The first cache build needs `data/checkpoints/video-v3.pt` and the latent cache. It stores V3's coarse predictions and diffusion residuals for 8,192 distinct training windows. The training script checks the V3 hash and varies diffusion strength from 0.75 to 1.0. Every 16 updates it adds a frozen ResNet-18 feature loss on a VAE-decoded pair, cycling through all eight prediction times. Torchvision loads the ImageNet V1 weights from its cache or downloads them on first use.

```powershell
.\.vae-venv\Scripts\python cache_v4.py
.\.vae-venv\Scripts\python train_v4.py --steps 25000 --batch-size 4
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v4.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v4.pt
.\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v4.pt
.\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v4.pt
```

Skip cache creation if the matching cache exists. Use `--resume` with the same training command after an interruption. Checkpoints include the frozen parent and optimizer, with the moving average used for inference. Repeat both evaluations with `--seed 42` for a second noise draw. Compare V3 and V4 with matching noise. Smaller position error is better, in game units after one second. The zero-motion error equals `true_distance`. Inspect edge alignment, motion and turn accuracy alongside pixel error. The test split stays unused during development.

### V5 motion-aware mixing

At 25k steps V4 improved validation pixel error from 22.29 to 21.63 but reduced large-turn sign accuracy from 79.9% to 29.3%. V5 keeps the original V3 and V4 weights fixed and learns separate local weights for coarse scene layout and fine detail. The maximum contribution of V4 decreases with angular speed and accumulated camera rotation. A third output controls detail gain. Training matches local contrast and frame-to-frame motion magnitude alongside the latent error. No geometric transforms are used.

```powershell
.\.vae-venv\Scripts\python train_v4.py --v5 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v5.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v5.pt
.\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v5.pt
.\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v5.pt
```

V5 uses the same cache as V4 and stores both parent models for inference. Use `--v5 --resume` after an interruption. V4 and V5 each compare against the same V3 baseline. The validation figures use seeds 17 and 42 at strength 0.75.

### V6 temporal refinement

V5 restored large-turn accuracy and increased edge strength to 79% of the recording. Frame-to-frame pixel error rose from 18.58 to 19.53. V6 freezes V5 and learns same-location weights for the immediately preceding estimate and the final observation. Angular speed reduces reuse during turns, and predicted displacement limits the influence of the last observation. A temporal difference loss supervises all eight transitions. The experiment aims to reduce temporal error while retaining at least 70% relative edge strength and 75% large-turn sign accuracy.

```powershell
.\.vae-venv\Scripts\python train_v4.py --v6 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v6.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v6.pt
.\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v6.pt
.\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v6.pt
```

The training command expects the V5 checkpoint and original V4 training cache. Resume with `--v6 --resume`. Run both evaluations with the default seed 17 and with `--seed 42`.

### V7 bounded temporal refinement

V6 reduced temporal error to 17.04 with 79.3% large-turn sign accuracy. Its relative edge strength was 67.6%, below the 70% objective. V7 starts from the same frozen V5 model as V6. It restricts same-location temporal averaging when predicted speed is high and limits the amount of detail the filter can suppress. Training uses the same data, noise distribution and loss as V6.

```powershell
.\.vae-venv\Scripts\python train_v4.py --v7 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v7.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v7.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v7.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v7.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v7
```

Pass several checkpoint stems to `compare_video.py` to compare completed evaluations. All three evaluation commands support `--split test` for a separate final check. Test reports have a distinct filename prefix. The same validation examples are reused across iterations, so two seeds measure noise sensitivity rather than doubling the sample count.

### V8 translation-conditioned diffusion

V8 trains a second EDM denoiser using the V4 cache's coarse Dreamer predictions, true future latents and fresh noise. It initializes the 16-frame movement network from V4 and jointly trains it with the denoiser. The predicted velocity, displacement and acceleration modulate spatial attention queries at each of the eight sampling steps. The frozen V3 estimate has more influence on fast turns. V7's original detail and temporal filters remain fixed. Only recorded controls and past images enter sampling.

```powershell
.\.vae-venv\Scripts\python train_v8.py --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v8.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v8.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v8.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v8.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v8
```

Use the original V4 cache and V7 checkpoint. Resume with `--resume` and the desired total step count. The baseline for these experiments is V7. The evaluator automatically repeats the one-second prediction with XYZ conditioning disabled in the new denoiser, leaving V7 filters and controls intact. Use `--zero-motion` for a separate full-length report. The position metric still measures the learned predictor. Compare one-second pixel errors in the subset with at least 100 game units of displacement. Both seeds use identical windows.

### V9 displacement-dependent layout correction

At 25k steps V8 increased one-second pixel MAE from 35.50 to 36.28 for windows with at least 100 units of travel. Disabling XYZ changed the error by less than 0.01. V9 returns to the V7 checkpoint and learns corrections to the layouts predicted at each of the eight diffusion steps. It uses the same training windows, learned trajectory supervision and 16-frame attention. Signed displacement and distance weight learned spatial correction channels. With XYZ set to zero, the correction vanishes and the output must match V7. The evaluator also reverses XYZ, preserving the magnitude while testing directional sensitivity.

```powershell
.\.vae-venv\Scripts\python cache_layout.py
.\.vae-venv\Scripts\python train_v8.py --v9 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v9.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v9.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v9.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v9.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v8 video-v9
```

Run the cache builder once. It stores only the 8×14 intermediate layouts from the frozen model and never uses a future image to generate them. To continue V9 use `train_v8.py --v9 --resume` and set the desired total number of steps.

### V10 temporal layout training

V9 lowered one-second error from 35.50 to 35.06 on the 30 validation clips with at least 100 game units of travel, while mean change magnitude fell from 7.95 to 7.46. V10 starts from V9's moving-average weights at one quarter of the learning rates. It adds losses for signed differences and local change magnitude across all eight future transitions. The sampling architecture and V7 comparison stay fixed.

```powershell
.\.vae-venv\Scripts\python train_v8.py --v10 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v10.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v10.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v10.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v10.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v8 video-v9 video-v10
```

V10 uses the same training caches as V9. Continue with `--v10 --resume` and a larger total step count.

### V11 motion-aware temporal reuse

V10 improved the long-travel subset but generated only 7.57 units of mean pixel change against 14.97 recorded. V11 learns a bounded interpolation between the same-frame V10 latent before and after temporal filtering. The predicted speed limits the blend. This stage freezes V10 and does not move pixels or access future observations. The pair cache uses the same training indices and a separate noise seed at strength 0.75.

```powershell
.\.vae-venv\Scripts\python cache_v11.py
.\.vae-venv\Scripts\python train_v8.py --v11 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v11.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v11.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v11.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v11.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v8 video-v9 video-v10 video-v11
```

Skip pair generation if the cache exists and matches V10. Use `--v11 --resume` with a higher step count to extend the experiment. XYZ interventions affect the layout correction and the temporal gate in V11. The frozen V7 component remains unchanged.

### V12 observed detail

V11 increased relative edge strength to 72.9% while frame-to-frame error rose to 17.74. V12 starts separately from V10 and reads attention features from the last observation and frames two, seven and fifteen steps earlier when available. The forecast, previous estimate and controls query those observations. A bounded residual and detail gain adjust the same latent locations without warping. The training loss includes local detail energy as well as temporal changes. Training reuses the V10 pairs built for V11.

```powershell
.\.vae-venv\Scripts\python train_v8.py --v12 --steps 25000
.\.vae-venv\Scripts\python test_video.py --checkpoint data/checkpoints/video-v12.pt
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v12.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v12.pt --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v12.pt --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v8 video-v9 video-v10 video-v11 video-v12
.\.vae-venv\Scripts\python preview_motion.py
```

The final command loads all five 25k checkpoints and renders the first full-history example for each travel category and a large turn at seed 17. Find the comparison in `data/audit/spatial-dreamer/v7-v12-validation.png`.

### V13 recurrent dynamics

Build a balanced cache once using V10. Each of four groups supplies 8,192 unique train windows. Peak cumulative yaw of at least 30 degrees defines the turn group. The remaining groups use net displacement below 15, from 15 to below 100, or at least 100 game units. Recorded positions are only used for selecting training windows and scoring forecasts.

V13 initializes a second recurrent state from the last observation and Dreamer's first imagined state. It consumes predicted movement, controls and the frozen coarse prediction at each step. It learns an eight-step correction before diffusion using latent, layout and temporal losses. The original V10 sampler is embedded for matched comparisons. Future images only enter the loss during training.

```powershell
.\.vae-venv\Scripts\python cache_v13.py
.\.vae-venv\Scripts\python train_v13.py --version 13 --steps 25000
$checkpoint = "data/checkpoints/video-v13.pt"
.\.vae-venv\Scripts\python test_video.py --checkpoint $checkpoint
.\.vae-venv\Scripts\python preview.py --checkpoint $checkpoint
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint $checkpoint --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint $checkpoint --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v13
```

Use `--resume` with the same version to resume training. The default batch is four and `--eager` disables CUDA graph capture. The comparison measures errors in the coarse latent forecast before diffusion separately from the final decoded pixel errors.

### V14 travel-dependent dynamics

V13 improved the latent forecast, but one-second pixel MAE on long travel grew from 34.75 to 36.73. V14 trains on the same balanced data from the same initialization. It scales the recurrent correction by `1 / (1 + (distance / 56)^2)` using predicted displacement in game units, and adds a loss on horizontal and vertical latent differences. At each step only actions through that step influence the distance estimate.

Use `train_v13.py --version 14 --steps 25000` with the existing V13 cache. Run the same checks and previews with `data/checkpoints/video-v14.pt`. Compare the results with `compare_video.py video-v13 video-v14`.

### V15 scene layout and local detail

V14 brought one-second MAE on long travel down to 35.50. Some windows still retained the appearance of the initial view through a scene change. V15 separates the recurrent update into a 5×5 local average and the remaining detail. It reduces the average update more strongly with predicted speed and total path length. Its loss also penalizes errors in the mean of each latent channel.

Use `train_v13.py --version 15 --steps 25000` with the V13 cache. Repeat the checkpoint checks, preview and both evaluation seeds with `data/checkpoints/video-v15.pt`. Use `compare_video.py video-v13 video-v14 video-v15` and `preview_recurrent.py 13 14 15` to compare against V10. The grid includes the first validation window of each travel group and the largest improvement and regression of the first variant by mean one-second error across seeds.

### V16 diffusion supervision

V15 reduced the one-second validation gap to 0.03 pixels, while V14 retained stronger edge alignment. V16 starts from V14's moving average and trains for an additional 25,000 updates at 5e-5. Every eighth step, it also backpropagates through the first frozen diffusion step at noise level 5 and strength 0.75 using the same training windows and fresh noise. The extra loss measures latent, local layout, time difference and endpoint errors. The displayed mean training loss tracks the recurrent objective only. Sampling still uses all eight denoising steps.

Use `train_v13.py --version 16 --steps 25000`, then repeat the V13 checks and evaluations on `data/checkpoints/video-v16.pt`. V16 requires the V14 checkpoint at initialization and the original training windows throughout. It can resume with `--version 16 --resume`. The image generator and movement predictor stay frozen.

### Stage diagnostics and V17

Run `audit_stages.py --seed 17` and `audit_stages.py --seed 42` to measure decoded validation error after each V15 stage alongside V10. The separate oracle rows deliberately inject the true 8×14 layout at evaluation time to test how the sampler responds. Those rows are diagnostic only and never enter training or ordinary forecast metrics.

V17 learns separate weights for scene layout and local detail from paired V15 forecasts before and after filtering. The recurrent model and diffusion sampler stay frozen. The cache draws 2,048 windows per group from the V13 training data.

```powershell
.\.vae-venv\Scripts\python cache_v17.py
.\.vae-venv\Scripts\python train_v13.py --version 17 --steps 25000
```

Use the V13 validation and preview commands with `data/checkpoints/video-v17.pt`. Run `compare_video.py video-v15 video-v17` and `preview_recurrent.py 15 17` for a matched comparison with V10.

### V18 detail diffusion

V18 runs the V15 recurrent and diffusion stages and bypasses the old spatial and temporal filters. A three-step residual denoiser reads the current and two preceding estimates. It only predicts deviations within 2×2 latent tiles. A final projection after bounding removes each tile's mean. V10's frozen filters are still available for paired evaluation and older checkpoints.

Reuse `cache_v17.py`'s outputs and run `train_v13.py --version 18 --steps 25000`. Follow the V13 validation loop on `data/checkpoints/video-v18.pt`. The evaluator also decodes the input to the new detail network as a control. For each clip, detail noise is seeded from its first original noise value to preserve evaluation pairing under batch regrouping and control changes.

### Dataset sizes

| Tiny split | Matches | Clips | 8 fps frames | Valid next-frame windows | Valid 20-second windows |
|---|---:|---:|---:|---:|---:|
| Train | 3 | 550 | 287,980 | 281,134 | 195,901 |
| Validation | 1 | 90 | 35,457 | 34,350 | 20,674 |
| Test | 1 | 90 | 36,180 | 35,118 | 21,051 |

These counts use four context frames. Adjacent windows overlap, and each held-out split covers one match. Budget about 53 GB for base shards, resized RGB, latents and VAE weights, plus space for the Python environments and temporary downloads.

```python
from torch.utils.data import DataLoader
from cs2_data import CS2Windows

dataset = CS2Windows("train")
batch = next(iter(DataLoader(dataset, batch_size=4, shuffle=True)))
context, target = batch["context"], batch["target"][:, 0]
next_delta = batch["delta"][:, -1]  # yaw, pitch in degrees
```

Each example has four context frames, one target, and four action intervals by default. Edge zero connects frames zero and one. Use `horizon=8`, `40`, or `160` for one-, five-, or twenty-second rollouts. Valid windows stay inside one live POV with continuous timestamps. The split names are `train`, `val`, and `test`.

| Field | Shape per example, with C context frames and H targets |
|---|---|
| context, target | [C, 4, 16, 28] and [H, 4, 16, 28] scaled FP16 VAE latents |
| delta | [C+H−1, 2] summed outgoing yaw and pitch deltas |
| buttons | [C+H−1, 12] binary flags in source bit order, present anywhere in that interval |
| weapon | [C+H−1] last nonzero selection event, zero when none occurred. IDs are source weapon IDs |
| pose | [C+H, 5] X, Y, Z, yaw, pitch from recorded states |
| tick, frame, key | Original replay ticks, source video frame indices, and official clip key |

`representation="rgb"` returns uint8 RGB frames in [time, 128, 224, 3] order. Each 8 fps interval covers source rows i through i+3 and ends at frame i+4. Angle differences wrap at 180 degrees. The last observed weapon selection is distinct from the currently equipped weapon.

`cs2_data.BUTTON_NAMES` gives the column order for the twelve button flags. [Upstream action schema](https://github.com/AnirudhhRamesh/CounterStrike-Dataset/blob/6449f9a14e8d6e11b8d85ea248de5b39c38f81b8/src/CounterStrike/dataset/labels/actions_states.py)

## One-step predictor

`world_model.LatentPredictor` stacks four ordered latent frames into 16 channels. The next action scales and shifts features in convolutional blocks at two resolutions. A skip connection preserves fine detail. The output head begins at zero, so the initial prediction exactly copies the latest frame.

```python
import torch
from world_model import LatentPredictor

model = LatentPredictor().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
# Use the batch from CS2Windows above. Edge 3 connects the last context to target 0.
pred = model(batch["context"].cuda(), batch["delta"][:, 3].cuda(),
             batch["buttons"][:, 3].cuda(), batch["weapon"][:, 3].cuda())
loss = torch.nn.functional.smooth_l1_loss(pred, batch["target"][:, 0].cuda().float())
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

For an eight-step rollout, append each predicted latent to the four-frame window, drop the oldest frame, and advance the action index by one. Compare against copying the most recent frame on held-out turning clips.

## Rebuild locally

The data tools run in the project-local Python 3.14 environment. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-data.txt
.\.venv\Scripts\python fetch_data.py --verify
.\.venv\Scripts\python prepare_data.py
.\.venv\Scripts\python audit_data.py
```

For CUDA encoding, the local `.vae-venv` uses Python 3.11 and inherits the installed CUDA PyTorch 2.7.0 environment. To recreate it, use a CUDA-enabled Python with PyTorch and NumPy installed.

```powershell
python -m venv --system-site-packages .vae-venv
.\.vae-venv\Scripts\python -m pip install diffusers==0.35.2 safetensors
.\.vae-venv\Scripts\python encode_data.py
.\.venv\Scripts\python audit_data.py --latent
```

The fetcher downloads 16 base tar files and manifests. Audio travels with the base shards. Optional masks and depth are separate releases of media. The preparation script decodes every fourth video frame, area-resizes it, checks the decoded length, and publishes each completed clip atomically. Rerunning either cache stage reuses completed clips. The encoder saves the posterior mean multiplied by 0.18215. Divide by that factor before decoding. [Frozen VAE checkpoint](https://huggingface.co/stabilityai/sd-vae-ft-mse)

Raw shards, revision-specific caches, and weights live under `data/`. The local audit writes split counts, window counts, angle residuals and an annotated replay to `data/audit/`. All large artifacts are excluded from Git.
