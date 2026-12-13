# RTX 4060 experiment report

## Motion-conditioned forecasts, V8–V12

Use V10 at strength 0.75 for the best overall and one-second validation accuracy. It improved long-travel predictions while clearing the earlier 70% edge strength and 75% turn sign targets. V11 had the strongest edges and V12 the highest large-turn sign accuracy. Neither matched V10 on temporal error. All still lose scene structure during travel and turns.

### Validation

All five runs trained for 25,000 updates each, totalling 125,000 optimizer steps across separate experiments. Each used batch size four and the same 8,192 training windows. Each model uses a frozen V7 pipeline, including its V3 diffusion model. V8 and V9 branch from V7, V10 fine-tunes V9, and V11 and V12 separately refine V10. Training can use recorded positions as labels. Generation takes only past observations, controls and noise. No version warps frames.

| Model | Pixel MAE | MAE at 1 s | 100+ units at 1 s | Change MAE | Change magnitude | Relative edges | Edge alignment | Turn sign | Both signs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V7 | 21.26 | 27.87 | 35.50 | 17.47 | 7.95 | 70.9% | 0.159 | 79.9% | 62.2% |
| V8 | 21.68 | 28.43 | 36.28 | 17.97 | 8.62 | 70.8% | 0.157 | 74.4% | 54.3% |
| V9 | 21.03 | 27.62 | 35.06 | 17.15 | 7.46 | 70.5% | 0.160 | 78.0% | 57.9% |
| V10 | 20.92 | 27.49 | 34.75 | 17.18 | 7.57 | 70.5% | 0.160 | 79.3% | 61.0% |
| V11 | 21.05 | 27.51 | 34.76 | 17.74 | 8.51 | 72.9% | 0.155 | 78.7% | 60.4% |
| V12 | 21.83 | 28.17 | 35.29 | 19.51 | 11.28 | 70.9% | 0.152 | 83.5% | 69.5% |

The 64 fixed image windows are from one validation match. The long-travel subset includes 30 windows with net displacement of at least 100 game units at one second. Pixel errors compare decoded forecasts to decoded targets on a 0–255 scale. Recorded mean change was 14.97. The turn probe used 256 windows containing 82 individual large turns. It also supplied a V3 loss, so its sign accuracy is an imperfect diagnostic. Both signs requires correct responses to recorded and reversed yaw. Seeds 17 and 42 use the same clips at strength 0.75. Win counts average both seeds per window first.

- V8 jointly trained movement prediction with a second denoiser. Disabling its new XYZ input changed long-travel error from 36.280 to 36.272. That result motivated a correction with explicit displacement weights.
- V9 corrected the intermediate layout at every denoising step. With zero predicted motion the correction vanishes and it reproduces V7 within numerical tolerance. It improved long-travel error in 20 of 30 windows, with less motion overall.
- V10 added local change losses. It lowered overall pixel error in 52 of 64 windows. At one second it won 22 of 30 long-travel windows against V7 and 25 of 30 against reversed XYZ (35.402). Near-stationary error rose from 7.646 to 7.786. Across the 18 windows with peak cumulative yaw of at least 30 degrees, endpoint error fell from 36.69 to 36.49.
- V11 reduced temporal averaging during movement. It produced stronger edges and more change, but alignment fell and temporal error rose. Only 30 of 64 windows improved in overall pixel error against V7.
- V12 retrieved fine-scale features from older observations. It improved the turn probe response and increased change magnitude. In the matched 1 s previews, grid artifacts appear in the moving scenes, especially windows 535 and 1070. Only 12 of 64 windows improved in overall pixel error against V7.

### Test comparison

V10 was selected on validation, then evaluated against V7 on the test split. This is the same single test match previously used to report V7. The comparison used 64 image windows and 256 turn windows including 74 individual large turns. It provides limited evidence about other matches.

| Metric | V7 | V10 |
|---|---:|---:|
| Pixel MAE | 21.87 | 21.59 |
| One-second MAE | 25.37 | 24.81 |
| One-second MAE, 100+ units | 31.449 | 30.575 |
| Change MAE | 19.36 | 19.05 |
| Change magnitude (recorded 16.59) | 7.90 | 7.42 |
| Relative edge strength | 68.9% | 68.2% |
| Edge alignment | 0.169 | 0.169 |
| Peak-turn MAE | 36.61 | 35.44 |
| Turn sign | 77.7% | 75.7% |
| Both signs | 64.2% | 60.1% |

V10 improved mean pixel error in 50 of 64 windows. At one second on long travel it beat V7 in 26 of 33 windows. Disabling the new motion conditioning returned long-travel error to 31.449 and reversing it raised error to 31.634. For the 13 windows with at least 30 degrees of cumulative yaw, one-second MAE fell from 34.47 to 33.07. Position endpoint error was 27.99 game units, worse than V7's 26.31. The images still understate motion and the turn probe detected fewer correct responses.

### Next experiment

Pause the filter experiments. The current cache and repeated validation match make small differences hard to interpret. For V13, expand the training clips with a balanced sample of straight travel, turns and near-stationary sequences. Train the recurrent dynamics on multi-step changes before diffusion, keeping V10 as a frozen comparison. Track change magnitude, directional accuracy and temporal error together to catch improvements from staying still or adding artifacts. Reserve another match for an independent check.

### Reproduction

Follow the V8–V12 sections in the [README](README.md). The training loops took 235, 228, 246, 69 and 125 seconds respectively on the RTX 4060, excluding cache preparation and evaluation. Peak PyTorch reserved training memory was 976, 1,410, 1,410, 728 and 1,172 MiB respectively. Run GPU jobs sequentially. Checkpoints and generated outputs are local to `data/`.

```powershell
.\.vae-venv\Scripts\python compare_video.py video-v8 video-v9 video-v10 video-v11 video-v12
.\.vae-venv\Scripts\python preview_motion.py
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v10.pt --split test --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v10.pt --split test --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v10 --split test
```

## Earlier experiments, V3–V7

### Original selection

Use V7 for the default preview at strength 0.75. The selection targets were lower frame-to-frame error than V3, at least 70% relative edge strength and at least 75% large-turn direction accuracy on validation. V7 was the first variant to meet all three. V5 had stronger edges, and V6 had slightly lower pixel error. All versions use learned latent predictions without geometric warping.

### Validation

Each iteration trained for 25,000 updates at batch size four. V4 learned from 8,192 frozen V3 training forecasts, with position labels used for supervision only. V5 learned to combine V3 and V4. V6 and V7 each learned a temporal filter over the same frozen V5. The cumulative 100,000 updates belong to four separate training runs.

| Model | Pixel MAE | MAE at 1 s | Change MAE | Change magnitude | Relative edges | Edge alignment | Turn sign | Both signs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V3 | 22.29 | 28.48 | 18.58 | 9.35 | 57.5% | 0.099 | 79.9% | 64.0% |
| V4 | 21.63 | 28.43 | 16.78 | 6.37 | 52.0% | 0.146 | 29.3% | 9.1% |
| V5 | 22.04 | 28.40 | 19.53 | 11.01 | 79.1% | 0.136 | 79.9% | 62.2% |
| V6 | 21.19 | 27.87 | 17.04 | 7.22 | 67.6% | 0.160 | 79.3% | 62.2% |
| V7 | 21.26 | 27.87 | 17.47 | 7.95 | 70.9% | 0.159 | 79.9% | 62.2% |

The image evaluation covers 64 fixed windows from one validation match at 8 fps. Seeds 17 and 42 reuse those windows with different noise. The mean absolute errors use decoded VAE targets on a 0–255 scale. Change MAE compares differences between adjacent future images. Lower error can reward underestimating motion. The recorded mean change was 14.97. Edge strength measures absolute gradient magnitude relative to the recording. Alignment measures cosine similarity between predicted and recorded gradients.

The turn check uses 256 windows containing 82 individual yaw changes of at least 30 degrees. Both signs counts a success only if the probe identifies the correct direction under recorded and reversed controls with identical starting noise. The probe supplied a loss during V3 training and identified 92.7% of these real turns correctly. It is an imperfect diagnostic. The image test also evaluates peak cumulative turns in 18 windows. V7's pixel error on those frames was 32.28 versus 32.18 for V3.

V7 lowered pixel error on 49 of 64 windows after averaging the two seeds. Benefits at one second concentrated in the 10 windows with less than 15 game units of displacement, where error fell from 11.92 to 7.65. Across 30 windows with at least 100 units of travel, it rose from 35.19 to 35.50. V4's movement predictor, retained through V7, reached a mean endpoint error of 26.33 game units against 104.10 for a stationary prediction.

### V7 test match

The selected V7 weights were frozen before evaluation on the separate test match. The same settings used 64 image windows and 256 turn windows with 74 individual large turns. V7 reduced mean pixel error in 53 of 64 windows. This is one match, so generalization across maps or a larger pool of players remains unmeasured.

| Metric | V3 | V7 |
|---|---:|---:|
| Pixel MAE | 23.04 | 21.87 |
| One-second MAE | 26.16 | 25.37 |
| Change MAE | 20.14 | 19.36 |
| Change magnitude (recorded 16.59) | 9.02 | 7.90 |
| Relative edge strength | 55.9% | 68.9% |
| Edge alignment | 0.112 | 0.169 |
| Peak-turn MAE | 36.57 | 36.61 |
| Turn sign | 77.0% | 77.7% |
| Both signs | 62.8% | 64.2% |

V7 retained the accuracy and edge alignment gains. Edge strength on the test match fell below the 70% validation threshold. Motion still falls short of the recording, and large turns can reveal an incorrect scene. The mean position endpoint error was 26.31 game units against 107.34 for a stationary prediction.

### Original V8 proposal

Stop the temporal filter sweep here. V7 met the validation criteria and the remaining large-motion errors persist across the filters. For V8, condition the diffusion denoiser itself on predicted local XYZ displacement before sampling. Keep a frozen V3 comparison, and compare the trained movement signal with zeroed displacement using matched noise. Break out validation errors by distance travelled and camera rotation. Require improved one-second accuracy on moving clips while preserving turn sign and checking change magnitude. Reserve a fresh match for a future independent test.

### Reproduction

Follow the V4 through V7 commands in the [README](README.md) using the 25k V3 checkpoint. The training loops took 343, 159, 164 and 167 seconds respectively on an RTX 4060, excluding cache construction and evaluation. Peak PyTorch reserved training memory was 2,266 MiB for V4 and 1,174 MiB thereafter. Run GPU jobs sequentially.

```powershell
.\.vae-venv\Scripts\python compare_video.py video-v4 video-v5 video-v6 video-v7
.\.vae-venv\Scripts\python preview.py --checkpoint data/checkpoints/video-v7.pt
foreach ($seed in 17,42) {
    .\.vae-venv\Scripts\python evaluate_video.py --checkpoint data/checkpoints/video-v7.pt --split test --seed $seed
    .\.vae-venv\Scripts\python evaluate_turns.py --checkpoint data/checkpoints/video-v7.pt --split test --seed $seed
}
.\.vae-venv\Scripts\python compare_video.py video-v7 --split test
```
