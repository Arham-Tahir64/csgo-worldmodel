# RTX 4060 experiment report

## Decision

Use V7 for the default preview at strength 0.75. The selection targets were lower frame-to-frame error than V3, at least 70% relative edge strength and at least 75% large-turn direction accuracy on validation. V7 was the first variant to meet all three. V5 had stronger edges, and V6 had slightly lower pixel error. All versions use learned latent predictions without geometric warping.

## Validation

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

## Final test match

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

## Next experiment

Stop the temporal filter sweep here. V7 met the validation criteria and the remaining large-motion errors persist across the filters. For V8, condition the diffusion denoiser itself on predicted local XYZ displacement before sampling. Keep a frozen V3 comparison, and compare the trained movement signal with zeroed displacement using matched noise. Break out validation errors by distance travelled and camera rotation. Require improved one-second accuracy on moving clips while preserving turn sign and checking change magnitude. Reserve a fresh match for a future independent test.

## Reproduction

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
