# V27 motion experiments

The original V25 forecast on validation window 5352 changed by 2.14 RGB levels per step before video compression, while the recorded sequence decoded through the same VAE changed by 11.36. Movement and view controls were present. The final pair of exported frames differed by less than one level on average.

Start at V25 distribution step 5,000. Keep the encoder and readout fixed and fine-tune recurrent dynamics and action conditioning on the same 32,768 training windows with seed 27, batch four. Control uses the existing latent objective. Motion adds a loss on regional change magnitude, signed changes at two resolutions, and displacement from the last observation. Both use all eight predictions without observation resets. These tests use no spatial warping, flow or prediction-time future images.

### Screening criteria

On the 64 historical validation windows compare seven consecutive changes between predictions. Measure the gap in magnitude from the decoded target and the signed similarity of 8×8 pooled changes, with a one-frame temporal shift as a negative control. Magnitude alone can reward noise. Check excess change on near-static regions, endpoint error, LPIPS and turn reversal separately. The existing reader scores 82 large single-step turns across a 256-window panel. Track 5352 separately without selecting checkpoints from that example.

Aim for at least 20% more change than V25, lower absolute magnitude error and better signed similarity than V25 and the matched continuation. Require real timing to beat shifted timing. Flag static excess above V10's 4.35, more than 5% worse endpoint error or more than 10% worse LPIPS than V25, and any decline in successful paired large-turn reversals. Treat this as an exploratory screen within the validation match. The earlier confirmation panel has already been used.

## What changed and why

- V27 improved sustained movement, but lost the detail that V25 had learned. Both V27 branches froze the observation encoder and readout. The control continued with the ordinary forecast loss. The motion arm added temporal supervision. The control lost detail too, a clue that the missing V25 appearance objective mattered.
- V28 trained the same recurrent parameters directly from V25, combining V27's objective with V25's regional ResNet-18 feature distributions. Decode one predicted and one target frame per update with a frozen VAE, cycling through all eight lead times. This recovered edge strength but increased flicker.
- V29 trained only the action projection on top of V28. Calibration penalized excess change in quiet target regions in addition to the forecast and motion losses. Relations added an auxiliary loss matching adjacent-frame row and column similarities of frozen encoder features. These similarity matrices are used only to compute training loss. They never transform the prediction. Relations helped turn recognition but added too much unrelated change.
- V30 started at the same V28 weights. It weighted the relational loss by absolute per-step yaw divided by 12°, capped at one, and favored the frozen V28 forecast at smaller angles. This recovered signed agreement and endpoint accuracy.
- V31 repeated V30 and also learned the changes of a frozen V25 teacher in quiet regions identified from the training targets. Neither V25 nor the target mask is needed to run V31. V29–V31 have identical deployment architecture to V25, with only the action projection updated relative to V28. They are parallel forks of V28.

Each arm took 5,000 updates. Seven runs totaled 35,000 updates, serialized on one RTX 4060. V28 took 336 seconds in the training loop and reserved 2,598 MiB in PyTorch. The other runs took 39–74 seconds each and reserved at most 1,626 MiB. These numbers exclude validation decoding, drivers and desktop use. Checkpoints have 896,764 model parameters, including the frozen parameters. For V29–V31, 48,608 weights and biases in the action MLP were trainable. No VAE gradients or renderer are required during inference.

## Historical validation screen

Frame change is mean absolute RGB difference on a 0–255 scale between predictions. Recorded change averaged 14.97. Gap is the mean absolute per-transition difference in change magnitude from the target. Signed compares the direction and magnitude of 8×8 pooled changes strictly within the forecast. These numbers exclude the transition from the real anchor. Turn pairs count cases where the existing independent evaluation probe detects the correct sign for both original and reversed inputs. Static excess is positive excess change where decoded target change was below 3. LPIPS uses SqueezeNet on decoded frames as in [the earlier report](ITERATIONS.md).

| Model | Change | Gap ↓ | Signed ↑ | Turn pairs ↑ | Static excess ↓ | 1 s MAE ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| V25 | 4.43 | 10.60 | .161 | 29/82 | 1.79 | 26.00 | .268 |
| V27 control | 3.87 | 11.15 | .161 | 39/82 | 1.45 | 26.11 | .372 |
| V27 motion | 6.63 | 8.46 | .176 | 38/82 | 3.26 | 26.51 | .371 |
| V28 joint | 8.42 | 6.84 | .185 | 41/82 | 4.46 | 26.40 | .283 |
| V29 calibration | 7.76 | 7.43 | .191 | 43/82 | 3.94 | 26.38 | .305 |
| V29 relations | 10.60 | 5.53 | .164 | 54/82 | 6.75 | 26.71 | .331 |
| V30 focused | 8.76 | 6.52 | .191 | 55/82 | 4.66 | 25.96 | .297 |
| V31 steady | 8.22 | 6.97 | .194 | 55/82 | 4.23 | 25.92 | .299 |

The V31 original-direction count rose from V25's 39 to 67 out of 82. The reader recovers 76 of those directions in recorded targets. Within-forecast signed agreement was .194 compared with .035 for shifted timing. The paired difference versus V25 was +.033 with a 95% round bootstrap interval of +.023 to +.044. These are proxy measurements. A larger RGB difference alone does not prove an object moved correctly.

V31 is the movement candidate. It misses the perceptual screen by a small margin, with LPIPS 11.5% worse than V25 against a 10% limit. V28 has better LPIPS but weaker response to reversed turns. None cleared every criterion. Keep earlier checkpoints available. On the original window 5352, change went from 2.14 to 5.00 versus 11.36 in the recording, and the final pair increased from .76 to 4.07. The scene still loses structure by one second.

## Additional validation

V25, V30 and V31 were compared on 128 additional trajectories from the same match. The selector used a fixed random permutation, rejected overlapping targets in the same POV and kept a four-frame guard around previously scored targets from the 64, 256, 512 and fit-audit panels. It sampled from what remained without balancing the groups. This left 2 short, 20 medium, 68 long and 38 large-turn clips across nine rounds. This sample is weighted toward movement and has poor coverage of short travel. No official test clips were used.

| Model | Change | Final pair | Gap ↓ | Signed ↑ | Shifted | Static excess ↓ | 1 s MAE ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V25 | 5.19 | 3.52 | 12.21 | .159 | .042 | 2.22 | 25.37 | .324 |
| V30 | 10.59 | 10.16 | 7.16 | .181 | .039 | 6.42 | 25.85 | .352 |
| V31 | 10.04 | 9.33 | 7.64 | .184 | .039 | 5.91 | 25.88 | .355 |

Recorded change averaged 17.34. V31 improved change by 4.86 [4.52, 5.12], signed agreement by .025 [.016, .034], and reduced magnitude error by 4.57 [4.27, 4.84] versus V25. Intervals are 20,000 paired bootstrap draws of rounds within a single match. V31 still changes too little overall and changes too much in quiet areas. It has more accurate timing but worse perceptual distance and slightly higher endpoint MAE than V25. These results warrant further testing across matches and training seeds before changing the default.

On the historical 64, V31 mean latent error rose from .4057 to .4217 without movement keys, .4200 without camera input and .4192 with reversed yaw. Its latent temporal difference error actually fell when movement keys were removed (.4437 to .4132), another warning that small temporal errors can favor moving too little. Changing controls only in the last half left the first four predictions identical in the trained-checkpoint comparisons.

### Reproduce

Use the local V25 distribution checkpoint, prepared VAE and latent data, the V15 evaluation probe, and LPIPS dependencies from [ITERATIONS.md](ITERATIONS.md). The confirmation also requires the locked V25 512-window manifest. Existing runs can be evaluated with `--evaluate` instead of being retrained. Each training command below includes evaluation. The output directory is `data/audit/spatial-dreamer/`.

```powershell
$py = ".\.vae-venv\Scripts\python.exe"
& $py -m unittest test_motion test_v20
& $py experiment_v27.py
& $py experiment_v28.py
& $py experiment_v29.py
& $py experiment_v30.py
& $py experiment_v31.py
& $py compare_movement.py 27 28 29 30 31
& $py confirm_movement.py
& $py motion_review.py --compact --index 5352
& $py motion_review.py --v29 relations --v30 --v31
& $py preview_rollout.py --checkpoint data/checkpoints/video-v31-steady-27.pt --index 5352
```

The compact video compares V25, V31 and the decoded target. The slow version repeats frames four times for inspection. The standalone preview command supports any valid validation index. All inference uses recorded controls and four context frames. The frozen teachers and feature losses run during training only. No warp, flow, interpolation or future target is used to generate the prediction.
