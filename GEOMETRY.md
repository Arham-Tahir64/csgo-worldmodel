# Scene structure after V31

The goal is to keep the scene recognizable during sustained motion. We use decoded image measurements since no reference depth or camera calibration is assumed. Results are image-space proxies. They do not establish 3D correctness.

## V32 design and decision rule

V31 keeps predicting from its own outputs. V32 adds a branch that reads the same four real observations in parallel for each requested horizon, so errors from earlier predictions cannot enter that branch. It compresses the scene into 4×7 features, modulates them with controls, and injects learned features inside the full-resolution recurrent update. Every new projection starts with zero influence on V31. No flow, warping or image resampling. This differs from the V24 layout label and the V26 memory attention tests.

Both arms use the current command and time step. **Instant** duplicates the current orientation change and button vector. **Prefix** also sees cumulative orientation change and the fraction of steps each button was held through the current edge. The original dynamics stay frozen. Both arms have 364,320 new trainable parameters and start from the same V31 weights. The loss combines latent forecasting, the V27 movement loss and cosine distance between gradients of pooled latent features.

For the 64 historical validation clips, calculate gradients of the decoded grayscale image after 16×16 average pooling. Measure the cosine between predicted and target gradients at steps 5–8, along with absolute gradient error. Larger cosine and lower error correspond to more accurate layout boundaries. Also report the 30 long-travel clips. The primary target is at least +.02 late alignment over V31 and improvement on long travel. Require no increase in layout error, at most 2% higher endpoint error, at least 95% of V31's signed motion agreement and 90% of its change magnitude. Check quiet-region flicker, turn response and LPIPS before recommending a candidate. These are screening thresholds on a reused validation match.

## What changed after V32

All seven runs started with frozen V31 steady at step 5,000. Each run saw the same 5,000 batches of four sampled with replacement from the same 32,768 training windows, using seed 32. Both training and inference use four real context frames and eight steps of recorded controls. There are no real future frames, future positions or shifts applied to predictions. Training targets enter through the losses only.

- V33 used the prefix branch with a new loss on 8×14 luminance gradients. A small CNN approximates the frozen VAE followed by grayscale averaging and pooling. It trained on 2,048 images from 128 training windows, half V31 predictions and half target latents. On the 64 validation windows its luminance MAE was 2.78 for targets and 2.51 for predictions on a 0–255 scale. Gradient cosines were .968 and .980. The model passed the preset checks of MAE below 5 and cosine above .90. The evaluation always decodes through the VAE.
- V34 **before** placed the scene features before the original control modulation and activation. V34 **protected** additionally penalized changes to V31's feature relationships across time, with greater weight on turns, and increased the weight of late layout alignment. These last two changes were tested together. The V31 teacher only runs during training.
- V35 **temporal** added a loss on how the same boundary gradients change over one and four forecast steps. It compares signed changes between predictions. It gives no credit for the initial jump from the last observation.
- V36 **local** tested whether applying the same control modulation across the whole scene was limiting V35. It adds 65,408 parameters to generate local gain and bias on a 4×7 grid, beginning with zero contribution. It uses the V35 loss. Total parameters rose from 896,764 in V31 to 1,261,084 in V32–V35 and 1,326,492 in V36.

All screens compare the moving average weights at step 5,000. Changing yaw only in the second half of a rollout must leave the first four predictions bitwise unchanged and affect the remaining predictions. The paired turn check uses the existing direction probe on 82 large turns in 256 windows. It counts successful detection for both the recorded and reversed inputs. It measures control sensitivity, with no ground truth for the reversed view.

## Historical 64-window screen

Late measures alignment at steps 5–8. Long restricts that metric to travel of at least 100 units. Layout is the mean absolute error in pooled gradients at those same steps. Change and signed are measured only over the seven transitions inside the forecast. See [movement metrics](MOTION.md) for definitions. Pairs is out of 82.

| Model | Late ↑ | Long ↑ | Layout ↓ | Change | Signed ↑ | Static excess ↓ | 1 s MAE ↓ | LPIPS ↓ | Pairs ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V31 | 0.5695 | 0.4394 | 11.7533 | 8.2207 | 0.1938 | 4.2260 | 25.9219 | 0.2992 | 55 |
| V32 instant | 0.5803 | 0.4552 | 11.5274 | 7.5925 | 0.1838 | 3.8044 | 26.1104 | 0.3148 | 48 |
| V32 prefix | 0.5812 | 0.4573 | 11.5186 | 7.5934 | 0.1834 | 3.8022 | 26.1753 | 0.3141 | 44 |
| V33 luminance | 0.5857 | 0.4657 | 11.5018 | 7.5361 | 0.1838 | 3.7628 | 26.1592 | 0.3134 | 42 |
| V34 before | 0.5819 | 0.4575 | 11.5043 | 7.5816 | 0.1883 | 3.7970 | 26.2552 | 0.3109 | 44 |
| V34 protected | 0.5825 | 0.4621 | 11.5975 | 8.0052 | 0.1917 | 4.1225 | 26.0017 | 0.3008 | 51 |
| V35 temporal | 0.5798 | 0.4591 | 11.6541 | 8.1270 | 0.1969 | 4.1695 | 25.9989 | 0.2999 | 51 |
| V36 local | 0.5806 | 0.4594 | 11.6607 | 8.1227 | 0.1972 | 4.1595 | 25.9947 | 0.3000 | 52 |

No run reached the required .58947. V33 had the best alignment, yet lost 13 paired turns and lowered signed motion by just over 5%. The protected branch recovered nine of those turns. V35 and V36 recovered signed motion. Their difference in late alignment was less than .001. Adding spatially varying control response yielded little on this budget. No version improved mean endpoint MAE or LPIPS on this screen.

Window 5352 improved from 5.00 RGB levels of change per step with V31 to 5.55 with V36. Its final pair improved from 4.07 to 5.09. The decoded recording averaged 11.36 for this window. The gain on this example does not generalize to the average change across all 64 clips. In the one-second grids the car and wall boundaries are still indistinct and large turns can collapse into patches of color.

Training ran serially on the RTX 4060. The seven runs took 48–85 seconds each in the measured training loops, about 425 seconds total for 35,000 updates. Peak PyTorch reserved memory during the loops was 1,618 MiB. This excludes dataset construction time, fitting the luminance model, decoding for evaluation, driver memory and desktop use.

## Follow-up on the 128 movement windows

We reused the [V31 movement panel](MOTION.md) from the same validation match. Its targets are disjoint from the historic screen within each point of view. Of these, 102 reach 100 units of travel, including some labeled as turns. The panel covers nine rounds. Recorded change averaged 17.34. No official test clips were used.

| Model | Late ↑ | Long ↑ | Layout ↓ | Change | Signed ↑ | Static excess ↓ | 1 s MAE ↓ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V31 | .4996 | .4559 | 13.664 | 10.04 | .1836 | 5.91 | 25.88 | .3546 |
| V33 | .5155 | .4749 | 13.321 | 8.69 | .1794 | 4.87 | 25.72 | .3729 |
| V34 protected | .5150 | .4737 | 13.418 | 9.59 | .1800 | 5.64 | 25.57 | .3547 |
| V35 | .5135 | .4716 | 13.477 | 9.75 | .1856 | 5.68 | 25.55 | .3538 |
| V36 | .5136 | .4716 | 13.475 | 9.76 | .1858 | 5.68 | 25.55 | .3537 |

Paired 95% intervals use 20,000 resamples of whole rounds, keeping the same clips together for every model. V36 gained .0140 late alignment over V31, with an interval of +.0091 to +.0182. The change in signed agreement was +.0022 (−.0009 to +.0059) and endpoint MAE changed by −.34 (−1.04 to +.03). Both intervals include zero. Frame change fell by .28 (−.39 to −.21). Quiet-region excess fell too, but the mean absolute error in movement magnitude grew from 7.64 to 7.80. These are exploratory intervals within one match and one training seed.

**Decision.** Keep V31 as the motion reference. V35 is the smaller candidate for further work on scene structure. V36 offers almost identical results with more parameters. The evidence supports a modest gain in coarse layout. It does not establish an improvement in movement or a solution to blurry turns.

**Next experiment.** Test whether the frozen recurrent update discards recoverable structure. Fit a small diagnostic head to predict coarse target gradients from frozen V35 scene features alone, recurrent state alone, and both together on the same training windows. Score all three on the same validation clips by horizon and turn size. If the combined features beat state alone by at least .02 late alignment, test direct learned readout from those features. If neither representation preserves layout, prioritize changing the state dynamics or available observation history. Keep the same movement and turn checks.

## Reproduce locally

Use the existing cached data, V31 steady checkpoint, V15 turn probe, local VAE and perceptual weights. For a new run with no V32–V36 outputs, execute the following in PowerShell. Each training script also evaluates its checkpoints. Existing checkpoints are protected against overwrite. To score saved runs again add `--evaluate` to the experiment commands and skip proxy fitting.

```powershell
$python = ".\.vae-venv\Scripts\python.exe"
& $python -m unittest discover
& $python experiment_v32.py
& $python layout_proxy.py
& $python experiment_v33.py
& $python experiment_v34.py
& $python experiment_v35.py
& $python experiment_v36.py
& $python geometry_review.py
```

The full review uses the reserved window manifest from `screen.py`. With the checkpoints already present, the following command only exports the videos. It compares V31, V34 protected, V35, V36 and the decoded recording on clips 5352 and 0. The files are under `data/audit/spatial-dreamer/`. Each normal clip contains eight predicted frames at 8 fps. The slow comparisons repeat each frame four times. Checkpoints, videos and raw reports remain local.

```powershell
.\.vae-venv\Scripts\python.exe geometry_review.py --previews-only
```
