# Scene structure after V31

The goal is to keep the scene recognizable during sustained motion. We use decoded image measurements since no reference depth or camera calibration is assumed. Results are image-space proxies. They do not establish 3D correctness.

## V32 design and decision rule

V31 keeps predicting from its own outputs. V32 adds a branch that reads the same four real observations in parallel for each requested horizon, so errors from earlier predictions cannot enter that branch. It compresses the scene into 4×7 features, modulates them with controls, and injects learned features inside the full-resolution recurrent update. Every new projection starts with zero influence on V31. No flow, warping or image resampling. This differs from the V24 layout label and the V26 memory attention tests.

Both arms use the current command and time step. **Instant** duplicates the current orientation change and button vector. **Prefix** also sees cumulative orientation change and the fraction of steps each button was held through the current edge. The original dynamics stay frozen. Both arms have 364,320 new trainable parameters and start from the same V31 weights. The loss combines latent forecasting, the V27 movement loss and cosine distance between gradients of pooled latent features.

For the 64 historical validation clips, calculate gradients of the decoded grayscale image after 16×16 average pooling. Measure the cosine between predicted and target gradients at steps 5–8, along with absolute gradient error. Larger cosine and lower error correspond to more accurate layout boundaries. Also report the 30 long-travel clips. The primary target is at least +.02 late alignment over V31 and improvement on long travel. Require no increase in layout error, at most 2% higher endpoint error, at least 95% of V31's signed motion agreement and 90% of its change magnitude. Check quiet-region flicker, turn response and LPIPS before recommending a candidate. These are screening thresholds on a reused validation match.
