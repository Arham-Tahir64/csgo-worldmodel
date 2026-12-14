# V27 motion experiments

The original V25 forecast on validation window 5352 changed by 2.14 RGB levels per step before video compression, while the recorded sequence decoded through the same VAE changed by 11.36. Movement and view controls were present. The final pair of exported frames differed by less than one level on average.

Start at V25 distribution step 5,000. Keep the encoder and readout fixed and fine-tune recurrent dynamics and action conditioning on the same 32,768 training windows with seed 27, batch four. Control uses the existing latent objective. Motion adds a loss on regional change magnitude, signed changes at two resolutions, and displacement from the last observation. Both use all eight predictions without observation resets. These tests use no spatial warping, flow or prediction-time future images.

### Screening criteria

On the 64 historical validation windows compare seven consecutive changes between predictions. Measure the gap in magnitude from the decoded target and the signed similarity of 8×8 pooled changes, with a one-frame temporal shift as a negative control. Magnitude alone can reward noise. Check excess change on near-static regions, endpoint error, LPIPS and turn reversal separately. The existing reader scores 82 large single-step turns across a 256-window panel. Track 5352 separately without selecting checkpoints from that example.

Aim for at least 20% more change than V25, lower absolute magnitude error and better signed similarity than V25 and the matched continuation. Require real timing to beat shifted timing. Flag static excess above V10's 4.35, more than 5% worse endpoint error or more than 10% worse LPIPS than V25, and any decline in successful paired large-turn reversals. Treat this as an exploratory screen within the validation match. The earlier confirmation panel has already been used.
