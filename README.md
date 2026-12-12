# CS2 world-model data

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
