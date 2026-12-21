"""Export one second of open-loop predictions and a synchronized comparison."""
import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import torch
from PIL import Image, ImageDraw
from torch.utils.data import default_collate

from cs2_data import CS2Windows
from test_dreamer_detail import OUT, decode, load_vae
from train_v20 import ContinuousWorld, checkpoint, inputs


def write_video(path, frames):
    width, height = frames[0].size
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", "8",
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path)
    ], input=b"".join(frame.tobytes() for frame in frames), check=True)
    print(path)


@torch.inference_mode()
def export(path, index):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    kind = saved["model_kind"]
    if kind == "video_v26":
        from experiment_v26 import load
        model = load(saved["arm"], saved)
    elif kind in ("video_v32", "video_v33", "video_v34", "video_v35", "video_v36"):
        if kind == "video_v36":
            from experiment_v36 import initialize
        elif kind in ("video_v34", "video_v35"):
            from experiment_v34 import initialize
        else:
            from video_v32 import initialize
        model = initialize(saved, saved["arm"])
    elif kind in ("video_v20", "video_v25", "video_v27", "video_v28", "video_v29", "video_v30", "video_v31"):
        model = ContinuousWorld()
        model.load_state_dict(saved["ema"])
    else:
        raise ValueError("Choose a V20 or V25–V36 checkpoint")
    model.cuda().eval()
    batch = default_collate([CS2Windows("val", context=4, horizon=8)[index]])
    x = {k: v.cuda() for k, v in inputs(batch).items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(**x)[0]
    vae = load_vae()

    def frames(z):
        pixels = (255*decode(vae, z)).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(p) for p in pixels]

    predicted = frames(prediction)
    targets = frames(batch["target"][0].cuda())
    panels = []
    for i, (pred, target) in enumerate(zip(predicted, targets), 1):
        panel = Image.new("RGB", (448, 152), "#181818")
        draw = ImageDraw.Draw(panel)
        draw.text((6, 5), f"{kind[6:].upper()} {saved['arm']}  +{i*125} ms", fill="white")
        draw.text((230, 5), "Decoded target", fill="white")
        panel.paste(pred, (0, 24))
        panel.paste(target, (224, 24))
        panels.append(panel)
    OUT.mkdir(exist_ok=True, parents=True)
    name = f"{path.stem}-step{saved['step']}-val{index}"
    write_video(OUT/(name+".mp4"), predicted)
    write_video(OUT/(name+"-comparison.mp4"), panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=checkpoint("distribution", 25, 25))
    parser.add_argument("--index", type=int, default=5352)
    args = parser.parse_args()
    export(args.checkpoint, args.index)
