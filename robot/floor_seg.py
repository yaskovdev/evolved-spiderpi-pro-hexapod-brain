#!/usr/bin/env python3
"""
A learned floor for the claw camera's rays (wiki Robot sessions, the Ranges session): SegFormer-b0 trained on ADE20K
(nvidia/segformer-b0-finetuned-ade-512-512, 3.7 M parameters) tells the floor (ADE20K's floor and rug) in a frame; the
colour model of robot/eyes_video.py adds the floor nearer than BAND m, which SegFormer misses where it is overexposed by
the claws; and the rays bridge gaps in the floor up to GAP px (a seam, a reflection). It runs with ONNX Runtime, so the
robot needs neither torch nor transformers. The weights come under NVIDIA's SegFormer licence (non-commercial use
only), so they are not in the repository: export them once (downloads them from Hugging Face; needs transformers and
onnx):

    python robot/floor_seg.py export [MODEL]

The exported model gives the floor's margin at a quarter of its input's size: its best floor class's logit less the best
other class's. Floor is where the margin, upsampled to the frame, is above 0 (the bench upsampled the 150 logits and
took the largest instead: about 50 times the work for the same rays).
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eyes_video  # noqa: E402

NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
MODEL = Path(__file__).resolve().parent / "models" / "segformer-b0-floor.onnx"
FLOOR = (3, 28)  # ADE20K's floor and rug
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# The side of the square the frame is squeezed into for SegFormer (px): 256 is as good as 512 on the Ranges films and
# takes a quarter of the time (0.021 against 0.079 s a frame on 4 threads of the Mac).
SIZE = 256
# The colour model's floor counts nearer than this (m), and the rays bridge gaps in the floor up to GAP px: both set on
# the Ranges session's still films.
BAND = 0.8
GAP = 8


class FloorSeg:
    """SegFormer's floor in a frame (BGR, as OpenCV reads it)."""

    def __init__(self, model=MODEL, size=SIZE, threads=4):
        import onnxruntime

        if not Path(model).exists():
            raise SystemExit(f"{model} is missing: python robot/floor_seg.py export")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.size = size

    def margin(self, frame):
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((self.size, self.size), Image.BILINEAR)
        x = ((np.asarray(rgb, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.session.run(None, {"pixels": x})[0][0, 0]
        return cv2.resize(out, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

    def mask(self, frame):
        return (self.margin(frame) > 0).astype(np.uint8)


class Learned:
    """The floor for eyes_video.rays: SegFormer's, and the colour model's (the film's, from beside the claws) nearer
    than band m from the camera's height h."""

    def __init__(self, frames, seg=None, band=BAND, gap=GAP, h=0.39):
        self.seg = seg or FloorSeg()
        self.colour = eyes_video.floor_model(frames)
        self.band, self.gap, self.h = band, gap, h

    def mask(self, frame, pitch):
        m = self.seg.mask(frame)
        near = int(eyes_video.CY + eyes_video.F * math.tan(math.atan(self.h / self.band) - pitch))
        colour = eyes_video.floor_mask(frame, self.colour)
        colour[:max(near, 0)] = 0
        return m | colour


def export(out=MODEL):
    """Writes SegFormer's floor margin as ONNX (opset 17; any input size divisible by 32)."""
    import torch
    from transformers import SegformerForSemanticSegmentation

    net = SegformerForSemanticSegmentation.from_pretrained(NAME).eval().requires_grad_(False)
    floor = torch.tensor(FLOOR)
    other = torch.tensor([k for k in range(net.config.num_labels) if k not in FLOOR])

    class Margin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, pixels):
            logits = self.net(pixel_values=pixels).logits
            return logits[:, floor].amax(1, keepdim=True) - logits[:, other].amax(1, keepdim=True)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Margin().eval(), torch.zeros(1, 3, SIZE, SIZE), str(out), input_names=["pixels"],
                      output_names=["margin"], opset_version=17, dynamo=False,
                      dynamic_axes={"pixels": {2: "height", 3: "width"}, "margin": {2: "rows", 3: "columns"}})
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        export(*sys.argv[2:3])
    else:
        print(__doc__)
