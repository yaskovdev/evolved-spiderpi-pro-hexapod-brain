"""Exp300: measure depth locally, without the floor masks, event labels or motion history."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from robot import approach_masks, floor_seg, mat_replay

MODEL_SHA256 = "c030d091f7bc81d6ae984b932f69cef5a28d1056f6b3993a5cfbd28c298a7ed5"
RANGES = mat_replay.CAPTURES.parent / "ranges-20261219"
CONTROLS = ("wall-0.5", "wall-0.75", "wall-1", "wall-1.5", "box-0.93", "lit-1", "wall-2.7", "open")
U, V = np.meshgrid(np.arange(2, 640, 4), np.arange(2, 480, 4))


class Indoor:
    def __init__(self, path):
        import onnxruntime

        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("not the registered fp32 Depth Anything V2 Metric Indoor Small export")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4
        self.net = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def measure(self, frame):
        if frame.shape != (480, 640, 3):
            raise ValueError("expected the original 640 by 480 view")
        rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((518, 392), Image.BILINEAR)
        x = (np.asarray(rgb, np.float32) / 255 - floor_seg.MEAN) / floor_seg.STD
        z = self.net.run(["predicted_depth"], {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0]
        mm = np.rint(1000 * cv2.resize(z, (640, 480), interpolation=cv2.INTER_LINEAR)[V, U])
        if not ((mm > 0) & (mm <= 20000)).all():
            raise ValueError("invalid indoor depth")
        return mm.astype(np.uint16)


def images(runs, logs):
    for name in CONTROLS:
        with np.load(RANGES / (name + ".npz"), allow_pickle=True) as film:
            for i, jpeg in enumerate(film["frames"][::4]):
                yield name, str(4 * i), jpeg
    for name, log in logs.items():
        for r in log:
            if r["frame_fresh"]:
                yield name, r["frame"], np.fromfile(approach_masks.frames(runs, name) / r["frame"], np.uint8)


def read(archive, name, frame):
    buf = archive.read(f"{name}/{frame}.png")
    mm = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if mm.dtype != np.uint16 or mm.shape != U.shape or not mm.all():
        raise ValueError(f"invalid depth for {name}/{frame}")
    return mm.astype(float) / 1000


def main(runs):
    cv2.setNumThreads(1)
    out = runs / "exp300"
    net = Indoor(out / "indoor.onnx")
    logs = json.loads((runs / "exp298/inputs.json").read_text())
    records, elapsed = [], []
    with ZipFile(out / "depth.zip", "w") as archive:
        for name, frame, jpeg in images(runs, logs):
            if not records or records[-1]["walk"] != name:
                print(len(records), name, flush=True)
            bgr = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
            start = time.monotonic()
            mm = net.measure(bgr)
            elapsed.append(time.monotonic() - start)
            ok, png = cv2.imencode(".png", mm, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok:
                raise ValueError(f"could not encode {name}/{frame}")
            archive.writestr(f"{name}/{frame}.png", png.tobytes())
            records.append(dict(walk=name, frame=frame, jpeg_sha256=hashlib.sha256(jpeg).hexdigest()))
        if len(set(archive.namelist())) != 132 + 947:
            raise ValueError("incomplete control or walk images")
    mat_replay.write(out / "images.tsv", records)
    print(len(records), "frames, median and p90 s per image:", np.percentile(elapsed, [50, 90]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    main(parser.parse_args().runs)
