"""Reference point-prompted MobileSAM masks via Ultralytics.

Used to compare the native ONNX SAM pipeline against the legacy Python
ecosystem on the same image and point prompt.

    python benchmarks/tools/sam_reference.py IMAGE --point 640,360 --output-dir .workspace/sam-ref
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--point", default="640,360", help="x,y in source pixels")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    from ultralytics import SAM

    x, y = (float(v) for v in args.point.split(","))
    model = SAM("mobile_sam.pt")
    results = model(args.image, points=[x, y], labels=[1], verbose=False)
    result = results[0]
    if result.masks is None or len(result.masks) == 0:
        print("no masks returned")
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = result.masks.data.cpu().numpy()
    height, width = result.orig_shape
    for index, raw in enumerate(data):
        mask = (raw > 0.5).astype(np.uint8) * 255
        if mask.shape != (height, width):
            mask = np.array(
                Image.fromarray(mask).resize((width, height), Image.NEAREST)
            )
        path = out_dir / f"reference_mask_{index}.png"
        Image.fromarray(mask).save(path)
        print(f"mask {index}: area={int((mask > 0).sum())} path={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
