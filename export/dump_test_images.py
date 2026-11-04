"""Write GTSRB test images to disk for the C++ service, plus what Python predicts for them.

Usage (from the repository root):
    python export/dump_test_images.py              # all 12,630 test images
    python export/dump_test_images.py --count 500  # first 500 only

Writes data/test_images/
    *.png              original-size test images
    labels.csv         filename,label            (ground truth)
    python_preds.csv   filename,predicted        (FP32 ONNX model in Python: the reference for the C++ service)
"""

import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="data/test_images")
    parser.add_argument("--model", default="models/model_fp32.onnx")
    parser.add_argument("--count", type=int, default=0, help="0 = all test images")
    parser.add_argument("--fake", action="store_true", help="random data, for a quick smoke test")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, eval_tf = train.make_transforms()

    if args.fake:
        rng = np.random.default_rng(0)
        samples = []
        for i in range(args.count or 64):
            arr = rng.integers(0, 256, (rng.integers(25, 60), rng.integers(25, 60), 3), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            samples.append((buf.getvalue(), i % train.NUM_CLASSES))
    else:
        samples = train.read_parquet_split(train.download_gtsrb_hf(args.data_dir), "test")
        if args.count:
            samples = samples[: args.count]

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    with open(out / "labels.csv", "w", newline="") as fl, open(out / "python_preds.csv", "w", newline="") as fp:
        labels_csv, preds_csv = csv.writer(fl), csv.writer(fp)
        labels_csv.writerow(["filename", "label"])
        preds_csv.writerow(["filename", "predicted"])
        for i, (image_bytes, label) in enumerate(samples):
            name = f"{i:05d}.png"
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            image.save(out / name)  # PNG is lossless: C++ reads exactly these pixels
            x = eval_tf(image).unsqueeze(0).numpy()
            predicted = int(session.run(None, {"input": x})[0].argmax())
            labels_csv.writerow([name, label])
            preds_csv.writerow([name, predicted])

    print(f"Wrote {len(samples)} images, labels.csv and python_preds.csv to {out}")


if __name__ == "__main__":
    main()
