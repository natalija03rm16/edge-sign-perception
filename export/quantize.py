"""Quantize the ONNX model to INT8 and compare it with FP32.

Usage (from the repository root):
    python export/quantize.py

Reads  models/model_fp32.onnx
Writes models/model_int8.onnx   (QDQ format: the format Qualcomm's NPU tooling expects)
       results/python_cpu.json (accuracy, size and latency of both models)

Static quantization = weights AND activations become 8-bit integers. To choose how real numbers map to
integers for each activation, the model is first run on a few hundred real images (calibration) and the
observed value ranges are recorded.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train  # noqa: E402


class ImageReader(CalibrationDataReader):
    """Feeds calibration images to the quantizer one at a time."""

    def __init__(self, dataset, count):
        self.items = iter(range(min(count, len(dataset))))
        self.dataset = dataset

    def get_next(self):
        i = next(self.items, None)
        if i is None:
            return None
        image = self.dataset[i][0].unsqueeze(0).numpy()  # shape 1x3x32x32
        return {"input": image}


def accuracy(session, dataset, batch=256):
    correct = 0
    for start in range(0, len(dataset), batch):
        items = [dataset[i] for i in range(start, min(start + batch, len(dataset)))]
        images = np.stack([x.numpy() for x, _ in items])
        labels = np.array([y for _, y in items])
        logits = session.run(["logits"], {"input": images})[0]
        correct += (logits.argmax(1) == labels).sum()
    return 100.0 * correct / len(dataset)


def latency_ms(session, image, warmup=50, runs=1000):
    """Single-image latency: what a camera pipeline sees per frame."""
    for _ in range(warmup):  # first calls are slower (memory allocation, caches)
        session.run(["logits"], {"input": image})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(["logits"], {"input": image})
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def make_session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads  # fixed thread count, so runs are comparable
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", default="models/model_fp32.onnx")
    parser.add_argument("--int8", default="models/model_int8.onnx")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--calib-images", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fake", action="store_true", help="random data, for a quick smoke test")
    args = parser.parse_args()

    _, val_set, test_set = train.load_data(args.data_dir, "hf", args.fake, 0.1, 0)

    # 1. Clean up the graph (shape inference, constant folding) so the quantizer sees every tensor's shape.
    prep = str(Path(args.fp32).with_name("model_fp32_prep.onnx"))
    quant_pre_process(args.fp32, prep)

    # 2. Calibrate on validation images (never on test images) and write the INT8 model.
    quantize_static(
        prep, args.int8, ImageReader(val_set, args.calib_images),
        quant_format=QuantFormat.QDQ,      # QuantizeLinear/DequantizeLinear pairs around each op
        per_channel=True,                  # separate scale per conv filter: less accuracy loss
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    Path(prep).unlink()
    print(f"Wrote {args.int8}")

    # 3. Compare FP32 and INT8 on the full test set and on single-image latency.
    image = test_set[0][0].unsqueeze(0).numpy()
    results = {}
    for name, path in [("fp32", args.fp32), ("int8", args.int8)]:
        session = make_session(path, args.threads)
        acc = accuracy(session, test_set)
        p50, p95 = latency_ms(session, image)
        size = Path(path).stat().st_size / 1e6
        results[name] = {"accuracy_pct": round(acc, 2), "size_mb": round(size, 3),
                         "latency_p50_ms": round(p50, 4), "latency_p95_ms": round(p95, 4)}

    print(f"\n{'model':6} {'accuracy':>9} {'size':>9} {'p50':>10} {'p95':>10}   (CPU, {args.threads} thread)")
    for name, r in results.items():
        print(f"{name:6} {r['accuracy_pct']:8.2f}% {r['size_mb']:7.3f}MB "
              f"{r['latency_p50_ms']:8.4f}ms {r['latency_p95_ms']:8.4f}ms")
    f, q = results["fp32"], results["int8"]
    print(f"\nINT8 vs FP32: {f['size_mb'] / q['size_mb']:.1f}x smaller, "
          f"{f['latency_p50_ms'] / q['latency_p50_ms']:.2f}x faster (p50), "
          f"accuracy change {q['accuracy_pct'] - f['accuracy_pct']:+.2f} points")

    Path("results").mkdir(exist_ok=True)
    with open("results/python_cpu.json", "w") as fh:
        json.dump({"threads": args.threads, "test_images": len(test_set), **results}, fh, indent=2)
    print("Saved results/python_cpu.json")


if __name__ == "__main__":
    main()
