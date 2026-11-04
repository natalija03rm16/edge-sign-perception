"""Convert the trained PyTorch model to ONNX and check that both give the same answers.

Usage (from the repository root):
    python export/export_onnx.py

Reads  models/model.pt
Writes models/model_fp32.onnx
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train  # noqa: E402  (SmallCNN, load_data and constants)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/model.pt")
    parser.add_argument("--out", default="models/model_fp32.onnx")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--check-images", type=int, default=200)
    parser.add_argument("--fake", action="store_true", help="random data, for a quick smoke test")
    args = parser.parse_args()

    model = train.SmallCNN()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()  # inference mode: Dropout off, BatchNorm uses its learned statistics

    # The exporter runs the model once on an example input and records every operation it performs.
    # Batch size is left dynamic so the same file works for 1 image or 64 at once.
    dummy = torch.zeros(1, 3, train.IMG_SIZE, train.IMG_SIZE)
    torch.onnx.export(
        model, (dummy,), args.out,
        input_names=["input"], output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", max=256)}},
        opset_version=18, dynamo=True,
        external_data=False,  # keep weights inside the .onnx file (one file is easier to move to a device)
    )
    print(f"Exported {args.out}  ({Path(args.out).stat().st_size / 1e6:.2f} MB)")

    # Check: same images through PyTorch and through ONNX Runtime must give (almost) the same numbers.
    _, val_set, _ = train.load_data(args.data_dir, "hf", args.fake, 0.1, 0)
    n = min(args.check_images, len(val_set))
    images = torch.stack([val_set[i][0] for i in range(n)])

    with torch.no_grad():
        torch_out = model(images).numpy()
    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    onnx_out = session.run(["logits"], {"input": images.numpy()})[0]

    max_diff = np.abs(torch_out - onnx_out).max()
    same_top1 = (torch_out.argmax(1) == onnx_out.argmax(1)).mean() * 100
    print(f"Check on {n} images: max |PyTorch - ONNX| = {max_diff:.2e}, same predicted class: {same_top1:.1f}%")
    np.testing.assert_allclose(torch_out, onnx_out, rtol=1e-3, atol=1e-4)
    print("OK: ONNX model matches PyTorch.")


if __name__ == "__main__":
    main()
