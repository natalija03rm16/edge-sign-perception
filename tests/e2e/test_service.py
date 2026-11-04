"""End-to-end test: run the C++ service on real test images and check it against ground truth and Python.

Prerequisites (from the repository root):
    cmake -S . -B build && cmake --build build -j
    python export/dump_test_images.py --count 2000

Run:
    pytest tests/e2e -v
"""

import csv
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "build" / "sign_service"
IMAGES = ROOT / "data" / "test_images"

MIN_ACCURACY = {"model_fp32.onnx": 97.0, "model_int8.onnx": 97.0}
MIN_AGREEMENT_WITH_PYTHON = 99.0  # % of images where C++ and Python predict the same class


def read_csv(path, key, value):
    with open(path) as f:
        return {row[key]: int(row[value]) for row in csv.DictReader(f)}


@pytest.fixture(scope="module", autouse=True)
def prerequisites():
    if not BINARY.exists():
        pytest.skip("build the service first: cmake -S . -B build && cmake --build build -j")
    if not (IMAGES / "labels.csv").exists():
        pytest.skip("dump test images first: python export/dump_test_images.py --count 2000")


def run_service(model, tmp_path):
    out, summary = tmp_path / "preds.csv", tmp_path / "summary.json"
    result = subprocess.run(
        [str(BINARY), "--model", str(ROOT / "models" / model), "--images", str(IMAGES),
         "--labels", str(IMAGES / "labels.csv"), "--config", str(ROOT / "models" / "preprocess.json"),
         "--out", str(out), "--summary", str(summary)],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return read_csv(out, "filename", "predicted"), json.loads(summary.read_text())


@pytest.mark.parametrize("model", ["model_fp32.onnx", "model_int8.onnx"])
def test_accuracy_above_threshold(model, tmp_path):
    preds, summary = run_service(model, tmp_path)
    labels = read_csv(IMAGES / "labels.csv", "filename", "label")
    assert len(preds) == len(labels), "service must output one prediction per image"
    assert summary["accuracy_pct"] >= MIN_ACCURACY[model]


def test_cpp_matches_python(tmp_path):
    """Same FP32 model, same images: C++ preprocessing must give the same answers as Python's."""
    preds, _ = run_service("model_fp32.onnx", tmp_path)
    reference = read_csv(IMAGES / "python_preds.csv", "filename", "predicted")
    same = sum(preds[name] == cls for name, cls in reference.items())
    agreement = 100.0 * same / len(reference)
    assert agreement >= MIN_AGREEMENT_WITH_PYTHON, f"only {agreement:.2f}% agreement with Python"


def test_summary_has_latency_stats(tmp_path):
    _, summary = run_service("model_int8.onnx", tmp_path)
    for stage in ("preprocess", "inference", "end_to_end"):
        assert 0 < summary[stage]["p50_ms"] <= summary[stage]["p95_ms"] <= summary[stage]["p99_ms"]
    assert summary["throughput_fps"] > 0
