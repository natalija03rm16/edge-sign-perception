# Edge Traffic-Sign Perception

A traffic-sign classifier taken through a complete edge-deployment pipeline: trained in PyTorch, exported to ONNX, quantized to INT8, compiled for a Qualcomm automotive NPU, and served by a multi-threaded C++ inference service with unit and end-to-end tests.

```
PyTorch training ──► ONNX (FP32) ──► static INT8 quantization (QDQ) ──┬──► Qualcomm AI Hub: QNN on SA8775P NPU
   (GTSRB, 43 classes)                                                └──► C++ service (ONNX Runtime, 3 threads)
```

## Results

GTSRB test set: 12,630 images, 43 classes. Laptop: Intel Core i5-1135G7, ONNX Runtime 1.29, 1 intra-op thread, batch size 1.

| Model | Runtime | Hardware | Test accuracy | Size | Latency p50 | Latency p95 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | Python, ONNX Runtime | Laptop CPU | 97.94% | 0.869 MB | 0.181 ms | 0.252 ms |
| INT8 | Python, ONNX Runtime | Laptop CPU | 97.89% | 0.248 MB | 0.105 ms | 0.119 ms |
| FP32 | C++ service | Laptop CPU | 97.94% | 0.869 MB | 0.176 ms | 0.182 ms |
| INT8 | C++ service | Laptop CPU | 97.90% | 0.248 MB | 0.107 ms | 0.130 ms |
| FP32 | ONNX Runtime | Qualcomm SA8775P, CPU | — | 0.869 MB | 0.257 ms | — |
| INT8 | ONNX Runtime + QNN EP | Qualcomm SA8775P, NPU | — | 0.248 MB | 0.231 ms | — |
| INT8 | QNN DLC | Qualcomm SA8775P, NPU | — | 0.248 MB | 0.219 ms | — |

- **Quantization:** 3.5× smaller and 1.7× faster on the laptop CPU, for a 0.05-point accuracy drop.
- **NPU placement:** compiled to Qualcomm's QNN format, all 17 layers run on the SA8775P NPU. Through ONNX Runtime's QNN execution provider, 16 run on the NPU and 2 (the float↔int8 conversions at the model's edges) fall back to the CPU.
- **NPU speed-up is small here** because the model is tiny (about 10 million multiply-accumulates per image): fixed per-inference overhead dominates over compute. Larger models are where the NPU pulls far ahead.
- **C++ service throughput:** 6,796 images/s with INT8, 5,343 images/s with FP32 (reader, inference and writer overlapped in separate threads).
- **Validation vs test accuracy:** validation reaches 99.9%, test 97.9%. GTSRB stores each physical sign as a track of ~30 consecutive frames, so near-duplicate frames end up on both sides of a random train/validation split; the separate test set is the honest number.
- Qualcomm latencies are AI Hub's measured inference times on a cloud-hosted SA8775P ADP (automotive development platform), random inputs.

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| Train | `training/train.py` | `models/model.pt`, `models/preprocess.json`, test accuracy, confusion matrix |
| Export | `export/export_onnx.py` | `models/model_fp32.onnx`, checked against PyTorch on 200 images |
| Quantize | `export/quantize.py` | `models/model_int8.onnx`, `results/python_cpu.json` |
| Profile on Qualcomm | `aihub/aihub_profile.py` | `results/aihub.json`, per-layer profiles in `results/aihub/` |
| Serve | `build/sign_service` | `results/predictions.csv`, `results/cpp_service.json` |

### Model

Small CNN, 209k parameters: three blocks of two 3×3 convolutions (16 → 32 → 64 channels) with BatchNorm, ReLU and 2×2 max-pooling, then two fully connected layers. Only operators that every edge runtime and NPU supports. Input 32×32 RGB, normalized to [-1, 1]. Trained 15 epochs with Adam and cosine learning-rate decay; augmentation with small rotations, shifts, scaling and brightness/contrast changes, without horizontal flips (a flipped "turn left" sign is a "turn right" sign).

### Quantization

Static post-training quantization with ONNX Runtime: QDQ format (the format Qualcomm's tooling expects), per-channel INT8 weights, UINT8 activations, calibrated on 500 validation images.

### C++ inference service

```
[reader] imread + preprocess ──queue──► [inference] ONNX Runtime ──queue──► [writer] results + statistics
```

- Three stages in separate threads, connected by a bounded, thread-safe queue (`std::mutex` + `std::condition_variable`) that provides back-pressure and clean shutdown via `close()`.
- Per-stage latency (p50 / p95 / p99) and end-to-end throughput, with warm-up runs excluded from the measurements.
- **Preprocessing matches training exactly.** torchvision resized the training images with Pillow's bilinear filter, which antialiases when shrinking; OpenCV's `resize` does not filter the same way. The service therefore implements Pillow's resampling algorithm (separable triangle filter, fixed-point arithmetic) and is bit-identical to Pillow on every pixel tested. It also converts OpenCV's BGR to the RGB order the model was trained on.

## Tests

- **Unit tests (GoogleTest, 13):** queue ordering, blocking when full, wake-up on close, no lost items with 4 producers and 3 consumers; BGR→RGB conversion, NCHW layout and normalization, Pillow-exact resize against reference values, config parsing.
- **End-to-end tests (pytest, 4):** run the service on the test images and check accuracy ≥ 97% for both models, ≥ 99% prediction agreement with the Python reference, and valid latency statistics.
- The unit tests also pass under AddressSanitizer and UndefinedBehaviorSanitizer (`-DENABLE_SANITIZERS=ON`).

## How to run

Ubuntu 24.04.

```bash
# System packages
sudo apt install -y build-essential cmake libopencv-dev libgtest-dev nlohmann-json3-dev

# Python environment
python3 -m venv ~/edge-venv && source ~/edge-venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnx onnxscript onnxruntime numpy pytest huggingface_hub pyarrow qai-hub

# ONNX Runtime C++ (same version as the Python package)
VER=$(python -c "import onnxruntime as o; print(o.__version__)")
mkdir -p third_party && cd third_party
wget https://github.com/microsoft/onnxruntime/releases/download/v$VER/onnxruntime-linux-x64-$VER.tgz
tar xzf onnxruntime-linux-x64-$VER.tgz && mv onnxruntime-linux-x64-$VER onnxruntime && cd ..

# Train, export, quantize
python training/train.py --epochs 15
python export/export_onnx.py
python export/quantize.py

# Profile on a Qualcomm device (needs a free AI Hub account: qai-hub configure --api_token <token>)
python aihub/aihub_profile.py --device "SA8775P ADP"

# Build and test the C++ service
cmake -S . -B build && cmake --build build -j
ctest --test-dir build
python export/dump_test_images.py
./build/sign_service --model models/model_int8.onnx --images data/test_images --labels data/test_images/labels.csv
pytest tests/e2e -v
```

The dataset (GTSRB) is downloaded automatically from the Hugging Face mirror `tanganke/gtsrb`.

## Repository layout

```
training/   train.py: dataset, model, training loop, evaluation
export/     ONNX export, INT8 quantization, test-image dump for the C++ service
aihub/      compile and profile on Qualcomm devices through Qualcomm AI Hub
service/    C++ inference service (include/, src/)
tests/      cpp/: GoogleTest unit tests, e2e/: pytest end-to-end tests
models/     ONNX models and preprocessing config
results/    measured numbers and device profiles
```
