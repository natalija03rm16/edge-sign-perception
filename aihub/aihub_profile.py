"""Usage (from the repository root):
    python aihub/aihub_profile.py --list-devices          # show which devices can be used
    python aihub/aihub_profile.py                         # default device: Dragonwing RB3 Gen 2 Vision Kit
    python aihub/aihub_profile.py --device "<name from the list>"

Runs three jobs on the device and waits for them (usually a few minutes each):
    1. FP32 ONNX on the CPU                          baseline
    2. INT8 ONNX through ONNX Runtime's QNN EP       NPU via ONNX Runtime
    3. INT8 compiled to a QNN DLC                    Qualcomm's native QNN format (skip with --no-qnn-native)

Writes results/day1_aihub.json and the full per-layer profiles to results/aihub/.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import onnx
import qai_hub as hub


def fix_batch_to_one(src: str, dst: str):
    """The device runtimes want fixed input shapes; our ONNX files have a dynamic batch dimension."""
    subprocess.run([sys.executable, "-m", "onnxruntime.tools.make_dynamic_shape_fixed",
                    "--dim_param", "batch", "--dim_value", "1", src, dst], check=True)

    # Shape inference also wrote the graph's input/output tensors into value_info. ONNX Runtime ignores
    # the duplicate, but Qualcomm's QNN compiler rejects it ("occur in value_info but also in model IO").
    model = onnx.load(dst)
    io_names = {t.name for t in list(model.graph.input) + list(model.graph.output)}
    keep = [v for v in model.graph.value_info if v.name not in io_names]
    del model.graph.value_info[:]
    model.graph.value_info.extend(keep)
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def summarize(profile: dict) -> dict:
    """Pull the headline numbers out of an AI Hub profile."""
    summary = profile["execution_summary"]
    units = {}
    for layer in profile.get("execution_detail", []):
        units[layer["compute_unit"]] = units.get(layer["compute_unit"], 0) + 1
    peak = summary.get("estimated_inference_peak_memory")
    return {
        "latency_ms": summary["estimated_inference_time"] / 1000,  # AI Hub reports microseconds
        "peak_memory_mb": round(peak / 1024 / 1024, 2) if isinstance(peak, (int, float)) else None,
        "layers_per_compute_unit": units,  # e.g. {"NPU": 12} = every layer ran on the NPU
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="Dragonwing RB3 Gen 2 Vision Kit")
    parser.add_argument("--fp32", default="models/model_fp32.onnx")
    parser.add_argument("--int8", default="models/model_int8.onnx")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--no-qnn-native", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        for d in hub.get_devices():
            chipset = next((a for a in d.attributes if a.startswith("chipset:")), "")
            print(f"{d.name:55} {d.os:12} {chipset}")
        return

    device = hub.Device(args.device)
    out_dir = Path("results/aihub")
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_fixed, int8_fixed = str(out_dir / "fp32_static.onnx"), str(out_dir / "int8_static.onnx")
    fix_batch_to_one(args.fp32, fp32_fixed)
    fix_batch_to_one(args.int8, int8_fixed)

    # profile=True: besides running the model, record timing and which compute unit ran each layer.
    jobs = {
        "fp32_cpu": hub.submit_inference_job(model=fp32_fixed, device=device, name="sign-fp32-cpu",
                                             options="--compute_unit cpu", profile=True),
        "int8_npu_onnx_qnn_ep": hub.submit_inference_job(model=int8_fixed, device=device, name="sign-int8-qnn-ep",
                                                         options="--onnx_execution_providers=qnn", profile=True),
    }
    if not args.no_qnn_native:
        try:
            compile_job = hub.submit_compile_job(model=int8_fixed, device=device, name="sign-int8-qnn-compile",
                                                 options="--target_runtime qnn_dlc")
            print(f"compile job: {compile_job.url}")
            target = compile_job.get_target_model()  # waits for the compile to finish
        except Exception as e:  # one failing path should not stop the other two
            print(f"QNN compile could not be submitted: {e}")
            target = None
        if target is None:
            print("QNN compile failed - see the compile job page; continuing with the other two.")
        else:
            jobs["int8_npu_qnn_dlc"] = hub.submit_inference_job(model=target, device=device,
                                                                name="sign-int8-qnn-dlc", profile=True)

    for name, job in jobs.items():
        print(f"{name:22} {job.url}")
    print("Waiting for the device to finish (a few minutes per job)...\n")

    results = {"device": args.device}
    for name, job in jobs.items():
        status = job.wait()
        if not status.success:
            print(f"{name:22} FAILED: {status.message}")
            results[name] = {"failed": status.message, "url": job.url}
            continue
        profile = job.download_profile()
        with open(out_dir / f"{name}_profile.json", "w") as fh:
            json.dump(profile, fh, indent=2, default=str)
        results[name] = {**summarize(profile), "url": job.url}
        r = results[name]
        print(f"{name:22} {r['latency_ms']:8.3f} ms   peak {r['peak_memory_mb']} MB   "
              f"layers {r['layers_per_compute_unit']}")

    with open("results/day1_aihub.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nSaved results/day1_aihub.json and per-layer profiles in results/aihub/")


if __name__ == "__main__":
    main()
