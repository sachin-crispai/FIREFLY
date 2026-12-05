# eye/export_bench.py
import sys
import time
import json
import pathlib
import numpy as np
import torch
import onnx
import onnxruntime as ort

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import flyeye

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "out" / "runs"
ONNX_DIR = HERE / "out" / "onnx"
ONNX_DIR.mkdir(exist_ok=True)
DEVICE_JSON = HERE / "out" / "device.json"

def get_model_class(tag):
    if tag.startswith("flyeye"):
        return flyeye.FlyEye
    elif tag.startswith("rewired"):
        seed = int(tag.split("-s")[1].split("-")[0])
        return lambda: flyeye.FlyEye(rewire_seed=1000 + seed)
    elif tag.startswith("cnn"):
        return flyeye.TinyCNN
    else:
        raise ValueError(f"Unknown model type for tag: {tag}")

def load_model(tag):
    model_class = get_model_class(tag)
    m = model_class()
    state_dict = torch.load(RUNS / f"{tag}.pt", map_location="cpu")
    m.load_state_dict(state_dict)
    m.eval()
    return m

def export_onnx(model, tag):
    path = ONNX_DIR / f"{tag}.onnx"
    try:
        dummy_input = torch.rand(1, 20, 24, 24)
        torch.onnx.export(
            model,
            dummy_input,
            path,
            input_names=["clip"],
            output_names=["logits"],
            opset_version=17,
            dynamo=False, dynamic_axes={"clip": {0: "b"}, "logits": {0: "b"}}
        )
        return None
    except Exception as e:
        return str(e)

def check_numerical_agreement(model, tag):
    path = ONNX_DIR / f"{tag}.onnx"
    ort_session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    dummy_input = np.random.rand(8, 20, 24, 24).astype(np.float32)
    with torch.no_grad():
        torch_output = model(torch.from_numpy(dummy_input)).numpy()
    onnx_output = ort_session.run(["logits"], {"clip": dummy_input})[0]
    max_diff = np.max(np.abs(torch_output - onnx_output))
    return max_diff

def benchmark_latency(model, tag):
    path = ONNX_DIR / f"{tag}.onnx"
    torch.set_num_threads(1)
    device = torch.device("cpu")
    
    # Torch CPU
    model = model.to(device)
    dummy_input = torch.rand(1, 20, 24, 24, device=device)
    times = []
    for it in range(20 + 200):
        start = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy_input)
        end = time.perf_counter()
        if it >= 20:
            times.append((end - start) * 1000)
    torch_times = np.array(times)
    
    # ONNX CPU
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    ort_session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    dummy_input = np.random.rand(1, 20, 24, 24).astype(np.float32)
    times = []
    for it in range(20 + 200):
        start = time.perf_counter()
        _ = ort_session.run(["logits"], {"clip": dummy_input})
        end = time.perf_counter()
        if it >= 20:
            times.append((end - start) * 1000)
    ort_times = np.array(times)
    
    # ONNX CoreML (if available)
    try:
        ort_session = ort.InferenceSession(path, providers=[("CoreMLExecutionProvider", {}), "CPUExecutionProvider"])
        dummy_input = np.random.rand(1, 20, 24, 24).astype(np.float32)
        times = []
        for it in range(20 + 200):
            start = time.perf_counter()
            _ = ort_session.run(["logits"], {"clip": dummy_input})
            end = time.perf_counter()
            if it >= 20:
                times.append((end - start) * 1000)
        coreml_times = np.array(times)
    except Exception:
        coreml_times = None

    return (
        np.median(torch_times),
        np.percentile(torch_times, 90),
        np.median(ort_times),
        np.percentile(ort_times, 90),
        (np.median(coreml_times), np.percentile(coreml_times, 90)) if coreml_times is not None else (None, None)
    )

def main(tags=None):
    if tags is None:
        tags = [p.stem for p in RUNS.glob("*.pt")]
    
    results = []
    for tag in tags:
        try:
            model = load_model(tag)
            n_params = flyeye.n_params(model)
            error = export_onnx(model, tag)
            if error:
                results.append({
                    "tag": tag,
                    "params": n_params,
                    "onnx_kb": None,
                    "max_abs_diff": None,
                    "torch_cpu_ms": None,
                    "ort_cpu_ms": None,
                    "ort_coreml_ms": None,
                    "p90_torch_cpu_ms": None,
                    "p90_ort_cpu_ms": None,
                    "p90_ort_coreml_ms": None,
                    "error": error
                })
                continue

            onnx_path = ONNX_DIR / f"{tag}.onnx"
            onnx_kb = onnx_path.stat().st_size / 1024
            
            max_abs_diff = check_numerical_agreement(model, tag)
            
            torch_cpu_ms, p90_torch_cpu_ms, ort_cpu_ms, p90_ort_cpu_ms, (ort_coreml_ms, p90_ort_coreml_ms) = benchmark_latency(model, tag)
            
            results.append({
                "tag": tag,
                "params": n_params,
                "onnx_kb": round(onnx_kb, 2),
                "max_abs_diff": float(max_abs_diff),
                "torch_cpu_ms": round(torch_cpu_ms, 3),
                "ort_cpu_ms": round(ort_cpu_ms, 3),
                "ort_coreml_ms": round(ort_coreml_ms, 3) if ort_coreml_ms is not None else None,
                "p90_torch_cpu_ms": round(p90_torch_cpu_ms, 3),
                "p90_ort_cpu_ms": round(p90_ort_cpu_ms, 3),
                "p90_ort_coreml_ms": round(p90_ort_coreml_ms, 3) if p90_ort_coreml_ms is not None else None,
                "error": None
            })
        except Exception as e:
            results.append({
                "tag": tag,
                "params": None,
                "onnx_kb": None,
                "max_abs_diff": None,
                "torch_cpu_ms": None,
                "ort_cpu_ms": None,
                "ort_coreml_ms": None,
                "p90_torch_cpu_ms": None,
                "p90_ort_cpu_ms": None,
                "p90_ort_coreml_ms": None,
                "error": str(e)
            })
    
    with open(DEVICE_JSON, "w") as f:
        json.dump(results, f, indent=2)
    
    # Print compact table
    print("tag".ljust(15), "params".ljust(8), "onnx_kb".ljust(8), "max_diff".ljust(10),
          "torch_cpu_ms".ljust(12), "ort_cpu_ms".ljust(12), "ort_coreml_ms".ljust(15))
    for r in results:
        print(
            f"{r['tag'][:14]:<15}",
            f"{r['params'] or 0:<8}",
            f"{r['onnx_kb'] or 0:<8.1f}",
            f"{r['max_abs_diff'] or 0:<10.2e}",
            f"{r['torch_cpu_ms'] or 0:<12.3f}",
            f"{r['ort_cpu_ms'] or 0:<12.3f}",
            f"{r['ort_coreml_ms'] or 0:<15.3f}"
        )

if __name__ == "__main__":
    import sys
    tags = sys.argv[1:] if len(sys.argv) > 1 else None
    main(tags)
