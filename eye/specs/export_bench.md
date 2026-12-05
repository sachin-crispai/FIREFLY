# Spec: eye/export_bench.py — export trained models to ONNX and benchmark on-device latency

Python 3.13, uses torch, onnx, onnxruntime, numpy. Lives in eye/ next to flyeye.py (import it with
`sys.path.insert(0, str(pathlib.Path(__file__).parent))`).

Existing API in flyeye.py (do not modify it):
- `FlyEye()` (connectome model) and `FlyEye(rewire_seed=1000+seed)`, `TinyCNN()`; all take input
  X float32 [B, 20, 24, 24] and return logits [B, 4]. `n_params(m)`.
- Trained weights: `out/runs/<tag>.pt` (state_dict) where tag is e.g. `flyeye-s0`, `rewired-s0`, `cnn-s0`.

## Behaviour
`python export_bench.py [tags...]` (default: every `out/runs/*.pt`). For each tag:
1. Build the model class from the tag prefix (`flyeye`→FlyEye(), `rewired`→FlyEye(rewire_seed=1000+seed)
   where seed is the int after `-s`, `cnn`→TinyCNN()), load the state_dict on CPU, `.eval()`.
2. Export to `out/onnx/<tag>.onnx` with `torch.onnx.export(model, torch.rand(1,20,24,24), path,
   input_names=["clip"], output_names=["logits"], opset_version=17, dynamo=False)`.
   Wrap export in try/except; on failure record the error string and continue.
3. Check numerical agreement: max |torch_logits - onnx_logits| on 8 random clips (onnxruntime CPU EP).
4. Latency, batch 1, 200 timed runs after 20 warm-up runs, report median ms and p90 ms, for:
   torch CPU, onnxruntime CPUExecutionProvider, onnxruntime CoreMLExecutionProvider (if available;
   use providers=[("CoreMLExecutionProvider", {}), "CPUExecutionProvider"]).
   Also report ONNX file size in KB and n_params.
5. Write `out/device.json`: list of dicts {tag, params, onnx_kb, max_abs_diff, torch_cpu_ms, ort_cpu_ms,
   ort_coreml_ms, p90 versions of the three, error}. Print a compact table to stdout.
Set `torch.set_num_threads(1)` for the torch CPU timing (a tiny edge-device-like single core) and
`SessionOptions.intra_op_num_threads = 1` for ORT CPU. Use time.perf_counter. No other files written.
