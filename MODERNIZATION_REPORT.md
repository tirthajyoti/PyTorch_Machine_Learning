# Notebook modernization

- All seven original notebooks retained; stale outputs removed.
- Explicit tensor dtypes, modern tensor conversions and torch.linalg APIs.
- Correct differentiation example: recompute the graph for a new input;
  demonstrate repeated backward passes and gradient accumulation explicitly.
- Fix classification and regression data-generator keyword arguments, target
  shapes, probability naming, model invocation and weight snapshots.
- Seed the examples for reproducible CPU training; preserve the original
  network architectures and educational binary cross-entropy demonstration.
- Use a writable NumPy copy when converting a pandas Series to a tensor.
- Add bounded runtime/dev manifests, CPU-only CI and numerical regression
  tests; fresh executed notebooks are uploaded as CI artifacts.
- GPU performance/compatibility is outside the scope of CPU-based testing.
