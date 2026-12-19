# Changelog

## 0.2.0 — Phases 1–4 (fix & robustness plan)

### Fixed
- **B1** — `Pool` crashed with `TypeError` on pandas DataFrames containing string
  categorical columns (`pd.unique` on a plain Python list → `np.unique`).
- **B2** — `CatBoostClassifier.save_model`/`load_model` lost `classes_`,
  categorical state and one-vs-rest parts. Persistence now writes a sidecar
  `{model}.meta.json` (native CBM format untouched); binary models without a
  sidecar fall back to `[0.0, 1.0]` classes, orphan OVR parts raise clearly.
- **B4** — gradient shader: CrossEntropy did not clamp `y_true`; Huber, MAPE and
  MultiClass cases were missing entirely (fell into the RMSE `default`).
  `compute_gradients_gpu` gained a `param1` parameter (e.g. Huber `delta`).
- **B5** — deprecated pandas `inplace=True` in `cv()` (PDEP-8).

### Added
- **Validation (fail early)** — `Pool`/`fit` reject: NaN/inf labels, `inf` in X
  (NaN in X stays supported), non-numeric unnamed DataFrame columns (by name),
  wrong-length/negative/NaN `sample_weight`, non-contiguous or wrong-length
  `group_id`, empty data, `<2` classifier classes, and `MultiClass:classes:K`
  where `K` ≠ actual class count.
- **GPU resilience** — device decision logged once per process;
  `allow_cpu_fallback=True|False` (warn with original error vs raise);
  `gpu_timeout_s` watchdog on GPU completion (default 60 s, raises with
  `task_type='CPU'` guidance); `task_type='GPU'` fails loudly when unusable;
  `catboost_webgpu.diagnostics()` / `format_diagnostics()` one-liner triage
  (device, init failure, GPU+CPU micro-fit timings, prediction parity).
- **GIL** — `py.allow_threads()` around native training so other Python
  threads keep running during `fit`.
- **Determinism tests** — same `random_seed` → identical predictions (GPU & CPU).
- **Tests** — edge matrix (N=1, constant column, all-NaN column, float64,
  non-contiguous input), GPU/CPU prediction parity, Rust analytic
  gradient/hessian unit tests per loss, hand-computed tree predict tests.
- **CI** — `.github/workflows/tests.yml`: Rust tests, Python suite on
  llvmpipe/Mesa software Vulkan, and a CPU-only headless job
  (`CATBOOST_WEBGPU_TASK_TYPE=CPU` env override).

## 0.1.1 — P0 fixes

- B1/B2 fixes + persistence regression tests (see git history).

## 0.1.0

- Initial release.
