"""Phase 3.2/3.3: GPU resilience, diagnostics, GIL release."""

import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import catboost_webgpu as cb
from catboost_webgpu import (
    CatBoostRegressor,
    diagnostics,
    format_diagnostics,
    get_device_info,
)


def _toy(n=400, f=4, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, f).astype(np.float32)
    y = (X[:, 0] * 2.0 + X[:, 1]).astype(np.float32)
    return X, y


# --------------------------- 3.2 GPU resilience --------------------------- #

def test_resilience_params_accepted_and_get_params():
    X, y = _toy()
    m = CatBoostRegressor(iterations=5, verbose=0, gpu_timeout_s=45,
                          allow_cpu_fallback=True)
    m.fit(X, y)
    assert m.is_fitted_
    params = m.get_params()
    assert params["gpu_timeout_s"] == 45
    assert params["allow_cpu_fallback"] is True


def test_fit_logs_device_decision_exactly_once():
    """Device decision must be logged once per process, not per fit (3.2)."""
    code = textwrap.dedent("""
        import numpy as np
        from catboost_webgpu import CatBoostRegressor
        X = np.random.RandomState(0).randn(60, 3).astype(np.float32)
        y = X[:, 0].astype(np.float32)
        for _ in range(3):
            CatBoostRegressor(iterations=3, verbose=0).fit(X, y)
        print("DONE")
    """)
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=180,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("DONE")
    assert r.stderr.count("[catboost-webgpu] device:") == 1, (
        f"expected exactly one device decision line, got:\n{r.stderr}"
    )


def test_gpu_reason_apis_present():
    from catboost_webgpu._core import get_gpu_fallback_reason, get_gpu_init_failure
    X, y = _toy()
    CatBoostRegressor(iterations=3, verbose=0).fit(X, y)
    assert isinstance(get_gpu_fallback_reason(), str)
    assert isinstance(get_gpu_init_failure(), str)


def test_task_type_gpu_unavailable_raises():
    """task_type='GPU' must fail loudly (not silently degrade) when no GPU."""
    if cb.is_webgpu_available():
        pytest.skip("GPU present; unavailability path not reachable")
    X, y = _toy()
    m = CatBoostRegressor(iterations=3, verbose=0, task_type="GPU")
    with pytest.raises(RuntimeError, match="GPU"):
        m.fit(X, y)


def test_strict_mode_raises_when_gpu_unavailable():
    if cb.is_webgpu_available():
        pytest.skip("GPU present; strict CPU-fallback path not reachable")
    X, y = _toy()
    m = CatBoostRegressor(iterations=3, verbose=0, allow_cpu_fallback=False)
    with pytest.raises(RuntimeError, match="allow_cpu_fallback"):
        m.fit(X, y)


def test_cpu_only_fit_headless():
    """Explicit CPU task must work without any GPU (CI CPU job path)."""
    X, y = _toy()
    m = CatBoostRegressor(iterations=5, verbose=0, task_type="CPU")
    m.fit(X, y)
    preds = m.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()


# --------------------------- diagnostics ---------------------------------- #

def test_diagnostics_reports_device_and_runs():
    d = diagnostics()
    for key in ("device", "is_gpu", "init_failure"):
        assert key in d, f"missing diagnostics key {key}"
    assert d["is_gpu"] == bool(get_device_info()["is_gpu"])
    # at least the CPU micro-fit must succeed anywhere
    assert d.get("cpu_error") is None, d.get("cpu_error")
    assert d.get("cpu_fit_ms") is not None
    assert isinstance(d.get("gpu_matches_cpu", True), bool)
    text = format_diagnostics(d)
    assert "catboost-webgpu" in text
    assert "device:" in text


def test_diagnostics_gpu_matches_cpu_if_gpu_present():
    d = diagnostics()
    if d["is_gpu"]:
        assert d.get("gpu_error") is None, d.get("gpu_error")
        assert d["gpu_matches_cpu"], "GPU and CPU micro-fit predictions differ"


# --------------------------- 3.3 GIL release ------------------------------ #

def test_fit_releases_gil():
    """A Python thread must keep ticking while fit runs (py.allow_threads)."""
    rng = np.random.RandomState(1)
    n, f = 30000, 12
    X = rng.randn(n, f).astype(np.float32)
    y = (X[:, 0] * 2.0 + X[:, 1] * 0.5).astype(np.float32)

    stop = threading.Event()
    ticks = [0]

    def tick():
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.005)

    t = threading.Thread(target=tick, daemon=True)
    t.start()
    t0 = time.time()
    try:
        m = CatBoostRegressor(iterations=50, depth=6, verbose=0, task_type="CPU")
        m.fit(X, y)
    finally:
        fit_s = time.time() - t0
        stop.set()
        t.join(timeout=5)

    # If the GIL were held for the whole fit, ticks would be ~0.
    # Expect roughly fit_s / 0.005 ticks when released.
    assert fit_s > 0.05, f"fit too fast to test GIL release ({fit_s:.3f}s)"
    assert ticks[0] >= 3, (
        f"only {ticks[0]} ticks during {fit_s:.2f}s fit; GIL likely not released"
    )


# --------------------------- 3.4 determinism ------------------------------ #

@pytest.mark.parametrize("task_type", ["CPU", None])
def test_determinism_same_seed_same_predictions(task_type):
    """Same random_seed must give byte-identical predictions across runs."""
    X, y = _toy(n=500, f=5, seed=3)
    if task_type is None and not cb.is_webgpu_available():
        task_type = "CPU"
    preds = []
    for _ in range(2):
        m = CatBoostRegressor(iterations=15, depth=4, random_seed=7,
                              verbose=0, task_type=task_type)
        m.fit(X, y)
        preds.append(m.predict(X))
    assert np.array_equal(preds[0], preds[1]), (
        "predictions differ across identical-seed runs"
    )


def test_determinism_gpu_reproducible_when_available():
    if not cb.is_webgpu_available():
        pytest.skip("GPU not available")
    X, y = _toy(n=500, f=5, seed=4)
    preds = []
    for _ in range(2):
        m = CatBoostRegressor(iterations=15, depth=4, random_seed=11,
                              verbose=0, task_type="GPU")
        m.fit(X, y)
        preds.append(m.predict(X))
    assert np.array_equal(preds[0], preds[1]), (
        "GPU runs with identical seed produced different predictions"
    )


# ------------------- task_type env override (for CI CPU job) ------------- #

def test_env_task_type_override(monkeypatch):
    """CATBOOST_WEBGPU_TASK_TYPE forces task_type when not set explicitly."""
    import os
    from catboost_webgpu import CatBoostRegressor as R

    monkeypatch.setenv("CATBOOST_WEBGPU_TASK_TYPE", "CPU")
    m = R(iterations=3, verbose=0)
    assert m.task_type == "CPU"
    # explicit arg still wins
    m2 = R(iterations=3, verbose=0, task_type="GPU")
    assert m2.task_type == "GPU"
    X, y = _toy(n=50)
    m.fit(X, y)
    assert m.is_fitted_
