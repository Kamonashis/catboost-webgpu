"""Phase 4.1: edge-case matrix and GPU/CPU parity coverage."""

import numpy as np
import pytest

import catboost_webgpu as cb
from catboost_webgpu import CatBoostClassifier, CatBoostRegressor, Pool


def _fit_predict(model, X, y=None, **fit_kw):
    model.fit(X, y, **fit_kw)
    return model.predict(X)


# ------------------------- GPU / CPU parity (B3) -------------------------- #

def test_gpu_cpu_predict_parity():
    """GPU and CPU task types must produce (nearly) identical predictions."""
    rng = np.random.RandomState(5)
    X = rng.randn(400, 5).astype(np.float32)
    y = (X[:, 0] * 2.0 + X[:, 1] * 1.5 + rng.randn(400) * 0.1).astype(np.float32)
    if not cb.is_webgpu_available():
        X_g = X
    preds = {}
    for task in ("GPU", "CPU"):
        if task == "GPU" and not cb.is_webgpu_available():
            continue
        m = CatBoostRegressor(iterations=20, depth=3, random_seed=42, verbose=0,
                              task_type=task, allow_cpu_fallback=False)
        m.fit(X, y)
        preds[task] = m.predict(X)
    if "GPU" in preds:
        assert np.allclose(preds["GPU"], preds["CPU"], atol=1e-4), (
            "GPU and CPU predictions diverge (B3 parity regression)"
        )


# ------------------------------- N = 1 ------------------------------------ #

def test_single_sample_pool_and_fit():
    X = np.array([[1.5]], dtype=np.float32)
    y = np.array([2.0], dtype=np.float32)
    pool = Pool(X, label=y)
    assert pool.shape == (1, 1)
    m = CatBoostRegressor(iterations=3, verbose=0)
    m.fit(X, y)
    preds = m.predict(X)
    assert preds.shape == (1,)
    assert np.isfinite(preds).all()


# ------------------------- constant column -------------------------------- #

def test_constant_column():
    X = np.column_stack([
        np.full(50, 3.14, dtype=np.float32),
        np.random.RandomState(6).randn(50).astype(np.float32),
    ])
    y = X[:, 1] * 2.0
    m = CatBoostRegressor(iterations=8, verbose=0)
    m.fit(X, y)
    assert np.isfinite(m.predict(X)).all()


# --------------------------- all-NaN column ------------------------------- #

def test_all_nan_column_accepted():
    """NaN stays supported (documented): an all-NaN column must not crash."""
    rng = np.random.RandomState(7)
    X = rng.randn(60, 3).astype(np.float32)
    X[:, 1] = np.nan
    y = (X[:, 0] * 2.0).astype(np.float32)
    m = CatBoostRegressor(iterations=5, verbose=0)
    m.fit(X, y)
    preds = m.predict(X)
    assert np.isfinite(preds).all()


# --------------------------- float64 input -------------------------------- #

def test_float64_input_accepted():
    X = np.random.RandomState(8).randn(60, 4)  # float64
    y = X[:, 0] * 2.0
    m = CatBoostRegressor(iterations=5, verbose=0)
    m.fit(X, y)
    assert np.isfinite(m.predict(X)).all()


# ------------------------ non-contiguous array ---------------------------- #

def test_non_contiguous_array_accepted():
    big = np.random.RandomState(9).randn(40, 8).astype(np.float32)
    X = big[:, ::2]  # non-contiguous view
    assert not X.flags["C_CONTIGUOUS"]
    y = X[:, 0] * 2.0
    m = CatBoostRegressor(iterations=5, verbose=0)
    m.fit(X, y)
    assert np.isfinite(m.predict(X)).all()


# ------------------- classifier single-class / K mismatch ----------------- #

def test_single_class_valueerror_clear():
    X = np.random.RandomState(10).randn(30, 3).astype(np.float32)
    y = np.full(30, 7.0)
    with pytest.raises(ValueError, match="at least 2 distinct classes"):
        CatBoostClassifier(iterations=2, verbose=0).fit(X, y)


def test_multiclass_K_mismatch_valueerror_clear():
    X = np.random.RandomState(11).randn(40, 3).astype(np.float32)
    y = np.random.RandomState(12).randint(0, 2, 40)  # 2 classes
    with pytest.raises(ValueError, match="declares 3 classes"):
        CatBoostClassifier(loss_function="MultiClass:classes:3",
                           iterations=2, verbose=0).fit(X, y)
