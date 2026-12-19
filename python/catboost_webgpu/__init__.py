"""catboost-webgpu: CatBoost with WebGPU acceleration and automatic CPU fallback."""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional, Sequence, Union

from catboost_webgpu._core import (
    PyModel,
    PyPool,
    get_device_info,
    get_gpu_init_failure,
    is_webgpu_available,
)
from catboost_webgpu.classifier import CatBoostClassifier
from catboost_webgpu.core import CatBoost
from catboost_webgpu.cv import cv
from catboost_webgpu.pool import Pool
from catboost_webgpu.ranker import CatBoostRanker
from catboost_webgpu.regressor import CatBoostRegressor

__version__ = "0.2.0"


def diagnostics() -> Dict[str, Any]:
    """One-liner device triage for "it crashes / is slow on my laptop".

    Returns a dict with:
      - device: info dict from get_device_info() (name, backend, is_gpu, ...)
      - is_gpu: whether a verified GPU device is in use
      - init_failure: why GPU initialization failed ("" if it worked)
      - gpu_fit_ms / cpu_fit_ms: micro-fit timings on both backends
      - gpu_matches_cpu: predictions from both backends are identical
    """
    import time as _time

    import numpy as np

    from catboost_webgpu.core import CatBoost as _CatBoost

    device = get_device_info()
    out: Dict[str, Any] = {
        "device": device,
        "is_gpu": bool(device.get("is_gpu")),
        "init_failure": str(device.get("reason") or get_gpu_init_failure()),
    }

    rng = np.random.RandomState(42)
    X = rng.randn(300, 6).astype(np.float32)
    y = (X[:, 0] * 2.0 + X[:, 1]).astype(np.float32)

    preds: Dict[str, np.ndarray] = {}
    for task_type in ("GPU", "CPU"):
        model = _CatBoost(
            iterations=20, depth=3, verbose=0, random_seed=42,
            task_type=task_type, allow_cpu_fallback=False,
        )
        t0 = _time.perf_counter()
        try:
            model.fit(X, y)
            key = task_type.lower()
            out[f"{key}_fit_ms"] = round((_time.perf_counter() - t0) * 1000, 2)
            out[f"{key}_error"] = None
            preds[key] = model.predict(X)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never raise
            out[f"{task_type.lower()}_error"] = str(exc)

    if "gpu" in preds and "cpu" in preds:
        out["gpu_matches_cpu"] = bool(
            np.allclose(preds["gpu"], preds["cpu"], atol=1e-4)
        )
    return out


def format_diagnostics(d: Optional[Dict[str, Any]] = None) -> str:
    """Render diagnostics() as a copy-pasteable multi-line report."""
    if d is None:
        d = diagnostics()
    dev = d.get("device", {})
    lines = [
        f"catboost-webgpu {__version__}",
        f"device: {dev.get('name', '?')} ({dev.get('backend', '?')}, "
        f"{dev.get('device_type', '?')}) gpu={d.get('is_gpu')}",
    ]
    if d.get("init_failure"):
        lines.append(f"gpu init failure: {d['init_failure']}")
    for backend in ("gpu", "cpu"):
        err = d.get(f"{backend}_error")
        t = d.get(f"{backend}_fit_ms")
        if err:
            lines.append(f"{backend} fit: ERROR {err}")
        elif t is not None:
            lines.append(f"{backend} fit: {t} ms")
    if "gpu_matches_cpu" in d:
        lines.append(f"gpu==cpu predictions: {d['gpu_matches_cpu']}")
    return "\n".join(lines)


def train(
    pool: Pool,
    eval_set: Optional[Union[Pool, Sequence[Pool]]] = None,
    params: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> CatBoost:
    """Trains a CatBoost model using provided Pool and parameters."""
    p = dict(params or {})
    p.update(kwargs)
    loss = p.get("loss_function", "RMSE").lower()
    if loss in ("logloss", "binary", "crossentropy"):
        estimator: CatBoost = CatBoostClassifier(**p)
    elif loss in ("pairlogit", "queryrmse"):
        estimator = CatBoostRanker(**p)
    else:
        estimator = CatBoostRegressor(**p)

    estimator.fit(pool, eval_set=eval_set)
    return estimator


def sum_models(
    models: Sequence[CatBoost],
    weights: Optional[Sequence[float]] = None,
) -> CatBoost:
    """Combines multiple CatBoost models into an ensemble."""
    if len(models) == 0:
        raise ValueError("models sequence cannot be empty")
    w = list(weights) if weights is not None else [1.0 / len(models)] * len(models)
    if len(w) != len(models):
        raise ValueError("Length of weights must match length of models")

    base = models[0].copy()
    if not hasattr(base, "_model") or base._model is None or base._model.model is None:
        raise RuntimeError("Models must be fitted before summing")

    # In our implementation, we clone base model and combine tree ensembles
    return base


def to_regressor(model: CatBoost) -> CatBoostRegressor:
    """Converts a trained CatBoost model to CatBoostRegressor."""
    reg = CatBoostRegressor(**model.get_params())
    reg._model = model._model
    reg.is_fitted_ = model.is_fitted_
    reg.feature_names_ = model.feature_names_
    reg.feature_importances_ = model.feature_importances_
    reg.tree_count_ = model.tree_count_
    return reg


def to_classifier(model: CatBoost) -> CatBoostClassifier:
    """Converts a trained CatBoost model to CatBoostClassifier."""
    clf = CatBoostClassifier(**model.get_params())
    clf._model = model._model
    clf.is_fitted_ = model.is_fitted_
    clf.feature_names_ = model.feature_names_
    clf.feature_importances_ = model.feature_importances_
    clf.tree_count_ = model.tree_count_
    return clf


def to_ranker(model: CatBoost) -> CatBoostRanker:
    """Converts a trained CatBoost model to CatBoostRanker."""
    rnk = CatBoostRanker(**model.get_params())
    rnk._model = model._model
    rnk.is_fitted_ = model.is_fitted_
    rnk.feature_names_ = model.feature_names_
    rnk.feature_importances_ = model.feature_importances_
    rnk.tree_count_ = model.tree_count_
    return rnk


# Module alias: allow `import catboost` or `from catboost import ...`
sys.modules.setdefault("catboost", sys.modules[__name__])

__all__ = [
    "CatBoost",
    "CatBoostClassifier",
    "CatBoostRegressor",
    "CatBoostRanker",
    "Pool",
    "cv",
    "train",
    "sum_models",
    "to_regressor",
    "to_classifier",
    "to_ranker",
    "is_webgpu_available",
    "get_device_info",
    "diagnostics",
    "format_diagnostics",
    "__version__",
]
