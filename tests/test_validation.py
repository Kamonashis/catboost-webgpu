"""Phase 3.1: fail-early input validation for Pool/fit (B-plan item)."""

import numpy as np
import pandas as pd
import pytest

from catboost_webgpu import CatBoostClassifier, CatBoostRegressor, Pool, cv


# --------------------------------------------------------------------------- #
# Classifier label validation
# --------------------------------------------------------------------------- #
def test_classifier_rejects_single_class():
    X = np.random.RandomState(0).randn(20, 3).astype(np.float32)
    y = np.zeros(20)  # one distinct class
    with pytest.raises(ValueError, match="at least 2"):
        CatBoostClassifier(iterations=2, verbose=0).fit(X, y)


def test_classifier_rejects_nan_label():
    X = np.random.RandomState(0).randn(20, 3).astype(np.float32)
    y = np.random.RandomState(1).randint(0, 2, 20).astype(np.float32)
    y[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        CatBoostClassifier(iterations=2, verbose=0).fit(X, y)


def test_classifier_rejects_inf_label():
    X = np.random.RandomState(0).randn(20, 3).astype(np.float32)
    y = np.random.RandomState(1).randint(0, 2, 20).astype(np.float32)
    y[7] = np.inf
    with pytest.raises(ValueError, match="inf"):
        CatBoostClassifier(iterations=2, verbose=0).fit(X, y)


def test_multiclass_classes_K_mismatch():
    X = np.random.RandomState(0).randn(30, 3).astype(np.float32)
    y = np.random.RandomState(1).randint(0, 2, 30)  # 2 classes, K=3 requested
    with pytest.raises(ValueError, match="MultiClass"):
        CatBoostClassifier(loss_function="MultiClass:classes:3", iterations=2, verbose=0).fit(X, y)


def test_multiclass_classes_K_match_ok():
    X = np.random.RandomState(0).randn(30, 3).astype(np.float32)
    y = np.random.RandomState(1).randint(0, 3, 30)
    clf = CatBoostClassifier(loss_function="MultiClass:classes:3", iterations=2, verbose=0)
    clf.fit(X, y)
    assert len(clf.classes_) == 3


# --------------------------------------------------------------------------- #
# X validation
# --------------------------------------------------------------------------- #
def test_pool_rejects_inf_features():
    X = np.zeros((10, 2), dtype=np.float32)
    X[4, 1] = np.inf
    with pytest.raises(ValueError, match="inf"):
        Pool(X, label=np.zeros(10, dtype=np.float32))


def test_pool_allows_nan_features():
    X = np.zeros((10, 2), dtype=np.float32)
    X[4, 1] = np.nan
    pool = Pool(X, label=np.zeros(10, dtype=np.float32))
    assert pool.num_row() == 10


def test_pool_rejects_non_numeric_named_column():
    df = pd.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "notes": ["x", "y", "z"],  # unnamed object column -> not a declared categorical
    })
    with pytest.raises(ValueError, match="notes"):
        Pool(df, label=np.zeros(3, dtype=np.float32))


def test_pool_rejects_label_length_mismatch():
    X = np.zeros((10, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="length"):
        Pool(X, label=np.zeros(5, dtype=np.float32))


def test_pool_rejects_1d_2col_shape_error():
    # 1-D data is reshaped to (N, 1) -- valid, just ensure it works
    pool = Pool(np.zeros(5, dtype=np.float32), label=np.zeros(5, dtype=np.float32))
    assert pool.shape == (5, 1)


def test_pool_rejects_empty_data():
    with pytest.raises(ValueError, match="empty"):
        Pool(np.zeros((0, 3), dtype=np.float32), label=np.zeros(0, dtype=np.float32))


# --------------------------------------------------------------------------- #
# sample_weight validation
# --------------------------------------------------------------------------- #
def test_sample_weight_rejects_negative():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    w = np.ones(10, dtype=np.float32)
    w[2] = -1.0
    with pytest.raises(ValueError, match="weight"):
        Pool(X, label=y, weight=w)


def test_sample_weight_rejects_nan():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    w = np.ones(10, dtype=np.float32)
    w[2] = np.nan
    with pytest.raises(ValueError, match="weight"):
        Pool(X, label=y, weight=w)


def test_sample_weight_rejects_wrong_length():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    with pytest.raises(ValueError, match="weight"):
        Pool(X, label=y, weight=np.ones(7, dtype=np.float32))


def test_sample_weight_valid_ok():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    w = np.linspace(0.5, 2.0, 10).astype(np.float32)
    pool = Pool(X, label=y, weight=w)
    assert pool.num_row() == 10


# --------------------------------------------------------------------------- #
# group_id validation (ranker)
# --------------------------------------------------------------------------- #
def test_group_id_rejects_length_mismatch():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    with pytest.raises(ValueError, match="group"):
        Pool(X, label=y, group_id=np.array([1, 1, 2, 2], dtype=np.uint32))


def test_group_id_rejects_non_contiguous():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    # group 1 appears, then group 2, then group 1 again -> non-contiguous
    gid = np.array([1, 1, 2, 2, 1, 1, 3, 3, 3, 3], dtype=np.uint32)
    with pytest.raises(ValueError, match="contiguous"):
        Pool(X, label=y, group_id=gid)


def test_group_id_valid_contiguous_ok():
    X = np.random.RandomState(0).randn(10, 2).astype(np.float32)
    y = np.random.RandomState(1).randn(10).astype(np.float32)
    gid = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 3], dtype=np.uint32)
    pool = Pool(X, label=y, group_id=gid)
    assert pool.num_row() == 10
