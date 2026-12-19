"""Tests for model persistence (CBM binary, JSON) and standalone Python code generator."""

import os
import subprocess
import tempfile
import pytest
import numpy as np
from catboost_webgpu import CatBoostRegressor


def test_binary_cbm_persistence():
    """Verify binary CBM model saving and loading preserves exact predictions."""
    X = np.random.RandomState(42).randn(50, 3).astype(np.float32)
    y = (X[:, 0] * 3.0 - X[:, 1] + 1.0).astype(np.float32)

    model = CatBoostRegressor(iterations=25, depth=3, learning_rate=0.1, random_seed=42, verbose=0)
    model.fit(X, y)
    orig_preds = model.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tmp:
        cbm_path = tmp.name

    try:
        model.save_model(cbm_path, format="cbm")
        assert os.path.exists(cbm_path)
        assert os.path.getsize(cbm_path) > 0

        loaded = CatBoostRegressor()
        loaded.load_model(cbm_path, format="cbm")
        loaded_preds = loaded.predict(X)

        assert np.allclose(orig_preds, loaded_preds, atol=1e-5)
        assert loaded.tree_count_ == model.tree_count_
        assert loaded.feature_names_ == model.feature_names_
    finally:
        if os.path.exists(cbm_path):
            os.remove(cbm_path)


def test_json_persistence():
    """Verify JSON model serialization and deserialization."""
    X = np.random.RandomState(123).randn(40, 2).astype(np.float32)
    y = (X[:, 0] + 2.0 * X[:, 1]).astype(np.float32)

    model = CatBoostRegressor(iterations=20, depth=2, learning_rate=0.1, random_seed=123, verbose=0)
    model.fit(X, y)
    orig_preds = model.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        json_path = tmp.name

    try:
        model.save_model(json_path, format="json")
        assert os.path.exists(json_path)

        loaded = CatBoostRegressor()
        loaded.load_model(json_path, format="json")
        loaded_preds = loaded.predict(X)

        assert np.allclose(orig_preds, loaded_preds, atol=1e-5)
    finally:
        if os.path.exists(json_path):
            os.remove(json_path)


def test_standalone_python_code_generator():
    """Verify export_python produces a valid standalone predictor matching Rust inference."""
    X = np.random.RandomState(99).randn(30, 2).astype(np.float32)
    y = (X[:, 0] * 1.5 - X[:, 1] * 2.0).astype(np.float32)

    model = CatBoostRegressor(iterations=15, depth=2, learning_rate=0.1, random_seed=99, verbose=0)
    model.fit(X, y)

    sample = [float(X[0, 0]), float(X[0, 1])]
    expected_pred = float(model.predict(np.array([sample], dtype=np.float32))[0])

    with tempfile.TemporaryDirectory() as tmpdir:
        py_path = os.path.join(tmpdir, "exported_predictor.py")
        model.export_python(py_path)
        assert os.path.exists(py_path)

        eval_code = f"""
import sys
sys.path.append(r'{tmpdir}')
from exported_predictor import CatBoostPredictor
pred = CatBoostPredictor.predict({sample})
assert abs(pred - {expected_pred}) < 1e-4, f'Mismatch: {{pred}} vs {expected_pred}'
print('OK')
"""
        import sys
        result = subprocess.run(
            [sys.executable, "-c", eval_code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "OK" in result.stdout


# --- B2 regression: classifier persistence (classes_ was not restored on load) ---

from sklearn.datasets import make_classification
from catboost_webgpu import CatBoostClassifier


def _cleanup(fname, fmt):
    for path in (fname, fname + ".meta.json") + tuple(
        f"{fname}.part_{i}.{fmt}" for i in range(16)
    ):
        if os.path.exists(path):
            os.remove(path)


def test_binary_classifier_cbm_persistence():
    """B2: binary classifier save -> load must restore classes_ and reproduce predictions."""
    X, y = make_classification(
        n_samples=200, n_features=5, n_informative=3, n_classes=2, random_state=42
    )
    X = X.astype(np.float32)

    clf = CatBoostClassifier(iterations=30, depth=3, learning_rate=0.1, random_seed=42, verbose=0)
    clf.fit(X, y)
    assert np.array_equal(clf.classes_, [0, 1])
    orig_preds = clf.predict(X)
    orig_probas = clf.predict_proba(X)

    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tmp:
        cbm_path = tmp.name

    try:
        clf.save_model(cbm_path, format="cbm")
        assert os.path.exists(cbm_path)

        loaded = CatBoostClassifier()
        loaded.load_model(cbm_path, format="cbm")

        assert np.array_equal(loaded.classes_, clf.classes_)
        assert np.allclose(loaded.predict(X), orig_preds, atol=1e-5)
        assert np.allclose(loaded.predict_proba(X), orig_probas, atol=1e-5)
        assert loaded.tree_count_ == clf.tree_count_
        assert loaded.feature_names_ == clf.feature_names_
    finally:
        _cleanup(cbm_path, "cbm")


def test_binary_classifier_json_persistence():
    """B2: same round-trip through the JSON format."""
    X, y = make_classification(
        n_samples=150, n_features=5, n_informative=3, n_redundant=1, n_classes=2, random_state=7
    )
    X = X.astype(np.float32)

    clf = CatBoostClassifier(iterations=25, depth=3, learning_rate=0.1, random_seed=7, verbose=0)
    clf.fit(X, y)
    orig_preds = clf.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        json_path = tmp.name

    try:
        clf.save_model(json_path, format="json")
        assert os.path.exists(json_path)

        loaded = CatBoostClassifier()
        loaded.load_model(json_path, format="json")

        assert np.array_equal(loaded.classes_, [0, 1])
        assert np.allclose(loaded.predict(X), orig_preds, atol=1e-5)
    finally:
        _cleanup(json_path, "json")


def test_multiclass_classifier_cbm_persistence():
    """B2: multiclass (OvR) classifier save -> load must restore classes_ and all parts."""
    X, y = make_classification(
        n_samples=300,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=123,
    )
    X = X.astype(np.float32)

    clf = CatBoostClassifier(iterations=30, depth=3, learning_rate=0.1, random_seed=123, verbose=0)
    clf.fit(X, y)
    assert len(clf.classes_) == 3
    assert np.array_equal(clf.classes_, [0, 1, 2])
    orig_preds = clf.predict(X)
    orig_probas = clf.predict_proba(X)

    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tmp:
        cbm_path = tmp.name

    try:
        clf.save_model(cbm_path, format="cbm")

        loaded = CatBoostClassifier()
        loaded.load_model(cbm_path, format="cbm")

        assert np.array_equal(loaded.classes_, clf.classes_)
        assert np.allclose(loaded.predict(X), orig_preds, atol=1e-5)
        assert np.allclose(loaded.predict_proba(X), orig_probas, atol=1e-5)
        assert loaded.tree_count_ == clf.tree_count_
        assert loaded.feature_names_ == clf.feature_names_
    finally:
        _cleanup(cbm_path, "cbm")


def test_classifier_string_labels_persistence():
    """B2: string class labels must survive the round-trip with their dtype intact."""
    X, y_num = make_classification(n_samples=150, n_features=4, n_classes=2, random_state=42)
    X = X.astype(np.float32)
    y_str = np.where(y_num == 1, "positive", "negative")

    clf = CatBoostClassifier(iterations=40, depth=3, learning_rate=0.1, random_seed=42, verbose=0)
    clf.fit(X, y_str)
    assert set(clf.classes_) == {"negative", "positive"}
    orig_preds = clf.predict(X)

    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tmp:
        cbm_path = tmp.name

    try:
        clf.save_model(cbm_path, format="cbm")

        loaded = CatBoostClassifier()
        loaded.load_model(cbm_path, format="cbm")

        assert set(loaded.classes_) == {"negative", "positive"}
        assert np.array_equal(loaded.predict(X), orig_preds)
    finally:
        _cleanup(cbm_path, "cbm")
