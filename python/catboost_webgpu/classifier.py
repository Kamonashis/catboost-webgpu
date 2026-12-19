"""CatBoostClassifier estimator for binary and multiclass classification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import json
import os
import numpy as np

try:
    from sklearn.base import ClassifierMixin
    from sklearn.metrics import accuracy_score
except ImportError:
    class ClassifierMixin:  # type: ignore[no-redef]
        def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
            from sklearn.metrics import accuracy_score
            return float(accuracy_score(y, self.predict(X), sample_weight=sample_weight))

    def accuracy_score(y_true: Any, y_pred: Any, sample_weight: Optional[Any] = None) -> float:
        return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))

from catboost_webgpu.core import CatBoost
from catboost_webgpu.pool import Pool
from catboost_webgpu._core import PyPool


class CatBoostClassifier(CatBoost, ClassifierMixin):
    """CatBoost classifier compatible with scikit-learn ClassifierMixin."""

    def __init__(
        self,
        iterations: int = 500,
        learning_rate: float = 0.03,
        depth: int = 6,
        l2_leaf_reg: float = 3.0,
        loss_function: str = "Logloss",
        boosting_type: str = "Plain",
        bagging_temperature: Optional[float] = None,
        subsample: Optional[float] = None,
        random_strength: float = 1.0,
        early_stopping_rounds: Optional[int] = None,
        task_type: Optional[str] = None,
        verbose: Union[int, bool] = 0,
        random_seed: int = 42,
        one_hot_max_size: int = 2,
        cat_features: Optional[Sequence[Union[int, str]]] = None,
        eval_metric: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            l2_leaf_reg=l2_leaf_reg,
            loss_function=loss_function,
            boosting_type=boosting_type,
            bagging_temperature=bagging_temperature,
            subsample=subsample,
            random_strength=random_strength,
            early_stopping_rounds=early_stopping_rounds,
            task_type=task_type,
            verbose=verbose,
            random_seed=random_seed,
            one_hot_max_size=one_hot_max_size,
            cat_features=cat_features,
            eval_metric=eval_metric,
            **kwargs,
        )
        self.classes_: np.ndarray = np.array([])
        self._is_multiclass: bool = False
        self._ovr_models: List[CatBoost] = []

    def fit(
        self,
        X: Any,
        y: Optional[Any] = None,
        cat_features: Optional[Sequence[Union[int, str]]] = None,
        sample_weight: Optional[Any] = None,
        group_id: Optional[Any] = None,
        eval_set: Optional[Union[Pool, Tuple[Any, Any], List[Any]]] = None,
        early_stopping_rounds: Optional[int] = None,
        verbose: Optional[Union[int, bool]] = None,
        plot: bool = False,
    ) -> "CatBoostClassifier":
        """Fits classifier on training data X, y."""
        if isinstance(X, Pool):
            train_pool = X
            y_arr = train_pool.get_label()
            if y_arr is None:
                raise ValueError("Pool passed to CatBoostClassifier.fit must contain labels")
        else:
            if y is None:
                raise ValueError("y cannot be None when X is not a Pool")
            y_arr = np.asarray(y)

        # Reject NaN/inf labels early: np.unique would silently absorb them as
        # extra "classes" (and the == comparison below would never match them).
        if isinstance(y_arr, np.ndarray) and np.issubdtype(y_arr.dtype, np.number):
            if np.isnan(y_arr).any():
                raise ValueError(
                    "Label contains NaN values; remove or impute them before fitting"
                )
            if np.isinf(y_arr).any():
                raise ValueError(
                    "Label contains infinite values; clip or remove them before fitting"
                )

        self.classes_ = np.unique(y_arr)
        num_classes = len(self.classes_)

        if num_classes < 2:
            raise ValueError(f"Classifier requires at least 2 distinct classes, found {num_classes}")

        # 'MultiClass:classes:K' must agree with the actual class count --
        # the native layer would otherwise silently build a K-class loss
        # around a target with a different number of classes.
        lf = (self.loss_function or "")
        if lf.lower().startswith("multiclass"):
            parts = lf.split(":")
            if len(parts) >= 3 and parts[1].lower() == "classes":
                try:
                    declared_k = int(parts[2])
                except ValueError:
                    raise ValueError(
                        f"Invalid loss_function '{lf}': class count must be an integer, got '{parts[2]}'"
                    )
                if declared_k != num_classes:
                    raise ValueError(
                        f"loss_function '{lf}' declares {declared_k} classes but the label "
                        f"has {num_classes} distinct classes"
                    )
            elif num_classes != 2:
                # 'MultiClass' without explicit K defaults to 2 natively
                raise ValueError(
                    f"loss_function '{lf}' defaults to 2 classes natively but the label has "
                    f"{num_classes} distinct classes; use 'MultiClass:classes:{num_classes}'"
                )

        if num_classes == 2:
            # Binary classification
            self._is_multiclass = False
            y_binary = (y_arr == self.classes_[1]).astype(np.float32)

            if isinstance(X, Pool):
                # Build binary pool
                binary_pool = Pool(
                    data=X.get_features(),
                    label=y_binary,
                    cat_features=X.cat_features,
                    weight=X.get_weight(),
                    group_id=X.get_group_id(),
                    feature_names=X.feature_names,
                )
                super().fit(
                    binary_pool,
                    eval_set=eval_set,
                    early_stopping_rounds=early_stopping_rounds,
                    verbose=verbose,
                    plot=plot,
                )
            else:
                super().fit(
                    X,
                    y=y_binary,
                    cat_features=cat_features,
                    sample_weight=sample_weight,
                    group_id=group_id,
                    eval_set=eval_set,
                    early_stopping_rounds=early_stopping_rounds,
                    verbose=verbose,
                    plot=plot,
                )
        else:
            # Multiclass classification via One-vs-Rest
            self._is_multiclass = True
            self._ovr_models = []

            for c_idx, c_val in enumerate(self.classes_):
                y_c = (y_arr == c_val).astype(np.float32)
                model = CatBoost(
                    iterations=self.iterations,
                    learning_rate=self.learning_rate,
                    depth=self.depth,
                    l2_leaf_reg=self.l2_leaf_reg,
                    loss_function="Logloss",
                    boosting_type=self.boosting_type,
                    bagging_temperature=self.bagging_temperature,
                    subsample=self.subsample,
                    random_strength=self.random_strength,
                    early_stopping_rounds=early_stopping_rounds,
                    task_type=self.task_type,
                    verbose=0,
                    random_seed=self.random_seed + c_idx * 17,
                    one_hot_max_size=self.one_hot_max_size,
                    cat_features=cat_features or self.cat_features,
                )
                model.fit(
                    X if not isinstance(X, Pool) else X.get_features(),
                    y=y_c,
                    cat_features=cat_features or self.cat_features,
                    sample_weight=sample_weight if not isinstance(X, Pool) else X.get_weight(),
                    group_id=group_id if not isinstance(X, Pool) else X.get_group_id(),
                )
                self._ovr_models.append(model)

            self.is_fitted_ = True
            self.feature_names_ = self._ovr_models[0].feature_names_
            self.n_features_in_ = self._ovr_models[0].n_features_in_
            self.tree_count_ = sum(m.tree_count_ for m in self._ovr_models)
            # Average feature importances across all class estimators
            all_fi = [m.feature_importances_ for m in self._ovr_models if m.feature_importances_ is not None]
            if len(all_fi) > 0:
                self.feature_importances_ = np.mean(all_fi, axis=0)

        return self

    def predict_proba(self, data: Any) -> np.ndarray:
        """Predicts class probabilities."""
        if not self.is_fitted_:
            raise RuntimeError("CatBoostClassifier is not fitted yet")

        if not self._is_multiclass:
            # Binary
            if self._model is None:
                raise RuntimeError("Binary model not initialized")
            if isinstance(data, Pool):
                raw = self._model.predict_proba(data._pool)
            elif isinstance(data, PyPool):
                raw = self._model.predict_proba(data)
            elif hasattr(self, "cat_features_") and self.cat_features_:
                p = self._ensure_pool(data)
                raw = self._model.predict_proba(p._pool)
            else:
                arr = np.ascontiguousarray(data, dtype=np.float32)
                raw = self._model.predict_proba(arr)
            return np.asarray(raw, dtype=np.float32)
        else:
            # Multiclass Softmax over OvR logits
            logits_list = []
            for model in self._ovr_models:
                logits_list.append(model.predict(data))
            logits = np.column_stack(logits_list)  # (N, K)
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            return np.asarray(probs, dtype=np.float32)

    def predict_log_proba(self, data: Any) -> np.ndarray:
        """Predicts class log-probabilities."""
        probs = self.predict_proba(data)
        return np.log(np.clip(probs, 1e-15, 1.0))

    def predict(
        self,
        data: Any,
        prediction_type: str = "Class",
    ) -> np.ndarray:
        """Predicts class labels."""
        if prediction_type.lower() == "probability":
            return self.predict_proba(data)
        elif prediction_type.lower() == "rawformulaval":
            return super().predict(data)

        probs = self.predict_proba(data)
        indices = np.argmax(probs, axis=1)
        return self.classes_[indices]

    def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float:
        """Calculates accuracy score on X given y."""
        preds = self.predict(X)
        return accuracy_score(y, preds, sample_weight=sample_weight)

    # ------------------------------------------------------------------
    # Persistence.
    #
    # The native model file carries the trees and feature names, but not the
    # classifier's Python-side state (classes_, one-vs-rest layout, categorical
    # feature indices/mappings). We persist that state in a JSON sidecar
    # ("<fname>.meta.json") written next to the model file, leaving the CBM
    # binary format untouched.
    # ------------------------------------------------------------------

    _META_FORMAT = "catboost_webgpu_estimator_meta"

    def _sidecar_path(self, fname: str) -> str:
        return f"{fname}.meta.json"

    def _write_sidecar(self, fname: str, is_multiclass: bool, parts: Optional[List[str]] = None) -> None:
        payload: Dict[str, Any] = {
            "format": self._META_FORMAT,
            "version": 1,
            "estimator": "CatBoostClassifier",
            "is_multiclass": is_multiclass,
            "classes": np.asarray(self.classes_).tolist(),
            "classes_dtype": str(np.asarray(self.classes_).dtype),
            "cat_features": [int(c) for c in (getattr(self, "cat_features_", None) or [])],
            "cat_mappings": {
                str(idx): {str(k): int(v) for k, v in mapping.items()}
                for idx, mapping in (getattr(self, "cat_mappings_", None) or {}).items()
            },
        }
        if is_multiclass:
            payload["parts"] = list(parts or [])
        with open(self._sidecar_path(fname), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

    @classmethod
    def _read_sidecar(cls, fname: str) -> Optional[Dict[str, Any]]:
        path = f"{fname}.meta.json"
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if not isinstance(meta, dict) or meta.get("format") != cls._META_FORMAT:
            raise ValueError(f"Sidecar file {path} is not a valid catboost_webgpu metadata file")
        return meta

    def _restore_classes(self, meta: Dict[str, Any]) -> None:
        values = meta.get("classes", [])
        dtype_str = meta.get("classes_dtype")
        if dtype_str:
            try:
                self.classes_ = np.array(values, dtype=np.dtype(dtype_str))
                return
            except (TypeError, ValueError):
                pass  # fall through to value-based reconstruction
        if values and all(isinstance(v, str) for v in values):
            self.classes_ = np.array(values)
        else:
            self.classes_ = np.array(values, dtype=np.float32)

    def _restore_cat_state(self, meta: Dict[str, Any]) -> None:
        self.cat_features_ = [int(c) for c in (meta.get("cat_features") or [])]
        self.cat_mappings_ = {
            int(idx): {k: int(v) for k, v in mapping.items()}
            for idx, mapping in (meta.get("cat_mappings") or {}).items()
        }

    @staticmethod
    def _find_orphan_parts(fname: str) -> List[str]:
        base_dir = os.path.dirname(os.path.abspath(fname))
        prefix = f"{os.path.basename(fname)}.part_"
        try:
            entries = os.listdir(base_dir)
        except OSError:
            return []
        return sorted(e for e in entries if e.startswith(prefix))

    def save_model(self, fname: str, format: str = "cbm") -> None:
        """Saves the classifier to disk in 'cbm' or 'json' format.

        Multiclass (one-vs-rest) models are saved as part files
        "<fname>.part_<i>.<format>" plus a "<fname>.meta.json" sidecar that
        records the class list and part layout. Binary models save the single
        native model to "<fname>" plus the sidecar.
        """
        if self._is_multiclass:
            if not self._ovr_models:
                raise RuntimeError("CatBoostClassifier is not fitted yet")
            base_dir = os.path.dirname(os.path.abspath(fname))
            stem = os.path.basename(fname)
            parts: List[str] = []
            for i, part in enumerate(self._ovr_models):
                part_name = f"{stem}.part_{i}.{format}"
                part.save_model(os.path.join(base_dir, part_name), format)
                parts.append(part_name)
            self._write_sidecar(fname, is_multiclass=True, parts=parts)
        else:
            if not self.is_fitted_ or self._model is None:
                raise RuntimeError("CatBoost model is not fitted yet")
            self._model.save_model(fname, format)
            self._write_sidecar(fname, is_multiclass=False)

    def load_model(self, fname: str, format: str = "cbm") -> "CatBoostClassifier":
        """Loads a classifier saved by save_model (native file + sidecar).

        If the "<fname>.meta.json" sidecar is present, the full Python-side
        state (classes_, OvR layout, categorical mappings) is restored.
        Without a sidecar the file is treated as a single binary-class model
        with the conventional classes [0.0, 1.0].
        """
        meta = self._read_sidecar(fname)
        if meta is not None:
            self._restore_classes(meta)
            self._restore_cat_state(meta)
            if meta.get("is_multiclass"):
                self._is_multiclass = True
                self._model = None
                parts = meta.get("parts") or []
                if not parts:
                    raise ValueError(
                        f"Sidecar {self._sidecar_path(fname)} declares a multiclass "
                        "model but lists no part files"
                    )
                base_dir = os.path.dirname(os.path.abspath(fname))
                self._ovr_models = []
                total_trees = 0
                importances: List[np.ndarray] = []
                for part_name in parts:
                    part_path = os.path.join(base_dir, part_name)
                    if not os.path.isfile(part_path):
                        raise FileNotFoundError(f"Missing multiclass part file: {part_path}")
                    part = CatBoost()
                    part.load_model(part_path, format)
                    self._ovr_models.append(part)
                    total_trees += part.tree_count_
                    if part.feature_importances_ is not None:
                        importances.append(part.feature_importances_)
                first = self._ovr_models[0]
                self.feature_names_ = first.feature_names_
                self.n_features_in_ = first.n_features_in_
                self.tree_count_ = total_trees
                self.feature_importances_ = np.mean(importances, axis=0) if importances else None
                self.loss_function = "MultiClass"
                self.is_fitted_ = True
            else:
                self._is_multiclass = False
                self._ovr_models = []
                super().load_model(fname, format)
                self.is_fitted_ = True
        else:
            # No sidecar: legacy single-file model; assume binary [0, 1].
            try:
                super().load_model(fname, format)
            except OSError as exc:
                if self._find_orphan_parts(fname):
                    raise ValueError(
                        f"'{fname}' looks like a multiclass CatBoostClassifier whose "
                        f"metadata sidecar ({self._sidecar_path(fname)}) is missing. "
                        "Cannot load: the sidecar records the class list and part layout."
                    ) from exc
                raise
            self.classes_ = np.array([0.0, 1.0], dtype=np.float32)
            self._is_multiclass = False
            self._ovr_models = []
            self.cat_features_ = []
            self.cat_mappings_ = {}
        return self

