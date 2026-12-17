"""Two-Stage Modality-Aware Selective-Biopsy Modified Logistic Regression.

A meaningful, clinically grounded modification of standard class-balanced
L2 Multinomial Logistic Regression (`sklearn.linear_model.LogisticRegression`)
tailored to multi-modal erythemato-squamous disease diagnosis:

1. Modality Decomposition with Separate L2 Regularization: Instead of fitting
   a single flat 34-feature Logistic Regression, decouples non-invasive clinical
   features (X_C, 12 dims) from invasive histopathological biopsy features
   (X_H, 22 dims) and tunes C_C and C_H independently via inner CV.
2. Class-Specific Log-Linear Posterior Fusion: Combines the two Logistic
   Regression probability vectors using per-disease weights alpha_c in
   [0.05, 0.95] learned strictly on inner out-of-fold predictions with
   class-balanced negative log-likelihood and L2 shrinkage.
3. Confidence-Gated Selective Biopsy (Auto-tau): Screens patients at Stage 1
   using the clinical Logistic Regression only. High-confidence patients
   (max p_C >= tau) receive an immediate non-invasive diagnosis; only
   uncertain cases are referred to Stage 2 for biopsy-assisted fusion.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import CLINICAL_INDICES, HISTO_INDICES


def _build_logreg_pipeline(C: float, class_weight: Optional[str], random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=C,
                class_weight=class_weight,
                max_iter=2000,
                random_state=random_state,
            ),
        ),
    ])


class ModifiedLogisticRegression(BaseEstimator, ClassifierMixin):
    """Two-stage modality-aware selective-biopsy modification of L2 Logistic Regression.

    Parameters
    ----------
    c_grid : tuple of float, default=(0.25, 0.5, 1.0, 2.0, 4.0)
        Candidate L2 inverse-regularization strengths evaluated independently
        for the clinical and histopathological Logistic Regression models via inner CV.
    fusion_mode : {"log_linear", "linear", "equal_log", "equal_linear"}, default="log_linear"
        Fusion strategy combining clinical and histopathological probabilities at Stage 2.
    tau : float or "auto", default="auto"
        Stage-1 clinical confidence threshold in [0, 1].
        - `tau = 0.0`: clinical-only Logistic Regression (0% biopsy).
        - `tau = 1.0`: always perform Stage-2 dual-modality fusion (100% biopsy).
        - `tau = "auto"`: select the lowest threshold on inner OOF validation
          whose accuracy is within `auto_tol` of full-fusion OOF accuracy.
    auto_tol : float, default=0.003
        Maximum tolerated OOF accuracy drop when `tau="auto"`.
    alpha_reg : float, default=0.05
        L2 regularization pulling learned class weights `alpha_c` toward 0.5.
    class_weight : "balanced" or None, default="balanced"
        Class weighting for both Logistic Regression stages and fusion loss.
    inner_folds : int, default=5
        Number of stratified folds used inside `fit` to select `C_c`, `C_h`,
        optimize `alpha_c`, and pick `Auto-tau` without touching outer test data.
    clinical_indices : sequence of int, optional
        Column indices belonging to the clinical modality.
    histo_indices : sequence of int, optional
        Column indices belonging to the histopathological modality.
    random_state : int, default=42
        Random seed for deterministic inner CV splits and solvers.
    """

    def __init__(
        self,
        c_grid: Iterable[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
        fusion_mode: str = "log_linear",
        tau: float | str = "auto",
        auto_tol: float = 0.003,
        alpha_reg: float = 0.05,
        class_weight: Optional[str] = "balanced",
        inner_folds: int = 5,
        clinical_indices: Optional[Iterable[int]] = None,
        histo_indices: Optional[Iterable[int]] = None,
        random_state: int = 42,
    ) -> None:
        self.c_grid = c_grid
        self.fusion_mode = fusion_mode
        self.tau = tau
        self.auto_tol = auto_tol
        self.alpha_reg = alpha_reg
        self.class_weight = class_weight
        self.inner_folds = inner_folds
        self.clinical_indices = clinical_indices
        self.histo_indices = histo_indices
        self.random_state = random_state

    @staticmethod
    def fuse_probabilities(
        p_clin: np.ndarray,
        p_histo: np.ndarray,
        alphas: np.ndarray,
        mode: str = "log_linear",
    ) -> np.ndarray:
        """Fuse clinical and histopathological Logistic Regression probabilities."""
        eps = 1e-6
        p_c = np.clip(p_clin, eps, 1.0)
        p_h = np.clip(p_histo, eps, 1.0)

        if mode in ("linear", "equal_linear"):
            fused = alphas[None, :] * p_c + (1.0 - alphas[None, :]) * p_h
            return fused / np.sum(fused, axis=1, keepdims=True)

        if mode in ("log_linear", "equal_log"):
            log_score = alphas[None, :] * np.log(p_c) + (1.0 - alphas[None, :]) * np.log(p_h)
            log_score = log_score - np.max(log_score, axis=1, keepdims=True)
            exp_score = np.exp(log_score)
            return exp_score / np.sum(exp_score, axis=1, keepdims=True)

        raise ValueError(f"Unsupported fusion_mode: {mode}")

    def _get_modality_indices(self) -> Tuple[list[int], list[int]]:
        c_idx = list(CLINICAL_INDICES if self.clinical_indices is None else self.clinical_indices)
        h_idx = list(HISTO_INDICES if self.histo_indices is None else self.histo_indices)
        return c_idx, h_idx

    def _select_modality_logreg_oof(
        self, X_mod: np.ndarray, y: np.ndarray, splits: list[Tuple[np.ndarray, np.ndarray]]
    ) -> Tuple[float, np.ndarray]:
        """Select optimal L2 C via inner CV OOF negative log-loss."""
        c_candidates = tuple(self.c_grid)
        n_samples = len(y)
        n_classes = len(self.classes_)

        best_c = c_candidates[0]
        best_loss = np.inf
        best_oof = None

        for C in c_candidates:
            oof = np.zeros((n_samples, n_classes), dtype=float)
            for tr, va in splits:
                pipe = _build_logreg_pipeline(C, self.class_weight, self.random_state)
                pipe.fit(X_mod[tr], y[tr])
                oof[va] = pipe.predict_proba(X_mod[va])
            loss = log_loss(y, oof, labels=self.classes_)
            if loss < best_loss:
                best_loss = loss
                best_c = C
                best_oof = oof

        return float(best_c), best_oof

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModifiedLogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[c] for c in y], dtype=int)

        c_idx, h_idx = self._get_modality_indices()
        X_c = X[:, c_idx]
        X_h = X[:, h_idx]

        skf = StratifiedKFold(
            n_splits=self.inner_folds, shuffle=True, random_state=self.random_state
        )
        splits = list(skf.split(X, y))

        # 1. Independent modality-specific L2 regularization selection via inner OOF CV
        self.best_c_clinical_, oof_c = self._select_modality_logreg_oof(X_c, y, splits)
        self.best_c_histo_, oof_h = self._select_modality_logreg_oof(X_h, y, splits)

        # 2. Learn class-specific modality fusion weights alpha_c on inner OOF predictions
        if self.fusion_mode in ("equal_linear", "equal_log"):
            self.alphas_ = np.full(n_classes, 0.5, dtype=float)
        else:
            if self.class_weight == "balanced":
                counts = np.bincount(y_idx, minlength=n_classes)
                sample_w = (len(y) / (n_classes * counts))[y_idx]
            else:
                sample_w = np.ones(len(y), dtype=float)

            def objective(alphas: np.ndarray) -> float:
                probs = self.fuse_probabilities(oof_c, oof_h, alphas, self.fusion_mode)
                p_true = np.clip(probs[np.arange(len(y)), y_idx], 1e-6, 1.0)
                nll = -float(np.average(np.log(p_true), weights=sample_w))
                reg = float(self.alpha_reg * np.mean((alphas - 0.5) ** 2))
                return nll + reg

            res = minimize(
                objective,
                x0=np.full(n_classes, 0.5, dtype=float),
                bounds=[(0.05, 0.95)] * n_classes,
                method="L-BFGS-B",
            )
            self.alphas_ = res.x.astype(float)

        # 3. Determine operating confidence threshold tau_
        if self.tau == "auto":
            oof_fused = self.fuse_probabilities(oof_c, oof_h, self.alphas_, self.fusion_mode)
            full_acc = float(np.mean(self.classes_[np.argmax(oof_fused, axis=1)] == y))
            conf_oof = np.max(oof_c, axis=1)
            selected_tau = 1.0
            for cand_tau in np.linspace(0.60, 0.99, 40):
                need_b = conf_oof < cand_tau
                probs = np.where(need_b[:, None], oof_fused, oof_c)
                acc = float(np.mean(self.classes_[np.argmax(probs, axis=1)] == y))
                if acc >= full_acc - self.auto_tol:
                    selected_tau = float(cand_tau)
                    break
            self.tau_ = selected_tau
        else:
            self.tau_ = float(self.tau)

        # 4. Fit final clinical and histopathological Logistic Regression models on training data
        self.clinical_model_ = _build_logreg_pipeline(
            self.best_c_clinical_, self.class_weight, self.random_state
        ).fit(X_c, y)
        self.histo_model_ = _build_logreg_pipeline(
            self.best_c_histo_, self.class_weight, self.random_state
        ).fit(X_h, y)

        return self

    def predict_stage_probabilities(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p_clinical, p_histo, p_fused) for analysis and threshold sweeps."""
        X = np.asarray(X, dtype=float)
        c_idx, h_idx = self._get_modality_indices()
        p_c = self.clinical_model_.predict_proba(X[:, c_idx])
        p_h = self.histo_model_.predict_proba(X[:, h_idx])
        p_f = self.fuse_probabilities(p_c, p_h, self.alphas_, self.fusion_mode)
        return p_c, p_h, p_f

    def predict_with_routing(
        self, X: np.ndarray, tau: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict labels, probabilities, and boolean biopsy routing decisions."""
        X = np.asarray(X, dtype=float)
        c_idx, h_idx = self._get_modality_indices()
        threshold = self.tau_ if tau is None else float(tau)

        # Stage 1: Clinical-only Logistic Regression screening
        p_c = self.clinical_model_.predict_proba(X[:, c_idx])
        conf_c = np.max(p_c, axis=1)
        need_biopsy = conf_c < threshold

        # Stage 2: Only referred samples access histopathological features
        probs = p_c.copy()
        if np.any(need_biopsy):
            p_h = self.histo_model_.predict_proba(X[need_biopsy][:, h_idx])
            probs[need_biopsy] = self.fuse_probabilities(
                p_c[need_biopsy], p_h, self.alphas_, self.fusion_mode
            )

        preds = self.classes_[np.argmax(probs, axis=1)]
        return preds, probs, need_biopsy

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _, _ = self.predict_with_routing(X)
        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, probs, _ = self.predict_with_routing(X)
        return probs
