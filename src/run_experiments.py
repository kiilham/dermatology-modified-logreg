"""Full reproducible experimental benchmark for Modified Logistic Regression vs. fairly CV-tuned baselines.

Evaluates all models on identical 5x10 Repeated Stratified Cross-Validation
splits (50 folds total) with strict leakage-free preprocessing and inner 5-fold
hyperparameter tuning inside each outer training fold.

Also computes:
- Nadeau & Bengio (2003) corrected resampled t-tests for repeated CV
- Stage-1 clinical safety metrics (error rate on non-biopsied patients)
- Stage-1 calibration diagnostics (10-bin ECE, multi-class Brier score, reliability curve)
"""

from __future__ import annotations

import json
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from scipy.stats import ttest_rel, wilcoxon
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import (
    CLASS_NAMES,
    CLINICAL_INDICES,
    HISTO_INDICES,
    SHORT_CLASS_NAMES,
    load_dermatology_data,
)
from src.modified_logreg import ModifiedLogisticRegression


RESULTS_DIR = Path("results")
C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def make_tuned(clf, param_grid: dict, scoring: str = "neg_log_loss") -> GridSearchCV:
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return GridSearchCV(
        make_pipeline(clf),
        param_grid=param_grid,
        cv=inner_cv,
        scoring=scoring,
        n_jobs=-1,
    )


def compute_calibration_metrics(probs: np.ndarray, y_true: np.ndarray, classes: np.ndarray, n_bins: int = 10) -> dict:
    """Compute 10-bin Expected Calibration Error (ECE), multi-class Brier score, and reliability bins."""
    conf = np.max(probs, axis=1)
    preds = classes[np.argmax(probs, axis=1)]
    correct = (preds == y_true).astype(float)

    # Multi-class Brier score
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_onehot = np.zeros_like(probs)
    for i, yv in enumerate(y_true):
        y_onehot[i, class_to_idx[yv]] = 1.0
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(conf[mask]))
            ece += (cnt / n) * abs(acc_b - conf_b)
            bins_info.append({
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": cnt,
                "mean_confidence": conf_b,
                "empirical_accuracy": acc_b,
            })
        else:
            bins_info.append({
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": 0,
                "mean_confidence": None,
                "empirical_accuracy": None,
            })

    return {
        "ece_10bin": float(ece),
        "brier_score": brier,
        "overall_accuracy": float(np.mean(correct)),
        "mean_confidence": float(np.mean(conf)),
        "bins": bins_info,
    }


def evaluate_standard_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    feature_indices: list[int] | None = None,
    biopsy_rate: float = 1.0,
) -> dict:
    classes = np.unique(y)
    accs, f1s, precs, recs, lls = [], [], [], [], []
    all_true, all_pred = [], []

    X_use = X if feature_indices is None else X[:, feature_indices]

    for tr, te in splits:
        m = clone(model)
        m.fit(X_use[tr], y[tr])
        preds = m.predict(X_use[te])
        probs = m.predict_proba(X_use[te])

        accs.append(accuracy_score(y[te], preds))
        f1s.append(f1_score(y[te], preds, average="macro"))
        precs.append(precision_score(y[te], preds, average="macro", zero_division=0))
        recs.append(recall_score(y[te], preds, average="macro", zero_division=0))
        lls.append(log_loss(y[te], probs, labels=classes))

        all_true.append(y[te])
        all_pred.append(preds)

    all_true_arr = np.concatenate(all_true)
    all_pred_arr = np.concatenate(all_pred)
    per_class_f1 = f1_score(all_true_arr, all_pred_arr, labels=classes, average=None)

    return {
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "prec_mean": float(np.mean(precs)),
        "rec_mean": float(np.mean(recs)),
        "logloss_mean": float(np.mean(lls)),
        "logloss_std": float(np.std(lls)),
        "biopsy_rate": float(biopsy_rate),
        "biopsy_saved": float(1.0 - biopsy_rate),
        "fold_accs": [float(v) for v in accs],
        "fold_f1s": [float(v) for v in f1s],
        "fold_lls": [float(v) for v in lls],
        "per_class_f1": [float(v) for v in per_class_f1],
        "y_true": all_true_arr,
        "y_pred": all_pred_arr,
    }


def evaluate_modified_logreg_suite(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    fusion_mode: str = "log_linear",
    c_grid: tuple[float, ...] = C_GRID,
    sweep_taus: list[float] | None = None,
) -> dict:
    classes = np.unique(y)
    taus = sweep_taus or [1.0]
    metrics_by_tau = {
        t: {
            "accs": [],
            "f1s": [],
            "precs": [],
            "recs": [],
            "lls": [],
            "bios": [],
            "y_true": [],
            "y_pred": [],
            "need_bio": [],
        }
        for t in taus
    }
    auto_metrics = {
        "accs": [],
        "f1s": [],
        "precs": [],
        "recs": [],
        "lls": [],
        "bios": [],
        "taus": [],
        "y_true": [],
        "y_pred": [],
        "need_bio": [],
    }
    alphas_list = []
    c_clin_list = []
    c_histo_list = []
    p_clin_all = []
    y_true_all = []

    for tr, te in splits:
        dg = ModifiedLogisticRegression(
            c_grid=c_grid,
            fusion_mode=fusion_mode,
            tau="auto",
            auto_tol=0.003,
            alpha_reg=0.05,
            class_weight="balanced",
            inner_folds=5,
            random_state=42,
        )
        dg.fit(X[tr], y[tr])

        alphas_list.append(dg.alphas_)
        c_clin_list.append(dg.best_c_clinical_)
        c_histo_list.append(dg.best_c_histo_)

        p_c, p_h, p_f = dg.predict_stage_probabilities(X[te])
        conf_c = np.max(p_c, axis=1)
        p_clin_all.append(p_c)
        y_true_all.append(y[te])

        # Evaluate leakage-free inner-CV Auto-tau
        need_auto = conf_c < dg.tau_
        probs_auto = np.where(need_auto[:, None], p_f, p_c)
        preds_auto = classes[np.argmax(probs_auto, axis=1)]
        auto_metrics["accs"].append(accuracy_score(y[te], preds_auto))
        auto_metrics["f1s"].append(f1_score(y[te], preds_auto, average="macro"))
        auto_metrics["precs"].append(precision_score(y[te], preds_auto, average="macro", zero_division=0))
        auto_metrics["recs"].append(recall_score(y[te], preds_auto, average="macro", zero_division=0))
        auto_metrics["lls"].append(log_loss(y[te], probs_auto, labels=classes))
        auto_metrics["bios"].append(float(np.mean(need_auto)))
        auto_metrics["taus"].append(float(dg.tau_))
        auto_metrics["y_true"].append(y[te])
        auto_metrics["y_pred"].append(preds_auto)
        auto_metrics["need_bio"].append(need_auto)

        # Evaluate explicit tau sensitivity sweep
        for t in taus:
            need_b = conf_c < t
            probs = np.where(need_b[:, None], p_f, p_c)
            preds = classes[np.argmax(probs, axis=1)]
            d = metrics_by_tau[t]
            d["accs"].append(accuracy_score(y[te], preds))
            d["f1s"].append(f1_score(y[te], preds, average="macro"))
            d["precs"].append(precision_score(y[te], preds, average="macro", zero_division=0))
            d["recs"].append(recall_score(y[te], preds, average="macro", zero_division=0))
            d["lls"].append(log_loss(y[te], probs, labels=classes))
            d["bios"].append(float(np.mean(need_b)))
            d["y_true"].append(y[te])
            d["y_pred"].append(preds)
            d["need_bio"].append(need_b)

    def summarize(d: dict) -> dict:
        yt = np.concatenate(d["y_true"])
        yp = np.concatenate(d["y_pred"])
        nb = np.concatenate(d["need_bio"])
        skipped = ~nb
        n_skip = int(np.sum(skipped))
        n_skip_err = int(np.sum(skipped & (yp != yt)))
        skip_err_rate = float(n_skip_err / n_skip) if n_skip > 0 else 0.0
        return {
            "acc_mean": float(np.mean(d["accs"])),
            "acc_std": float(np.std(d["accs"])),
            "f1_mean": float(np.mean(d["f1s"])),
            "f1_std": float(np.std(d["f1s"])),
            "prec_mean": float(np.mean(d["precs"])),
            "rec_mean": float(np.mean(d["recs"])),
            "logloss_mean": float(np.mean(d["lls"])),
            "logloss_std": float(np.std(d["lls"])),
            "biopsy_rate": float(np.mean(d["bios"])),
            "biopsy_saved": float(1.0 - np.mean(d["bios"])),
            "skipped_count": n_skip,
            "skipped_errors": n_skip_err,
            "skipped_acc": float(1.0 - skip_err_rate),
            "skipped_err_rate": skip_err_rate,
            "fold_accs": [float(v) for v in d["accs"]],
            "fold_f1s": [float(v) for v in d["f1s"]],
            "fold_lls": [float(v) for v in d["lls"]],
            "per_class_f1": [float(v) for v in f1_score(yt, yp, labels=classes, average=None)],
            "per_class_prec": [float(v) for v in precision_score(yt, yp, labels=classes, average=None, zero_division=0)],
            "per_class_rec": [float(v) for v in recall_score(yt, yp, labels=classes, average=None, zero_division=0)],
            "per_class_biopsy_rate": [float(np.mean(nb[yt == c])) for c in classes],
            "y_true": yt,
            "y_pred": yp,
            "need_bio": nb,
        }

    out_by_tau = {t: summarize(metrics_by_tau[t]) for t in taus}
    out_auto = summarize(auto_metrics)
    out_auto["tau_mean"] = float(np.mean(auto_metrics["taus"]))
    out_auto["tau_std"] = float(np.std(auto_metrics["taus"]))

    p_clin_mat = np.vstack(p_clin_all)
    y_true_vec = np.concatenate(y_true_all)
    cal_metrics = compute_calibration_metrics(p_clin_mat, y_true_vec, classes, n_bins=10)

    return {
        "by_tau": out_by_tau,
        "auto": out_auto,
        "calibration_stage1": cal_metrics,
        "alphas_mean": np.mean(alphas_list, axis=0).tolist(),
        "alphas_std": np.std(alphas_list, axis=0).tolist(),
        "c_clin_mean": float(np.mean(c_clin_list)),
        "c_histo_mean": float(np.mean(c_histo_list)),
        "p_clin_all": p_clin_mat,
        "y_true_all": y_true_vec,
    }


def paired_stat_test(scores_a: list[float], scores_b: list[float], n_splits: int = 10) -> dict:
    """Compute Nadeau & Bengio (2003) corrected resampled t-test + uncorrected references."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    J = len(diff)
    mean_diff = float(np.mean(diff))
    var_diff = float(np.var(diff, ddof=1))

    # Nadeau & Bengio (2003) corrected variance for K-fold repeated CV: (1/J + n_test/n_train) * s_d^2
    test_train_ratio = 1.0 / (n_splits - 1.0)
    se_nb = float(np.sqrt((1.0 / J + test_train_ratio) * var_diff))
    if se_nb < 1e-12:
        nb_t, nb_p = 0.0, 1.0
    else:
        nb_t = float(mean_diff / se_nb)
        nb_p = float(2.0 * (1.0 - t_dist.cdf(abs(nb_t), df=J - 1)))

    # Uncorrected paired t-test & Wilcoxon kept as reference only
    t_stat, t_p = ttest_rel(a, b)
    try:
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    return {
        "mean_diff": mean_diff,
        "nb_t_stat": nb_t,
        "nb_pvalue": nb_p,
        "uncorrected_t_stat": float(t_stat),
        "uncorrected_t_pvalue": float(t_p),
        "uncorrected_wilcoxon_stat": float(w_stat),
        "uncorrected_wilcoxon_pvalue": float(w_p),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df, X, y = load_dermatology_data()
    classes = np.unique(y)

    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)
    splits = list(cv.split(X, y))

    print(f"Loaded Dermatology Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(classes)} classes.")
    print(f"Running Fair Nested 5x10 Repeated Stratified Cross-Validation ({len(splits)} folds)...\n", flush=True)

    # 1. Fairly CV-tuned baselines + single-modality references
    baseline_specs = [
        ("Clinical-Only LogReg (CV-Tuned, 12f)", make_pipeline(LogisticRegressionCV(Cs=list(C_GRID), cv=5, class_weight="balanced", scoring="neg_log_loss", max_iter=2000, random_state=42)), CLINICAL_INDICES, 0.0),
        ("Histo-Only LogReg (CV-Tuned, 22f)", make_pipeline(LogisticRegressionCV(Cs=list(C_GRID), cv=5, class_weight="balanced", scoring="neg_log_loss", max_iter=2000, random_state=42)), HISTO_INDICES, 1.0),
        ("Gaussian Naive Bayes", make_pipeline(GaussianNB()), None, 1.0),
        ("Decision Tree (CV-Tuned)", make_tuned(DecisionTreeClassifier(random_state=42), {"clf__max_depth": [None, 5, 8, 12], "clf__min_samples_leaf": [1, 2, 4]}), None, 1.0),
        ("KNN (CV-Tuned)", make_tuned(KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}), None, 1.0),
        ("MLP Neural Network (CV-Tuned)", make_tuned(MLPClassifier(max_iter=500, random_state=42), {"clf__hidden_layer_sizes": [(64, 32), (64,)], "clf__alpha": [1e-4, 1e-2, 1e-1]}), None, 1.0),
        ("Logistic Regression (CV-Tuned)", make_pipeline(LogisticRegressionCV(Cs=list(C_GRID), cv=5, class_weight="balanced", scoring="neg_log_loss", max_iter=2000, random_state=42)), None, 1.0),
        ("Linear SVM (CV-Tuned)", make_tuned(SVC(kernel="linear", class_weight="balanced", probability=True, random_state=42), {"clf__C": list(C_GRID)}), None, 1.0),
        ("RBF SVM (CV-Tuned)", make_tuned(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42), {"clf__C": [0.5, 1.0, 2.0, 4.0, 8.0], "clf__gamma": ["scale", 0.02, 0.05]}), None, 1.0),
        ("Random Forest (CV-Tuned)", make_tuned(RandomForestClassifier(n_estimators=200, random_state=42), {"clf__max_features": ["sqrt", 0.3, 0.5], "clf__min_samples_leaf": [1, 2]}), None, 1.0),
        ("Extra Trees (CV-Tuned)", make_tuned(ExtraTreesClassifier(n_estimators=200, random_state=42), {"clf__max_features": ["sqrt", 0.3, 0.5], "clf__min_samples_leaf": [1, 2]}), None, 1.0),
    ]

    baseline_results = {}
    for name, mdl, f_idx, b_rate in baseline_specs:
        res = evaluate_standard_model(mdl, X, y, splits, feature_indices=f_idx, biopsy_rate=b_rate)
        baseline_results[name] = res
        print(
            f"{name:38s} | Acc: {res['acc_mean']*100:5.2f} ± {res['acc_std']*100:4.2f}% "
            f"| F1: {res['f1_mean']*100:5.2f} ± {res['f1_std']*100:4.2f}% "
            f"| LL: {res['logloss_mean']:.4f} | Bio: {res['biopsy_rate']*100:5.1f}%",
            flush=True,
        )

    # 2. Modified Logistic Regression & Fusion Ablation Variants
    tau_grid = [0.00, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.97, 0.98, 0.99, 1.00]
    print("\nRunning Modified Logistic Regression (Full Suite + Auto-tau + Calibration + Safety)...", flush=True)
    dg_main = evaluate_modified_logreg_suite(X, y, splits, fusion_mode="log_linear", c_grid=C_GRID, sweep_taus=tau_grid)

    print("Running Ablation Variants (equal_linear, linear, equal_log, fixed-C=1.0)...", flush=True)
    dg_eq_lin = evaluate_modified_logreg_suite(X, y, splits, fusion_mode="equal_linear", c_grid=C_GRID, sweep_taus=[1.0])
    dg_lin = evaluate_modified_logreg_suite(X, y, splits, fusion_mode="linear", c_grid=C_GRID, sweep_taus=[1.0])
    dg_eq_log = evaluate_modified_logreg_suite(X, y, splits, fusion_mode="equal_log", c_grid=C_GRID, sweep_taus=[1.0])
    dg_fixed_c = evaluate_modified_logreg_suite(X, y, splits, fusion_mode="log_linear", c_grid=(1.0,), sweep_taus=[1.0])

    # Print Modified LogReg operating points with Stage-1 safety error rate!
    print("\n=== MODIFIED LOGISTIC REGRESSION OPERATING POINTS & STAGE-1 SAFETY ===", flush=True)
    for label, res in [
        (f"Modified LogReg (Auto-tau, mean={dg_main['auto']['tau_mean']:.2f})", dg_main["auto"]),
        ("Modified LogReg (Pre-spec tau=0.90)", dg_main["by_tau"][0.90]),
        ("Modified LogReg (Pre-spec tau=0.95)", dg_main["by_tau"][0.95]),
        ("Modified LogReg (Sensitivity tau=0.97)", dg_main["by_tau"][0.97]),
        ("Modified LogReg (Full Fusion, tau=1.00)", dg_main["by_tau"][1.00]),
    ]:
        print(
            f"{label:38s} | Acc: {res['acc_mean']*100:5.2f} ± {res['acc_std']*100:4.2f}% "
            f"| F1: {res['f1_mean']*100:5.2f} ± {res['f1_std']*100:4.2f}% "
            f"| LL: {res['logloss_mean']:.4f} | Bio: {res['biopsy_rate']*100:5.1f}% "
            f"| Saved: {res['biopsy_saved']*100:5.1f}% | S1-Skip-Err: {res['skipped_err_rate']*100:4.2f}% "
            f"({res['skipped_errors']}/{res['skipped_count']})",
            flush=True,
        )

    cal = dg_main["calibration_stage1"]
    print(f"\nStage-1 Clinical Expert Calibration: ECE (10-bin) = {cal['ece_10bin']:.4f} ({cal['ece_10bin']*100:.2f}%), Brier = {cal['brier_score']:.4f}", flush=True)
    print(f"Selected regularization: C_clinical = {dg_main['c_clin_mean']:.2f}, C_histo = {dg_main['c_histo_mean']:.2f}")
    print("Learned clinical modality weights (alpha_c):", np.round(dg_main["alphas_mean"], 3))

    # 3. Save benchmark_results.csv
    benchmark_rows = []
    for name, r in baseline_results.items():
        category = "Single-Modality" if "Only" in name else "Full-Feature Baseline"
        benchmark_rows.append({
            "Model": name,
            "Category": category,
            "Accuracy_Mean": r["acc_mean"],
            "Accuracy_Std": r["acc_std"],
            "MacroF1_Mean": r["f1_mean"],
            "MacroF1_Std": r["f1_std"],
            "Precision_Mean": r["prec_mean"],
            "Recall_Mean": r["rec_mean"],
            "LogLoss_Mean": r["logloss_mean"],
            "LogLoss_Std": r["logloss_std"],
            "Biopsy_Rate": r["biopsy_rate"],
            "Biopsy_Saved": r["biopsy_saved"],
            "Skipped_Count": 0,
            "Skipped_Errors": 0,
            "Skipped_Acc": np.nan,
            "Skipped_Err_Rate": np.nan,
        })

    for name, r in [
        ("Modified LogReg (Auto-tau)", dg_main["auto"]),
        ("Modified LogReg (tau=0.90)", dg_main["by_tau"][0.90]),
        ("Modified LogReg (tau=0.95)", dg_main["by_tau"][0.95]),
        ("Modified LogReg (Full, tau=1.00)", dg_main["by_tau"][1.00]),
    ]:
        benchmark_rows.append({
            "Model": name,
            "Category": "Modified Logistic Regression",
            "Accuracy_Mean": r["acc_mean"],
            "Accuracy_Std": r["acc_std"],
            "MacroF1_Mean": r["f1_mean"],
            "MacroF1_Std": r["f1_std"],
            "Precision_Mean": r["prec_mean"],
            "Recall_Mean": r["rec_mean"],
            "LogLoss_Mean": r["logloss_mean"],
            "LogLoss_Std": r["logloss_std"],
            "Biopsy_Rate": r["biopsy_rate"],
            "Biopsy_Saved": r["biopsy_saved"],
            "Skipped_Count": r["skipped_count"],
            "Skipped_Errors": r["skipped_errors"],
            "Skipped_Acc": r["skipped_acc"],
            "Skipped_Err_Rate": r["skipped_err_rate"],
        })
    pd.DataFrame(benchmark_rows).to_csv(RESULTS_DIR / "benchmark_results.csv", index=False)

    # 4. Save ablation_results.csv
    ablation_specs = [
        ("A1: Clinical-Only Expert (CV-Tuned, 12f)", baseline_results["Clinical-Only LogReg (CV-Tuned, 12f)"]),
        ("A2: Histopathology-Only Expert (CV-Tuned, 22f)", baseline_results["Histo-Only LogReg (CV-Tuned, 22f)"]),
        ("A3: Early-Fusion LogReg (CV-Tuned, 34f)", baseline_results["Logistic Regression (CV-Tuned)"]),
        ("A4: Dual-Modality Equal Linear LogReg (alpha=0.5)", dg_eq_lin["by_tau"][1.0]),
        ("A5: Dual-Modality Learned Linear LogReg (alpha_c)", dg_lin["by_tau"][1.0]),
        ("A6: Dual-Modality Equal Log-Linear LogReg (alpha=0.5)", dg_eq_log["by_tau"][1.0]),
        ("A7: Modified LogReg Fixed-C=1.0 Log-Linear (alpha_c)", dg_fixed_c["by_tau"][1.0]),
        ("A8: Modified LogReg Full Auto-C Log-Linear (tau=1.00)", dg_main["by_tau"][1.0]),
        ("A9: Modified LogReg Auto-tau (Inner-CV Selected)", dg_main["auto"]),
        ("A10: Modified LogReg Pre-Specified (tau=0.95)", dg_main["by_tau"][0.95]),
        ("A11: Modified LogReg Pre-Specified (tau=0.90)", dg_main["by_tau"][0.90]),
    ]
    ablation_rows = [
        {
            "Variant": name,
            "Accuracy_Mean": r["acc_mean"],
            "Accuracy_Std": r["acc_std"],
            "MacroF1_Mean": r["f1_mean"],
            "MacroF1_Std": r["f1_std"],
            "LogLoss_Mean": r["logloss_mean"],
            "Biopsy_Rate": r["biopsy_rate"],
            "Biopsy_Saved": r["biopsy_saved"],
            "Skipped_Err_Rate": r.get("skipped_err_rate", np.nan),
        }
        for name, r in ablation_specs
    ]
    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "ablation_results.csv", index=False)

    # 5. Save selective_biopsy_curve.csv (now including Stage-1 Skipped-Biopsy Safety!)
    curve_rows = []
    for t in tau_grid:
        r = dg_main["by_tau"][t]
        curve_rows.append({
            "tau": t,
            "Biopsy_Rate": r["biopsy_rate"],
            "Biopsy_Saved": r["biopsy_saved"],
            "Accuracy_Mean": r["acc_mean"],
            "Accuracy_Std": r["acc_std"],
            "MacroF1_Mean": r["f1_mean"],
            "MacroF1_Std": r["f1_std"],
            "LogLoss_Mean": r["logloss_mean"],
            "Skipped_Count": r["skipped_count"],
            "Skipped_Errors": r["skipped_errors"],
            "Skipped_Acc": r["skipped_acc"],
            "Skipped_Err_Rate": r["skipped_err_rate"],
        })
    pd.DataFrame(curve_rows).to_csv(RESULTS_DIR / "selective_biopsy_curve.csv", index=False)

    # 6. Save per_class_analysis.csv (including Auto-tau per-class metrics + biopsy rates!)
    counts = df["class"].value_counts().sort_index()
    per_class_rows = []
    for idx, cid in enumerate(classes):
        per_class_rows.append({
            "Class_ID": int(cid),
            "Disease": CLASS_NAMES[int(cid)],
            "Short_Name": SHORT_CLASS_NAMES[int(cid)],
            "Support": int(counts[cid]),
            "Support_Pct": float(counts[cid] / len(df)),
            "Clinical_Only_F1": baseline_results["Clinical-Only LogReg (CV-Tuned, 12f)"]["per_class_f1"][idx],
            "Histo_Only_F1": baseline_results["Histo-Only LogReg (CV-Tuned, 22f)"]["per_class_f1"][idx],
            "EarlyFusion_LogRegCV_F1": baseline_results["Logistic Regression (CV-Tuned)"]["per_class_f1"][idx],
            "ModLogReg_Auto_Prec": dg_main["auto"]["per_class_prec"][idx],
            "ModLogReg_Auto_Rec": dg_main["auto"]["per_class_rec"][idx],
            "ModLogReg_Auto_F1": dg_main["auto"]["per_class_f1"][idx],
            "ModLogReg_tau95_Prec": dg_main["by_tau"][0.95]["per_class_prec"][idx],
            "ModLogReg_tau95_Rec": dg_main["by_tau"][0.95]["per_class_rec"][idx],
            "ModLogReg_tau95_F1": dg_main["by_tau"][0.95]["per_class_f1"][idx],
            "ModLogReg_Full_F1": dg_main["by_tau"][1.00]["per_class_f1"][idx],
            "Alpha_Clinical_Mean": dg_main["alphas_mean"][idx],
            "Alpha_Clinical_Std": dg_main["alphas_std"][idx],
            "Beta_Histo_Mean": 1.0 - dg_main["alphas_mean"][idx],
            "Biopsy_Rate_Auto": dg_main["auto"]["per_class_biopsy_rate"][idx],
            "Biopsy_Rate_tau95": dg_main["by_tau"][0.95]["per_class_biopsy_rate"][idx],
            "Biopsy_Rate_tau90": dg_main["by_tau"][0.90]["per_class_biopsy_rate"][idx],
        })
    pd.DataFrame(per_class_rows).to_csv(RESULTS_DIR / "per_class_analysis.csv", index=False)

    # 7. Save aggregated confusion matrices (including leakage-free Auto-tau!)
    for tag, y_t, y_p in [
        ("modified_logreg_auto", dg_main["auto"]["y_true"], dg_main["auto"]["y_pred"]),
        ("modified_logreg_tau95", dg_main["by_tau"][0.95]["y_true"], dg_main["by_tau"][0.95]["y_pred"]),
        ("modified_logreg_full", dg_main["by_tau"][1.00]["y_true"], dg_main["by_tau"][1.00]["y_pred"]),
        ("early_fusion_lrcv", baseline_results["Logistic Regression (CV-Tuned)"]["y_true"], baseline_results["Logistic Regression (CV-Tuned)"]["y_pred"]),
        ("clinical_only", baseline_results["Clinical-Only LogReg (CV-Tuned, 12f)"]["y_true"], baseline_results["Clinical-Only LogReg (CV-Tuned, 12f)"]["y_pred"]),
    ]:
        cm = confusion_matrix(y_t, y_p, labels=classes)
        cm_df = pd.DataFrame(
            cm,
            index=[SHORT_CLASS_NAMES[int(c)] for c in classes],
            columns=[SHORT_CLASS_NAMES[int(c)] for c in classes],
        )
        cm_df.to_csv(RESULTS_DIR / f"cm_{tag}.csv")

    # 8. Statistical significance tests (Nadeau & Bengio 2003 corrected resampled t-test!)
    dg_full_accs = dg_main["by_tau"][1.00]["fold_accs"]
    dg_full_f1s = dg_main["by_tau"][1.00]["fold_f1s"]
    dg_auto_accs = dg_main["auto"]["fold_accs"]
    dg_auto_f1s = dg_main["auto"]["fold_f1s"]
    dg_95_accs = dg_main["by_tau"][0.95]["fold_accs"]
    dg_95_f1s = dg_main["by_tau"][0.95]["fold_f1s"]

    stats_out = {
        "meta": {
            "n_samples": int(len(df)),
            "n_features": int(X.shape[1]),
            "n_clinical": len(CLINICAL_INDICES),
            "n_histo": len(HISTO_INDICES),
            "cv_protocol": "5x10 Repeated Stratified Cross-Validation (50 folds, nested inner 5-fold CV)",
            "significance_test": "Nadeau & Bengio (2003) corrected resampled t-test (df=49)",
            "c_clinical_mean": dg_main["c_clin_mean"],
            "c_histo_mean": dg_main["c_histo_mean"],
            "auto_tau_mean": dg_main["auto"]["tau_mean"],
            "auto_tau_std": dg_main["auto"]["tau_std"],
            "stage1_ece_10bin": cal["ece_10bin"],
            "stage1_brier": cal["brier_score"],
        },
        "modlogreg_full_vs_baselines": {},
        "modlogreg_auto_vs_baselines": {},
        "modlogreg_tau95_vs_baselines": {},
    }
    compare_names = [k for k in baseline_results.keys() if "Only" not in k]
    for bname in compare_names:
        b = baseline_results[bname]
        stats_out["modlogreg_full_vs_baselines"][bname] = {
            "accuracy": paired_stat_test(dg_full_accs, b["fold_accs"]),
            "macro_f1": paired_stat_test(dg_full_f1s, b["fold_f1s"]),
        }
        stats_out["modlogreg_auto_vs_baselines"][bname] = {
            "accuracy": paired_stat_test(dg_auto_accs, b["fold_accs"]),
            "macro_f1": paired_stat_test(dg_auto_f1s, b["fold_f1s"]),
        }
        stats_out["modlogreg_tau95_vs_baselines"][bname] = {
            "accuracy": paired_stat_test(dg_95_accs, b["fold_accs"]),
            "macro_f1": paired_stat_test(dg_95_f1s, b["fold_f1s"]),
        }

    stats_out["modlogreg_auto_vs_full"] = {
        "accuracy": paired_stat_test(dg_auto_accs, dg_full_accs),
        "macro_f1": paired_stat_test(dg_auto_f1s, dg_full_f1s),
    }
    stats_out["modlogreg_tau95_vs_full"] = {
        "accuracy": paired_stat_test(dg_95_accs, dg_full_accs),
        "macro_f1": paired_stat_test(dg_95_f1s, dg_full_f1s),
    }

    with open(RESULTS_DIR / "statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)

    with open(RESULTS_DIR / "stage1_calibration.json", "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)

    np.savez(
        RESULTS_DIR / "stage1_routing_data.npz",
        p_clin=dg_main["p_clin_all"],
        y_true=dg_main["y_true_all"],
    )

    print("\nAll updated fair-CV results, safety metrics, calibration, and Nadeau-Bengio tests saved to `results/`.", flush=True)


if __name__ == "__main__":
    main()
