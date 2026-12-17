"""Model quality diagnostics for Modified Logistic Regression and fairly CV-tuned baselines.

Computes and saves `results/model_diagnostics.json`:
1. Exact 5x10 Repeated Stratified CV Train vs. Test scores & generalization gaps
   (overfitting / underfitting check) using the identical tuned pipelines as
   `src/run_experiments.py`.
2. Per-fold 50-fold test accuracy distributions (for fold-stability boxplots).
3. Stratified Learning Curve for Modified Logistic Regression (Auto-tau & Full) across training
   sizes from ~99 to 329 patients (3x10 Stratified CV = 30 folds per size).
4. CPU inference latency benchmark (milliseconds per patient).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_loader import CLINICAL_INDICES, load_dermatology_data
from src.modified_logreg import ModifiedLogisticRegression
from src.run_experiments import C_GRID, make_pipeline, make_tuned


RESULTS_DIR = Path("results")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, X, y = load_dermatology_data()
    classes = np.unique(y)

    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=42)
    splits = list(cv.split(X, y))

    print("1/3 Computing exact 5x10 CV Train vs. Test generalization gaps...", flush=True)
    baseline_specs = [
        (
            "Clinical-Only LogReg (CV-Tuned, 12f)",
            make_pipeline(LogisticRegressionCV(Cs=list(C_GRID), cv=5, class_weight="balanced", scoring="neg_log_loss", max_iter=2000, random_state=42)),
            CLINICAL_INDICES,
        ),
        (
            "Decision Tree (CV-Tuned)",
            make_tuned(DecisionTreeClassifier(random_state=42), {"clf__max_depth": [None, 5, 8, 12], "clf__min_samples_leaf": [1, 2, 4]}),
            None,
        ),
        (
            "KNN (CV-Tuned)",
            make_tuned(KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}),
            None,
        ),
        (
            "Logistic Regression (CV-Tuned)",
            make_pipeline(LogisticRegressionCV(Cs=list(C_GRID), cv=5, class_weight="balanced", scoring="neg_log_loss", max_iter=2000, random_state=42)),
            None,
        ),
        (
            "RBF SVM (CV-Tuned)",
            make_tuned(SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42), {"clf__C": [0.5, 1.0, 2.0, 4.0, 8.0], "clf__gamma": ["scale", 0.02, 0.05]}),
            None,
        ),
        (
            "Random Forest (CV-Tuned)",
            make_tuned(RandomForestClassifier(n_estimators=200, random_state=42), {"clf__max_features": ["sqrt", 0.3, 0.5], "clf__min_samples_leaf": [1, 2]}),
            None,
        ),
        (
            "Extra Trees (CV-Tuned)",
            make_tuned(ExtraTreesClassifier(n_estimators=200, random_state=42), {"clf__max_features": ["sqrt", 0.3, 0.5], "clf__min_samples_leaf": [1, 2]}),
            None,
        ),
    ]

    gen_results: dict[str, dict] = {}
    for name, model, f_idx in baseline_specs:
        X_use = X if f_idx is None else X[:, f_idx]
        tr_accs, te_accs, tr_f1s, te_f1s, tr_lls, te_lls = [], [], [], [], [], []
        for tr, te in splits:
            m = clone(model)
            m.fit(X_use[tr], y[tr])
            pr_tr, pb_tr = m.predict(X_use[tr]), m.predict_proba(X_use[tr])
            pr_te, pb_te = m.predict(X_use[te]), m.predict_proba(X_use[te])
            tr_accs.append(accuracy_score(y[tr], pr_tr))
            te_accs.append(accuracy_score(y[te], pr_te))
            tr_f1s.append(f1_score(y[tr], pr_tr, average="macro"))
            te_f1s.append(f1_score(y[te], pr_te, average="macro"))
            tr_lls.append(log_loss(y[tr], pb_tr, labels=classes))
            te_lls.append(log_loss(y[te], pb_te, labels=classes))
        gen_results[name] = {
            "train_acc_mean": float(np.mean(tr_accs)),
            "train_acc_std": float(np.std(tr_accs)),
            "test_acc_mean": float(np.mean(te_accs)),
            "test_acc_std": float(np.std(te_accs)),
            "acc_gap": float(np.mean(tr_accs) - np.mean(te_accs)),
            "train_f1_mean": float(np.mean(tr_f1s)),
            "test_f1_mean": float(np.mean(te_f1s)),
            "f1_gap": float(np.mean(tr_f1s) - np.mean(te_f1s)),
            "train_ll_mean": float(np.mean(tr_lls)),
            "test_ll_mean": float(np.mean(te_lls)),
            "fold_test_accs": [float(v) for v in te_accs],
        }
        r = gen_results[name]
        print(
            f"  {name:38s} | Train: {r['train_acc_mean']*100:6.2f}% | Test: {r['test_acc_mean']*100:6.2f}% "
            f"± {r['test_acc_std']*100:4.2f}% | Gap: {r['acc_gap']*100:+5.2f}%",
            flush=True,
        )

    # Modified Logistic Regression (Auto-tau & Full) on the exact same 50 splits
    dg_store = {
        "Modified LogReg (Auto-tau)": {"tr_a": [], "te_a": [], "tr_f": [], "te_f": [], "tr_l": [], "te_l": []},
        "Modified LogReg (Full, tau=1.00)": {"tr_a": [], "te_a": [], "tr_f": [], "te_f": [], "tr_l": [], "te_l": []},
    }
    for tr, te in splits:
        dg = ModifiedLogisticRegression(
            c_grid=C_GRID,
            fusion_mode="log_linear",
            tau="auto",
            auto_tol=0.003,
            alpha_reg=0.05,
            class_weight="balanced",
            inner_folds=5,
            random_state=42,
        )
        dg.fit(X[tr], y[tr])
        for label, tval in [("Modified LogReg (Auto-tau)", None), ("Modified LogReg (Full, tau=1.00)", 1.0)]:
            pr_tr, pb_tr, _ = dg.predict_with_routing(X[tr], tau=tval)
            pr_te, pb_te, _ = dg.predict_with_routing(X[te], tau=tval)
            dg_store[label]["tr_a"].append(accuracy_score(y[tr], pr_tr))
            dg_store[label]["te_a"].append(accuracy_score(y[te], pr_te))
            dg_store[label]["tr_f"].append(f1_score(y[tr], pr_tr, average="macro"))
            dg_store[label]["te_f"].append(f1_score(y[te], pr_te, average="macro"))
            dg_store[label]["tr_l"].append(log_loss(y[tr], pb_tr, labels=classes))
            dg_store[label]["te_l"].append(log_loss(y[te], pb_te, labels=classes))

    for label, d in dg_store.items():
        gen_results[label] = {
            "train_acc_mean": float(np.mean(d["tr_a"])),
            "train_acc_std": float(np.std(d["tr_a"])),
            "test_acc_mean": float(np.mean(d["te_a"])),
            "test_acc_std": float(np.std(d["te_a"])),
            "acc_gap": float(np.mean(d["tr_a"]) - np.mean(d["te_a"])),
            "train_f1_mean": float(np.mean(d["tr_f"])),
            "test_f1_mean": float(np.mean(d["te_f"])),
            "f1_gap": float(np.mean(d["tr_f"]) - np.mean(d["te_f"])),
            "train_ll_mean": float(np.mean(d["tr_l"])),
            "test_ll_mean": float(np.mean(d["te_l"])),
            "fold_test_accs": [float(v) for v in d["te_a"]],
        }
        r = gen_results[label]
        print(
            f"  {label:38s} | Train: {r['train_acc_mean']*100:6.2f}% | Test: {r['test_acc_mean']*100:6.2f}% "
            f"± {r['test_acc_std']*100:4.2f}% | Gap: {r['acc_gap']*100:+5.2f}%",
            flush=True,
        )

    # 2. Stratified Learning Curve (3x10 Stratified CV = 30 folds per training size)
    print("\n2/3 Computing Modified LogReg Learning Curve across sample sizes...", flush=True)
    lc_cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)
    lc_splits = list(lc_cv.split(X, y))
    fractions = [0.30, 0.45, 0.60, 0.75, 0.90, 1.00]
    lc_records = []

    for frac in fractions:
        tr_auto, te_auto, tr_full, te_full, n_used = [], [], [], [], []
        for f_idx, (tr, te) in enumerate(lc_splits):
            if frac < 1.0:
                sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=42 + f_idx)
                sub_rel, _ = next(sss.split(X[tr], y[tr]))
                tr_sub = tr[sub_rel]
            else:
                tr_sub = tr
            n_used.append(len(tr_sub))
            dg = ModifiedLogisticRegression(
                c_grid=C_GRID,
                fusion_mode="log_linear",
                tau="auto",
                auto_tol=0.003,
                alpha_reg=0.05,
                class_weight="balanced",
                inner_folds=5,
                random_state=42,
            )
            dg.fit(X[tr_sub], y[tr_sub])
            p_tr_a, _, _ = dg.predict_with_routing(X[tr_sub], tau=None)
            p_te_a, _, _ = dg.predict_with_routing(X[te], tau=None)
            p_tr_f, _, _ = dg.predict_with_routing(X[tr_sub], tau=1.0)
            p_te_f, _, _ = dg.predict_with_routing(X[te], tau=1.0)
            tr_auto.append(accuracy_score(y[tr_sub], p_tr_a))
            te_auto.append(accuracy_score(y[te], p_te_a))
            tr_full.append(accuracy_score(y[tr_sub], p_tr_f))
            te_full.append(accuracy_score(y[te], p_te_f))

        rec = {
            "fraction": float(frac),
            "n_train_mean": float(np.mean(n_used)),
            "auto_train_mean": float(np.mean(tr_auto)),
            "auto_train_std": float(np.std(tr_auto)),
            "auto_test_mean": float(np.mean(te_auto)),
            "auto_test_std": float(np.std(te_auto)),
            "full_train_mean": float(np.mean(tr_full)),
            "full_train_std": float(np.std(tr_full)),
            "full_test_mean": float(np.mean(te_full)),
            "full_test_std": float(np.std(te_full)),
        }
        lc_records.append(rec)
        print(
            f"  N_train={rec['n_train_mean']:5.1f} ({frac*100:3.0f}%) | "
            f"Auto-tau Train: {rec['auto_train_mean']*100:5.2f}% / Val: {rec['auto_test_mean']*100:5.2f}% ± {rec['auto_test_std']*100:4.2f}% | "
            f"Full Train: {rec['full_train_mean']*100:5.2f}% / Val: {rec['full_test_mean']*100:5.2f}%",
            flush=True,
        )

    # 3. CPU Inference Speed Benchmark
    print("\n3/3 Measuring CPU inference latency...", flush=True)
    dg_full = ModifiedLogisticRegression(c_grid=C_GRID, fusion_mode="log_linear", tau="auto", random_state=42).fit(X, y)
    et_full = make_pipeline(ExtraTreesClassifier(n_estimators=200, random_state=42)).fit(X, y)

    n_runs = 200
    t0 = time.perf_counter()
    for _ in range(n_runs):
        dg_full.predict_with_routing(X)
    dg_ms_per_patient = ((time.perf_counter() - t0) / (n_runs * len(X))) * 1000.0

    t0 = time.perf_counter()
    for _ in range(n_runs):
        et_full.predict_proba(X)
    et_ms_per_patient = ((time.perf_counter() - t0) / (n_runs * len(X))) * 1000.0

    print(f"  Modified LogReg (Auto-tau): {dg_ms_per_patient:.4f} ms/patient | Extra Trees: {et_ms_per_patient:.4f} ms/patient", flush=True)

    payload = {
        "generalization_5x10cv": gen_results,
        "learning_curve_3x10cv": lc_records,
        "runtime_ms_per_patient": {
            "modified_logreg_auto": float(dg_ms_per_patient),
            "extra_trees": float(et_ms_per_patient),
        },
    }
    out_path = RESULTS_DIR / "model_diagnostics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostics to {out_path}")


if __name__ == "__main__":
    main()
