"""Interactive / CLI demonstration of Two-Stage Modality-Aware Modified Logistic Regression.

Trains the modified L2 Logistic Regression classifier on the dermatology dataset
and demonstrates how real patient cases are triaged at Stage 1 (clinical symptoms
only) vs. referred to Stage 2 (biopsy-assisted class-specific log-linear fusion).
"""

from __future__ import annotations

import numpy as np

from src.data_loader import CLASS_NAMES, load_dermatology_data
from src.modified_logreg import ModifiedLogisticRegression


def main() -> None:
    df, X, y = load_dermatology_data()

    # Hold out a stratified subset of 30 patients purely for demonstration
    rng = np.random.default_rng(42)
    test_idx = []
    for c in np.unique(y):
        c_idx = np.where(y == c)[0]
        chosen = rng.choice(c_idx, size=min(5, len(c_idx)), replace=False)
        test_idx.extend(chosen.tolist())
    test_idx = np.array(sorted(test_idx))
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[test_idx] = False

    model = ModifiedLogisticRegression(tau="auto", random_state=42)
    model.fit(X[train_mask], y[train_mask])

    print("=" * 78)
    print(f"Modified Logistic Regression Two-Stage Inference Demo (Auto-tau = {model.tau_:.2f})")
    print("=" * 78)
    print(f"Selected L2 regularization -> C_clinical = {model.best_c_clinical_}, C_histo = {model.best_c_histo_}")
    print("Learned clinical modality trust weights (alpha_c):")
    for cid, alpha in zip(model.classes_, model.alphas_):
        print(f"  Class {cid} ({CLASS_NAMES[int(cid)]:25s}): alpha_c = {alpha:.3f} (Biopsy = {1-alpha:.3f})")

    p_c, p_h, p_f = model.predict_stage_probabilities(X[test_idx])
    preds, probs, need_biopsy = model.predict_with_routing(X[test_idx])

    print("\nSample Patient Triage Decisions (first 12 held-out patients):")
    print("-" * 78)
    for i, idx in enumerate(test_idx[:12]):
        true_name = CLASS_NAMES[int(y[idx])]
        pred_name = CLASS_NAMES[int(preds[i])]
        conf_s1 = float(np.max(p_c[i]))
        conf_final = float(np.max(probs[i]))
        route = "STAGE 2 (Biopsy Referred)" if need_biopsy[i] else "STAGE 1 (No Biopsy Needed)"
        status = "OK" if preds[i] == y[idx] else "ERR"
        print(
            f"Patient #{idx:03d} | True: {true_name:24s} | Stage1 Conf: {conf_s1:5.1%} "
            f"| {route:26s} | Pred: {pred_name:24s} ({conf_final:5.1%}) [{status}]"
        )

    acc = np.mean(preds == y[test_idx]) * 100
    saved = (1.0 - np.mean(need_biopsy)) * 100
    print("-" * 78)
    print(f"Demo Holdout Summary (n={len(test_idx)}): Accuracy = {acc:.2f}% | Biopsies Avoided = {saved:.1f}%")


if __name__ == "__main__":
    main()
