# Two-Stage Modality-Aware Logistic Regression for Selective-Biopsy Dermatology Classification

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-compatible-orange.svg)](https://scikit-learn.org/)
[![Dataset: UCI / Kaggle Dermatology](https://img.shields.io/badge/Dataset-Kaggle%20Dermatology-teal.svg)](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification)

> **Final Project (Week 16 Big Project — Machine Learning)**
> Differential diagnosis of 6 **erythemato-squamous diseases** using a meaningful, clinically grounded modification of established **L2 Multinomial Logistic Regression** that **matches full-biopsy diagnostic accuracy while avoiding 56.8% of invasive skin biopsies** under leakage-free nested cross-validation (`Auto-τ`, skipped-biopsy error rate **0.77%**).

---

## Overview & Motivation

The [Dermatology Dataset Classification](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification) benchmark (originally from the UCI Machine Learning Repository; $N = 366$ patients, 34 predictive attributes, 6 skin diseases) naturally splits into **two clinically distinct modalities**:
- **12 Clinical Features ($x_C$):** Non-invasive bedside observations (erythema, scaling, itching, polygonal/follicular papules, oral mucosa, scalp/knee/elbow involvement, family history, and patient age).
- **22 Histopathological Features ($x_H$):** Microscopic tissue indicators requiring an **invasive skin biopsy** and laboratory examination.

Standard `LogisticRegression` pipelines concatenate all 34 features into a single flat vector—meaning **(1) 100% of patients are assumed to undergo an invasive biopsy**, and **(2) noisy bedside clinical signs and crisp histopathological markers share one single regularization penalty $C$**.

### Meaningful Modification of Existing Model: `ModifiedLogisticRegression`

![Two-Stage Modified Logistic Regression Architecture](results/figures/fig1_architecture.png)

Rather than inventing an unrelated black-box algorithm from scratch, **`ModifiedLogisticRegression`** (`src/modified_logreg.py`) builds directly on established `scikit-learn` **class-balanced L2 Multinomial Logistic Regression** with three targeted, verifiable modifications:
1. **Modality Decomposition with Independent L2 Regularization:** Fits separate class-balanced clinical ($f_C$) and histopathological ($f_H$) Logistic Regression models whose regularization strengths ($C_C, C_H$) are tuned independently via inner 5-fold CV optimizing negative log-loss (automatically learning stronger regularization for noisier clinical symptoms, $\bar{C}_C = 2.18$, than crisp biopsy markers, $\bar{C}_H = 3.76$).
2. **Class-Specific Log-Linear Posterior Fusion ($\alpha_c$):** Combines clinical and biopsy Logistic Regression probabilities multiplicatively using disease-specific trust weights $\alpha_c \in [0.05, 0.95]$ learned strictly on inner out-of-fold predictions:
   $$p_{\text{fused}}(y = c \mid x_C, x_H) \propto \exp\!\Big(\alpha_c \log p_C(c \mid x_C) + (1 - \alpha_c) \log p_H(c \mid x_H)\Big)$$
3. **Calibrated Confidence-Gated Selective Biopsy (`Auto-τ`):** Stage 1 evaluates only the 12 clinical features and produces well-calibrated probabilities (**10-bin ECE = 0.0177**, **Brier Score = 0.1770**). If $\max_c p_C(c \mid x_C) \ge \tau$, the model issues an immediate non-invasive diagnosis; only uncertain cases are referred to Stage 2 for skin biopsy and posterior fusion. By default (`tau="auto"`), $\tau$ is selected **strictly inside inner OOF cross-validation** ($\bar{\tau} = 0.928 \pm 0.026$) with zero test-set peeking.

---

## Key Experimental Results (Fair Nested 5×10 Repeated Stratified CV, 50 Folds)

All preprocessing (median imputation for 8 missing `age` values, separate modality scaling), **fair inner 5-fold CV hyperparameter tuning for every tunable baseline** (Decision Tree, KNN, MLP, Standard Logistic Regression, Linear SVM, RBF SVM, Random Forest, Extra Trees), fusion weight optimization ($\alpha_c$), and `Auto-τ` selection run **strictly inside each outer training fold** (zero data leakage). Statistical comparisons use the **Nadeau & Bengio (2003) corrected resampled $t$-test** ($df = 49$), which accounts for fold overlap in repeated CV.

| Model | Accuracy (%) | Macro-F1 (%) | Log-Loss | Biopsy Rate | Biopsies Avoided | Stage-1 Skip Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clinical-Only LogReg (CV-Tuned, 12f) | 88.10 ± 4.79 | 87.75 ± 4.54 | 0.3614 | 0.0% | 100.0% | 11.90% |
| Histopathology-Only LogReg (CV-Tuned, 22f) | 93.93 ± 2.92 | 93.05 ± 3.40 | 0.1327 | 100.0% | 0.0% | — |
| Gaussian Naive Bayes | 87.11 ± 3.39 | 83.06 ± 4.97 | 4.2854 | 100.0% | 0.0% | — |
| Decision Tree (CV-Tuned) | 92.62 ± 4.13 | 90.76 ± 5.80 | 1.1481 | 100.0% | 0.0% | — |
| KNN (CV-Tuned) | 95.85 ± 3.55 | 95.58 ± 3.85 | 0.2010 | 100.0% | 0.0% | — |
| MLP Neural Network (CV-Tuned) | 97.15 ± 2.64 | 96.82 ± 2.94 | 0.0733 | 100.0% | 0.0% | — |
| Standard Logistic Regression (CV-Tuned, 34f) | 97.16 ± 2.56 | 96.83 ± 2.80 | 0.0841 | 100.0% | 0.0% | — |
| Linear SVM (CV-Tuned) | 97.43 ± 2.41 | 97.09 ± 2.75 | 0.1380 | 100.0% | 0.0% | — |
| RBF SVM (CV-Tuned) | 97.54 ± 2.41 | 97.18 ± 2.83 | 0.1279 | 100.0% | 0.0% | — |
| Random Forest (CV-Tuned) | 97.65 ± 2.32 | 97.13 ± 2.89 | 0.0957 | 100.0% | 0.0% | — |
| Extra Trees (CV-Tuned) | 97.81 ± 2.05 | 97.38 ± 2.53 | 0.0860 | 100.0% | 0.0% | — |
| **Modified LogReg (`Auto-τ`, Primary, $\bar{\tau}=0.928$)** | **98.53 ± 1.83** | **98.36 ± 2.03** | 0.0844 | **43.2%** | **56.8%** | **0.77% (8 / 1,040)** |
| Modified LogReg (Pre-specified $\tau = 0.90$) | 98.53 ± 1.91 | 98.34 ± 2.17 | 0.0869 | 38.2% | 61.8% | 0.80% (9 / 1,130) |
| Modified LogReg (Pre-specified $\tau = 0.95$) | 98.63 ± 1.83 | 98.45 ± 2.09 | 0.0823 | 46.4% | 53.6% | 0.71% (7 / 981) |
| **Modified LogReg (Full Fusion, $\tau = 1.00$)** | **98.74 ± 1.66** | **98.58 ± 1.87** | **0.0647** | 100.0% | 0.0% | — |

*Sensitivity analysis at $\tau = 0.97$ achieves 98.74 ± 1.66% Accuracy, 98.58 ± 1.87% Macro-F1, and 0.0637 Log-Loss at 52.2% biopsy rate (47.8% avoided) with 0.00% skipped-biopsy error (0/875), reported as sensitivity analysis only rather than a primary headline.*

### Highlights
- **Leakage-Free Primary Operating Point (`Auto-τ`):** Selecting $\tau$ purely inside inner OOF CV ($\bar{\tau} = 0.928 \pm 0.026$) yields **98.53% Accuracy** and **98.36% Macro-F1** while **avoiding 56.8% of invasive biopsies**, with no significant drop versus full-biopsy fusion ($p_{\text{NB}} = 0.518$ Acc / $0.510$ Macro-F1).
- **Verified Clinical Safety & Stage-1 Calibration:** Among the 1,040 non-biopsied evaluations under `Auto-τ`, Stage-1 accuracy is **99.23%** (**0.77% skipped-biopsy error**, 8/1,040; **0.71%** at pre-specified $\tau = 0.95$). Stage-1 clinical posteriors remain well calibrated despite balanced class weighting (**10-bin ECE = 0.0177 [1.77%]**, **Brier Score = 0.1770**).
- **Verified Generalization (No Overfitting / Underfitting) & Stability:** Across the exact 50 CV folds (`src/run_diagnostics.py`), Modified LogReg achieves a train–test accuracy gap of only **+0.84%** in full mode (99.58% vs. 98.74%) and **+1.04%** under `Auto-τ` (99.56% vs. 98.53%)—**2.7× smaller** than Standard LogRegCV (+2.77%) and far tighter than KNN (+4.15%), Decision Tree (+3.13%), Random Forest (+2.35%), and Extra Trees (+2.19%). Its stratified learning curve converges smoothly from **96.08%** ($N=98$) to **98.73%** ($N=329$, gap 0.86%), with the lowest 50-fold variance (**SD ±1.66%–1.83%**) and **0.0028 ms/patient** CPU latency (**12× faster** than Extra Trees).
- **Honest Statistical Comparison Against Fairly Tuned Baselines:** Full Modified LogReg achieves the lowest Log-Loss among all baselines (**0.0647** vs. 0.0733–4.29) and numerically exceeds all 11 fairly CV-tuned baselines. Under the conservative **Nadeau–Bengio corrected resampled $t$-test** ($df = 49$), it significantly outperforms Naive Bayes ($p_{\text{NB}} < 10^{-10}$), CV-tuned Decision Tree ($p_{\text{NB}} = 0.0006$), and CV-tuned KNN ($p_{\text{NB}} = 0.0143$), shows a borderline gain over unmodified Standard LogRegCV (+1.59% Acc, $p_{\text{NB}} = 0.0529$; +1.75% Macro-F1, $p_{\text{NB}} = 0.0500$), and is statistically comparable to CV-tuned Extra Trees ($p_{\text{NB}} = 0.213$) and Random Forest ($p_{\text{NB}} = 0.240$)—underscoring that our modification's decisive advantage is **biopsy avoidance at equivalent or higher accuracy**.
- **Error Reduction & Clinically Intuitive Triage:** Across 1,830 outer-CV predictions, `Auto-τ` cuts errors by **48.1%** vs. Standard LogRegCV (**52 → 27 errors**; **51.9%** reduction to 25 errors at $\tau = 0.95$), reaching **100.0% F1** on *Lichen Planus* (8.6% biopsy) and *PRP* (11.0% biopsy), **99.9% F1** on *Psoriasis* (25.4% biopsy), and **100.0% recall / 99.4% F1** on *Chronic Dermatitis* (78.8% biopsy, $\alpha_5 = 0.148$).
- **Scope & Limitation (Retrospective Simulation):** All 366 patients in the single-center UCI cohort actually underwent biopsy; therefore, the selective-biopsy workflow is evaluated as a **retrospective simulation** and requires prospective multi-center clinical validation prior to hospital deployment.

![Selective-Biopsy Trade-Off & Stage-1 Calibration](results/figures/fig4_selective_biopsy_pareto.png)

---

## Repository Structure

```text
.
├── data/
│   └── dermatology_database_1.csv                      # 366x35 dataset matching Kaggle olcaybolat1 schema
├── src/
│   ├── __init__.py
│   ├── data_loader.py                                  # Kaggle CSV / UCI fallback loader & modality indices
│   ├── modified_logreg.py                              # Core ModifiedLogisticRegression (scikit-learn compatible)
│   ├── run_experiments.py                              # Fair nested 5x10 CV, ablation, calibration & NB tests
│   ├── run_diagnostics.py                              # Overfitting/underfitting gap, learning curve & latency
│   ├── generate_figures.py                             # 300-DPI PNG + vector PDF IEEE figure generator
│   └── demo_predict.py                                 # Single-patient two-stage triage CLI demo (Auto-tau)
├── notebooks/
│   └── Modified_LogReg_Experiments.ipynb               # Executed end-to-end exploratory & results notebook
├── results/
│   ├── benchmark_results.csv                           # Fair CV-tuned model comparison & skip-biopsy safety
│   ├── ablation_results.csv                            # Step-by-step component ablation (A1-A11)
│   ├── selective_biopsy_curve.csv                      # Pareto frontier & Stage-1 safety across tau in [0, 1]
│   ├── per_class_analysis.csv                          # Per-disease Prec/Rec/F1, alpha_c & biopsy rates
│   ├── statistical_tests.json                          # Nadeau-Bengio corrected t-tests & metadata
│   ├── stage1_calibration.json                         # Stage-1 10-bin ECE, Brier score & reliability bins
│   ├── model_diagnostics.json                          # Train-test gaps, learning curve & CPU runtime
│   └── figures/                                        # All 6 generated IEEE figures (PNG & PDF)
├── paper/
│   ├── main.tex                                        # Overleaf-ready IEEE Conference LaTeX manuscript
│   ├── references.bib                                  # 16 verified BibTeX references (incl. Cipriano 2025 & Nadeau-Bengio)
│   ├── figures/                                        # Vector PDF figures packaged for Overleaf
│   └── Overleaf_IEEE_Modified_LogReg.zip               # Ready-to-upload Overleaf project archive
├── presentation/
│   └── Modified_LogReg_Final_Presentation.pptx         # 14-slide widescreen PowerPoint deck
├── requirements.txt
└── README.md
```

---

## Quick Start & Reproduction

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Run single-patient two-stage selective-biopsy demo (defaults to Auto-tau)
python -m src.demo_predict

# 3. Reproduce full nested 5x10 CV benchmark, fair baseline tuning, calibration & NB tests
python -m src.run_experiments

# 4. Reproduce overfitting/underfitting gaps, learning curve & CPU runtime diagnostics
python -m src.run_diagnostics

# 5. Regenerate all 6 IEEE-ready figures (PNG + PDF)
python -m src.generate_figures
```

### Dataset Compatibility
You can either use the included `data/dermatology_database_1.csv` (sourced directly from the identical UCI Dermatology dataset) or drop your manually downloaded `dermatology_database_1.csv` from [Kaggle](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification) into `data/`—both share the exact 35-column schema and 366 instances.

---

## Paper & Presentation Links
- **IEEE Conference Paper (Overleaf):** `[https://www.overleaf.com/project/6b23f47a90926d1e631a7a48/share#675db7adb3b43632ded929f9552b6b71509d3456474c40d6]`
- **PowerPoint Presentation (14 Slides):** [`presentation/Modified_LogReg_Final_Presentation.pptx`](presentation/Modified_LogReg_Final_Presentation.pptx)

## Citation / Dataset Credit
Original dataset introduced by H. A. Güvenir, G. Demiröz, and N. İlter, *"Learning differential diagnosis of erythemato-squamous diseases using voting feature intervals,"* Artificial Intelligence in Medicine, vol. 13, no. 3, pp. 147–165, 1998.
