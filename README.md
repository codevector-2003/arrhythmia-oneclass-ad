# One-Class vs. Unsupervised Anomaly Detection on ECG Data

Code and data accompanying the study of training-protocol and feature-design
effects on classical anomaly detection, using the UCI Arrhythmia dataset.
Eight classical detectors are compared under **unsupervised** and **one-class**
training protocols across three feature representations, with 5-fold stratified
cross-validation, a feature-group ablation, and a low-contamination
(clinically realistic prevalence) simulation.

## Repository layout

```
scripts/
  authoritative_results.py   # single pipeline: regenerates every numeric table (II–VIII)
  generate_figures.py        # regenerates all figures (fig1–fig6)
notebooks/                   # exploratory analysis: cleaning, preprocessing,
                             # feature engineering, model comparison, etc.
data/arrhythmia/             # raw UCI data + the three feature representations
  authoritative/             # canonical table outputs from authoritative_results.py
figures/                     # generated figures (PDF + PNG)
requirements.txt
```

## Reproducing the results

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate     Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

# run from the repository root:
python scripts/authoritative_results.py    # writes tables to data/arrhythmia/authoritative/
python scripts/generate_figures.py         # writes figures to figures/
```

Both scripts fix the random seed (`random_state=42`) and use the exact
hyperparameters reported in the paper (Isolation Forest `n_estimators=100`,
OC-SVM RBF `nu=contamination`, LOF `n_neighbors=20, novelty=True`,
kNN `n_neighbors=5`; one-class contamination fixed at 0.1, unsupervised set to
the empirical fold rate).

## Data provenance and preprocessing scope

The three feature representations
(`arrhythmia_preprocessed_scaled.csv`, `arrhythmia_pca.csv`,
`arrhythmia_engineered.csv`) are derived from the raw UCI Arrhythmia data
(`arrhythmia.data`). For full transparency, note that the following
preprocessing steps were performed **once on the full dataset** rather than
within each cross-validation fold:

- the supervised 279→50 feature selection (mutual information + F-test),
- the PCA(26) representation,
- the distance-based and PCA-reconstruction-error engineered features.

Only the per-fold `StandardScaler` and the model fitting are confined to the
training split. This introduces a mild optimistic bias shared across all
representations and both protocols; it does not affect the *relative*
protocol and feature-group comparisons that are the focus of the study.
Per-fold recomputation is a straightforward refinement. The domain ECG and
statistical features are computed per sample and are unaffected.

## Dataset

UCI Machine Learning Repository — Arrhythmia Data Set
(H. A. Guvenir et al., 1997), DOI: 10.24432/C5BS32.
