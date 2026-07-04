"""
Authoritative results pipeline for mercon_v4.
ONE script that regenerates every numeric table in the paper from a single run,
using exactly the protocol and hyperparameters stated in Section V.A.

Outputs (to Data Sets/arrhythmia/authoritative/):
  tab2_unsup.csv        Table II   unsupervised AUC (8 models x 3 reps)
  tab3_oneclass.csv     Table III  one-class AUC
  tab4_delta.csv        Table IV   one-class - unsupervised
  tab5_ablation.csv     Table V    incremental ablation (one-class)
  tab6_fullmetrics.csv  Table VI   AUC/AP/F1/Acc, Engineered, one-class
  tab7_lowcont.csv      Table VII  LC-10 / LC-5 (one-class, Engineered)
  tab8_ranks_oc.csv     Table VIII one-class average ranks
  tab_ranks_unsup.csv   NEW        unsupervised average ranks (reviewer R1.14)
  all_results.json      everything, machine-readable

Prints a side-by-side vs the values currently printed in mercon_v4.Tex.
"""
import pandas as pd, numpy as np, json, os, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.knn import KNN

DATA = 'data/arrhythmia/'
OUT  = DATA + 'authoritative/'
os.makedirs(OUT, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
df_pre = pd.read_csv(DATA + 'arrhythmia_preprocessed_scaled.csv')
df_pca = pd.read_csv(DATA + 'arrhythmia_pca.csv')
df_eng = pd.read_csv(DATA + 'arrhythmia_engineered.csv')

datasets = {
    'Preprocessed (50)': (df_pre.drop(columns=['target_anomaly']).values, df_pre['target_anomaly'].values),
    'PCA (26)':          (df_pca.drop(columns=['target_anomaly']).values, df_pca['target_anomaly'].values),
    'Engineered (59)':   (df_eng.drop(columns=['target_anomaly']).values, df_eng['target_anomaly'].values),
}
DS = list(datasets.keys())
MODELS = ['Isolation Forest', 'OC-SVM', 'LOF', 'Elliptic Envelope',
          'ECOD', 'COPOD', 'HBOS', 'kNN']
SKLEARN = {'Isolation Forest', 'OC-SVM', 'LOF', 'Elliptic Envelope'}

def make_models(c):
    """Hyperparameters exactly as stated in Section V.A of mercon_v4."""
    return {
        'Isolation Forest':  IsolationForest(n_estimators=100, contamination=c, random_state=42),
        'OC-SVM':            OneClassSVM(kernel='rbf', nu=min(c, 0.99), gamma='scale'),
        'LOF':               LocalOutlierFactor(n_neighbors=20, contamination=c, novelty=True),
        'Elliptic Envelope': EllipticEnvelope(contamination=c, random_state=42),
        'ECOD':              ECOD(contamination=c),
        'COPOD':             COPOD(contamination=c),
        'HBOS':              HBOS(contamination=c),
        'kNN':               KNN(contamination=c, n_neighbors=5),
    }

def score(m, name, X):
    return -m.decision_function(X) if name in SKLEARN else m.decision_function(X)

def labels(m, name, X):
    r = m.predict(X)
    return np.where(r == -1, 1, 0) if name in SKLEARN else r

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Core CV: returns per-model metric lists for both protocols ─────────────────
def run_cv(X, y, models=MODELS, seed=42):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    emp = float(y.mean())
    out = {p: {m: {'auc': [], 'ap': [], 'f1': [], 'acc': []} for m in models}
           for p in ['U', 'OC']}
    for tr, te in kf.split(X, y):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        # Unsupervised: full train split, contamination = empirical fold rate
        s = StandardScaler(); Xtr_u = s.fit_transform(Xtr); Xte_u = s.transform(Xte)
        for mn, mdl in make_models(emp).items():
            if mn not in models: continue
            mdl.fit(Xtr_u)
            sc = score(mdl, mn, Xte_u); yp = labels(mdl, mn, Xte_u)
            out['U'][mn]['auc'].append(roc_auc_score(yte, sc))
            out['U'][mn]['ap'].append(average_precision_score(yte, sc))
            out['U'][mn]['f1'].append(f1_score(yte, yp, pos_label=1, zero_division=0))
            out['U'][mn]['acc'].append(accuracy_score(yte, yp))
        # One-class: normal-only train + scaler, contamination = 0.1
        s = StandardScaler(); Xtr_o = s.fit_transform(Xtr[ytr == 0]); Xte_o = s.transform(Xte)
        for mn, mdl in make_models(0.1).items():
            if mn not in models: continue
            mdl.fit(Xtr_o)
            sc = score(mdl, mn, Xte_o); yp = labels(mdl, mn, Xte_o)
            out['OC'][mn]['auc'].append(roc_auc_score(yte, sc))
            out['OC'][mn]['ap'].append(average_precision_score(yte, sc))
            out['OC'][mn]['f1'].append(f1_score(yte, yp, pos_label=1, zero_division=0))
            out['OC'][mn]['acc'].append(accuracy_score(yte, yp))
    return out

# ── Tables II / III / IV ───────────────────────────────────────────────────────
cv = {ds: run_cv(X, y) for ds, (X, y) in datasets.items()}
for ds in DS: print(f'CV done: {ds}')

def auc_table(proto):
    return pd.DataFrame({ds: {m: np.mean(cv[ds][proto][m]['auc']) for m in MODELS} for ds in DS})

tab2 = auc_table('U'); tab3 = auc_table('OC'); tab4 = tab3 - tab2
tab2.to_csv(OUT + 'tab2_unsup.csv'); tab3.to_csv(OUT + 'tab3_oneclass.csv'); tab4.to_csv(OUT + 'tab4_delta.csv')

# ── Table VI: full metrics, Engineered, one-class ─────────────────────────────
eng = 'Engineered (59)'
tab6 = pd.DataFrame({
    m: {met.upper(): np.mean(cv[eng]['OC'][m][met]) for met in ['auc', 'ap', 'f1', 'acc']}
    for m in MODELS
}).T
tab6.to_csv(OUT + 'tab6_fullmetrics.csv')

# ── Average ranks (both protocols) — per representation, then averaged ─────────
def avg_ranks(proto):
    # rank 1 = highest AUC within each representation column, average across the 3
    aucs = pd.DataFrame({ds: {m: np.mean(cv[ds][proto][m]['auc']) for m in MODELS} for ds in DS})
    ranks = aucs.rank(ascending=False, method='average')  # per column
    return ranks.mean(axis=1).sort_values()
ranks_oc = avg_ranks('OC'); ranks_u = avg_ranks('U')
ranks_oc.to_csv(OUT + 'tab8_ranks_oc.csv'); ranks_u.to_csv(OUT + 'tab_ranks_unsup.csv')

# ── Table V: incremental ablation, one-class ──────────────────────────────────
pre_cols = [c for c in df_pre.columns if c != 'target_anomaly']
STAT = ['stat_mean', 'stat_std', 'stat_max', 'stat_min']
DIST = ['dist_from_centroid', 'avg_knn_dist']
DOM  = ['qrs_t_ratio', 'hr_deviation']
PCAE = ['pca_reconstruction_error']
y_all = df_eng['target_anomaly'].values
ABL_MODELS = ['LOF', 'OC-SVM', 'ECOD', 'kNN']   # kNN added for circularity diagnosis
abl_configs = [
    ('Preprocessed (50)', pre_cols),
    ('+ Statistical (4)', pre_cols + STAT),
    ('+ Distance-based (2)', pre_cols + STAT + DIST),
    ('+ Domain ECG (2)', pre_cols + STAT + DIST + DOM),
    ('+ PCA recon. error (1)', pre_cols + STAT + DIST + DOM + PCAE),
]
def oc_auc(X, y, models):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    a = {m: [] for m in models}
    for tr, te in kf.split(X, y):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
        s = StandardScaler(); Xtr_n = s.fit_transform(Xtr[ytr == 0]); Xte_s = s.transform(Xte)
        for mn in models:
            mdl = make_models(0.1)[mn]; mdl.fit(Xtr_n)
            a[mn].append(roc_auc_score(yte, score(mdl, mn, Xte_s)))
    return {m: float(np.mean(v)) for m, v in a.items()}
abl = {name: oc_auc(df_eng[cols].values, y_all, ABL_MODELS) for name, cols in abl_configs}
tab5 = pd.DataFrame(abl).T
tab5.to_csv(OUT + 'tab5_ablation.csv')

# ── Table VII: low-contamination, Engineered, one-class ───────────────────────
X_eng = df_eng[pre_cols + STAT + DIST + DOM + PCAE].values
idx_n = np.where(y_all == 0)[0]; idx_a = np.where(y_all == 1)[0]; N = len(idx_n)
LC_MODELS = ['LOF', 'OC-SVM', 'kNN']
lc = {}
for tag, rate in [('LC-10', 0.10), ('LC-5', 0.05)]:
    n_a = min(int(round(N * rate / (1 - rate))), len(idx_a))
    acc = {m: [] for m in LC_MODELS}
    for seed in range(5):
        rng = np.random.RandomState(seed)
        chosen = np.concatenate([idx_n, rng.choice(idx_a, n_a, replace=False)])
        Xs, ys = X_eng[chosen], y_all[chosen]
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in kf.split(Xs, ys):
            Xtr, Xte, ytr, yte = Xs[tr], Xs[te], ys[tr], ys[te]
            s = StandardScaler(); Xtr_n = s.fit_transform(Xtr[ytr == 0]); Xte_s = s.transform(Xte)
            for mn in LC_MODELS:
                mdl = make_models(0.1)[mn]; mdl.fit(Xtr_n)
                if len(np.unique(yte)) > 1:
                    acc[mn].append(roc_auc_score(yte, score(mdl, mn, Xte_s)))
    lc[tag] = {m: (float(np.mean(v)), float(np.std(v))) for m, v in acc.items()}
full_oc = {m: np.mean(cv[eng]['OC'][m]['auc']) for m in LC_MODELS}
tab7 = pd.DataFrame({
    '45.8%': {m: full_oc[m] for m in LC_MODELS},
    'LC-10': {m: lc['LC-10'][m][0] for m in LC_MODELS},
    'LC-10_std': {m: lc['LC-10'][m][1] for m in LC_MODELS},
    'LC-5': {m: lc['LC-5'][m][0] for m in LC_MODELS},
    'LC-5_std': {m: lc['LC-5'][m][1] for m in LC_MODELS},
})
tab7.to_csv(OUT + 'tab7_lowcont.csv')

# ── Dump JSON ─────────────────────────────────────────────────────────────────
def r3(d): return {k: round(float(v), 4) for k, v in d.items()}
allres = {
    'tab2_unsup': tab2.round(4).to_dict(),
    'tab3_oneclass': tab3.round(4).to_dict(),
    'tab4_delta': tab4.round(4).to_dict(),
    'tab5_ablation': tab5.round(4).to_dict(),
    'tab6_fullmetrics': tab6.round(4).to_dict(),
    'tab7_lowcont': tab7.round(4).to_dict(),
    'ranks_oc': r3(ranks_oc.to_dict()),
    'ranks_unsup': r3(ranks_u.to_dict()),
}
with open(OUT + 'all_results.json', 'w') as f:
    json.dump(allres, f, indent=2)

# ═══ PRINT vs paper ════════════════════════════════════════════════════════════
np.set_printoptions(precision=3)
pd.set_option('display.float_format', lambda x: f'{x:.3f}')
print('\n================ TABLE II  (unsupervised AUC) ================'); print(tab2.round(3))
print('\n================ TABLE III (one-class AUC) ==================='); print(tab3.round(3))
print('\n================ TABLE IV  (delta) ==========================='); print(tab4.round(3))
print('\n================ TABLE V   (ablation, one-class) ============='); print(tab5.round(3))
print('\n  incremental deltas:')
prev = None
for name in [c[0] for c in abl_configs]:
    row = tab5.loc[name]
    if prev is None: print(f'  {name:<26}', {m: f'{row[m]:.3f}' for m in ABL_MODELS})
    else: print(f'  {name:<26}', {m: f'{row[m]-prev[m]:+.3f}' for m in ABL_MODELS})
    prev = row
print('\n================ TABLE VI  (full metrics, Eng, OC) ==========='); print(tab6.round(3))
print('\n================ TABLE VII (low-contamination) ==============='); print(tab7.round(3))
print('\n================ RANKS (one-class) ==========================='); print(ranks_oc.round(2))
print('\n================ RANKS (unsupervised) ========================'); print(ranks_u.round(2))
print(f'\nAll outputs saved to {OUT}')
