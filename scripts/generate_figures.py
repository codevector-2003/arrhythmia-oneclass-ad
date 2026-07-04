import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns, warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, roc_curve
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.knn import KNN

FIG = 'figures/'
plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'figure.dpi': 180,
    'pdf.fonttype': 42,   # TrueType — prevents Type 3 fonts in PDF (IEEE requirement)
    'ps.fonttype':  42,
})

# Colour-blind-safe palette (Wong 2011) + short model labels (reviewer R1.s10):
# horizontal axis labels, CB-safe colours, diverging map only for signed deltas.
CB_BLUE, CB_ORANGE, CB_GREEN = '#0072B2', '#E69F00', '#009E73'
CB_PINK, CB_VERM = '#CC79A7', '#D55E00'
SHORT = {'Isolation Forest': 'IF', 'OC-SVM': 'OC-SVM', 'LOF': 'LOF',
         'Elliptic Envelope': 'EE', 'ECOD': 'ECOD', 'COPOD': 'COPOD',
         'HBOS': 'HBOS', 'kNN': 'kNN'}
def short(names): return [SHORT.get(n, n) for n in names]

# ── Data ─────────────────────────────────────────────────────────────────────
df_pre = pd.read_csv('data/arrhythmia/arrhythmia_preprocessed_scaled.csv')
df_pca = pd.read_csv('data/arrhythmia/arrhythmia_pca.csv')
df_eng = pd.read_csv('data/arrhythmia/arrhythmia_engineered.csv')

datasets = {
    'Preprocessed (50)': (df_pre.drop(columns=['target_anomaly']).values, df_pre['target_anomaly'].values),
    'PCA (26)':          (df_pca.drop(columns=['target_anomaly']).values, df_pca['target_anomaly'].values),
    'Engineered (59)':   (df_eng.drop(columns=['target_anomaly']).values, df_eng['target_anomaly'].values),
}
DS_NAMES = list(datasets.keys())

SKLEARN = {'Isolation Forest', 'OC-SVM', 'LOF', 'Elliptic Envelope'}

def get_models(c):
    return {
        'Isolation Forest':  IsolationForest(n_estimators=100, contamination=c, random_state=42),
        'OC-SVM':            OneClassSVM(kernel='rbf', nu=c, gamma='scale'),
        'LOF':               LocalOutlierFactor(n_neighbors=20, contamination=c, novelty=True),
        'Elliptic Envelope': EllipticEnvelope(contamination=c, random_state=42),
        'ECOD':  ECOD(contamination=c),
        'COPOD': COPOD(contamination=c),
        'HBOS':  HBOS(contamination=c),
        'kNN':   KNN(contamination=c, n_neighbors=5),
    }

def get_score(model, name, X):
    return -model.decision_function(X) if name in SKLEARN else model.decision_function(X)

def get_label(model, name, X):
    r = model.predict(X)
    return np.where(r == -1, 1, 0) if name in SKLEARN else r

MODEL_NAMES = list(get_models(0.1).keys())
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Collect CV fold scores ────────────────────────────────────────────────────
res = {p: {ds: {m: {'auc': [], 'f1': []} for m in MODEL_NAMES} for ds in DS_NAMES}
       for p in ['U', 'OC']}

for ds_name, (X, y) in datasets.items():
    cont = float(y.mean())
    for tr, te in skf.split(X, y):
        Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

        # Unsupervised
        sc_u = StandardScaler()
        Xtr_u = sc_u.fit_transform(Xtr)
        Xte_u = sc_u.transform(Xte)
        for mn, model in get_models(cont).items():
            model.fit(Xtr_u)
            scores = get_score(model, mn, Xte_u)
            yp = get_label(model, mn, Xte_u)
            res['U'][ds_name][mn]['auc'].append(roc_auc_score(yte, scores))
            res['U'][ds_name][mn]['f1'].append(f1_score(yte, yp, pos_label=1, zero_division=0))

        # One-class
        sc_o = StandardScaler()
        Xtr_o = sc_o.fit_transform(Xtr[ytr == 0])
        Xte_o = sc_o.transform(Xte)
        for mn, model in get_models(0.1).items():
            model.fit(Xtr_o)
            scores = get_score(model, mn, Xte_o)
            yp = get_label(model, mn, Xte_o)
            res['OC'][ds_name][mn]['auc'].append(roc_auc_score(yte, scores))
            res['OC'][ds_name][mn]['f1'].append(f1_score(yte, yp, pos_label=1, zero_division=0))

    print(f'CV done: {ds_name}')

# ── FIG 1: Grouped bar — both protocols, engineered set ───────────────────────
eng_key = 'Engineered (59)'
means_u  = [np.mean(res['U'][eng_key][m]['auc'])  for m in MODEL_NAMES]
means_oc = [np.mean(res['OC'][eng_key][m]['auc']) for m in MODEL_NAMES]
stds_u   = [np.std(res['U'][eng_key][m]['auc'])   for m in MODEL_NAMES]
stds_oc  = [np.std(res['OC'][eng_key][m]['auc'])  for m in MODEL_NAMES]

x = np.arange(len(MODEL_NAMES))
w = 0.35
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(x - w/2, means_u,  w, yerr=stds_u,  capsize=3, label='Unsupervised', color=CB_BLUE,   alpha=0.9)
ax.bar(x + w/2, means_oc, w, yerr=stds_oc, capsize=3, label='One-Class',    color=CB_ORANGE, alpha=0.9, hatch='//')
ax.set_xticks(x)
ax.set_xticklabels(short(MODEL_NAMES), rotation=0)
ax.set_ylim(0.6, 1.0)
ax.set_ylabel('ROC-AUC')
ax.legend()
ax.set_title('ROC-AUC: Unsupervised vs One-Class Protocol (Engineered Features, 5-Fold CV)')
ax.axhline(0.5, color='red', lw=0.8, ls='--', alpha=0.4)
plt.tight_layout()
plt.savefig(FIG + 'fig1_protocol_comparison.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig1_protocol_comparison.png', bbox_inches='tight')
plt.close()
print('Fig1 saved')

# ── FIG 2: Heatmaps — ROC-AUC both protocols ──────────────────────────────────
heat_u  = pd.DataFrame({ds: [np.mean(res['U'][ds][m]['auc'])  for m in MODEL_NAMES] for ds in DS_NAMES}, index=MODEL_NAMES)
heat_oc = pd.DataFrame({ds: [np.mean(res['OC'][ds][m]['auc']) for m in MODEL_NAMES] for ds in DS_NAMES}, index=MODEL_NAMES)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, heat, title in [(axes[0], heat_u, 'Unsupervised'), (axes[1], heat_oc, 'One-Class')]:
    annot = heat.copy().astype(str)
    for col in heat.columns:
        best = heat[col].max()
        for mn in MODEL_NAMES:
            v = heat.loc[mn, col]
            annot.loc[mn, col] = f'{v:.3f}*' if v == best else f'{v:.3f}'
    sns.heatmap(heat, annot=annot, fmt='', cmap='YlGnBu',
                vmin=0.6, vmax=1.0, linewidths=0.4, ax=ax, annot_kws={'size': 7})
    ax.set_title(f'{title}  (* = best per column)')
    ax.set_yticklabels(short(MODEL_NAMES), rotation=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

plt.suptitle('Mean ROC-AUC Across All Datasets (5-Fold CV)', fontsize=9)
plt.tight_layout()
plt.savefig(FIG + 'fig2_heatmaps.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig2_heatmaps.png', bbox_inches='tight')
plt.close()
print('Fig2 saved')

# ── FIG 3: Delta heatmap ───────────────────────────────────────────────────────
delta = pd.DataFrame(
    {ds: [np.mean(res['OC'][ds][m]['auc']) - np.mean(res['U'][ds][m]['auc']) for m in MODEL_NAMES]
     for ds in DS_NAMES},
    index=MODEL_NAMES
)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
sns.heatmap(delta, annot=True, fmt='+.3f', cmap='PuOr_r',
            center=0, vmin=-0.05, vmax=0.06,
            linewidths=0.4, ax=ax, annot_kws={'size': 8})
ax.set_title('ROC-AUC Gain: One-Class minus Unsupervised\n(orange = one-class helps, purple = hurts)')
ax.set_yticklabels(short(MODEL_NAMES), rotation=0)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig(FIG + 'fig3_delta.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig3_delta.png', bbox_inches='tight')
plt.close()
print('Fig3 saved')

# ── FIG 4: ROC curves — engineered set, one-class protocol ────────────────────
X_eng, y_eng = datasets[eng_key]
X_tr, X_te, y_tr, y_te = train_test_split(X_eng, y_eng, test_size=0.2, random_state=42)
sc2 = StandardScaler()
Xtr_s = sc2.fit_transform(X_tr[y_tr == 0])
Xte_s = sc2.transform(X_te)

# CB-safe (Wong) colours + varied line styles so curves stay distinct in B&W.
colors = [CB_BLUE, CB_ORANGE, CB_GREEN, CB_VERM,
          CB_PINK, '#56B4E9', '#F0E442', '#000000']
styles = ['-', '--', '-.', ':', '-', '--', '-.', ':']

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for (mn, model), color, ls in zip(get_models(0.1).items(), colors, styles):
    model.fit(Xtr_s)
    scores = get_score(model, mn, Xte_s)
    fpr, tpr, _ = roc_curve(y_te, scores)
    auc = roc_auc_score(y_te, scores)
    ax.plot(fpr, tpr, lw=1.8, color=color, ls=ls, label=f'{SHORT.get(mn, mn)} ({auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', lw=0.8)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — One-Class Protocol\n(Engineered Features, 80/20 split)')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(FIG + 'fig4_roc_curves.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig4_roc_curves.png', bbox_inches='tight')
plt.close()
print('Fig4 saved')

# ── FIG 5: Score distributions — top-2 models ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7, 3))
for ax, mn in zip(axes, ['LOF', 'OC-SVM']):
    model = get_models(0.1)[mn]
    model.fit(Xtr_s)
    scores = get_score(model, mn, Xte_s)
    s_min, s_max = scores.min(), scores.max()
    norm = (scores - s_min) / (s_max - s_min + 1e-10)
    ax.hist(norm[y_te == 0], bins=25, alpha=0.65, color=CB_BLUE,   density=True, label='Normal')
    ax.hist(norm[y_te == 1], bins=25, alpha=0.65, color=CB_ORANGE, density=True, label='Anomaly',
            hatch='//', edgecolor='white')
    auc = roc_auc_score(y_te, scores)
    ax.set_title(f'{mn}  (AUC={auc:.3f})')
    ax.set_xlabel('Normalised Anomaly Score')
    ax.set_ylabel('Density')
    ax.legend()

plt.suptitle('Anomaly Score Distributions — Engineered Features, One-Class Protocol', fontsize=9)
plt.tight_layout()
plt.savefig(FIG + 'fig5_score_dist.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig5_score_dist.png', bbox_inches='tight')
plt.close()
print('Fig5 saved')

# ── FIG 6: Feature set comparison — one-class, all models ─────────────────────
x = np.arange(len(MODEL_NAMES))
w = 0.25
ds_colors = [CB_BLUE, CB_ORANGE, CB_PINK]
ds_hatch  = ['', '//', '..']

fig, ax = plt.subplots(figsize=(7, 3.2))
for i, (ds, color, hatch) in enumerate(zip(DS_NAMES, ds_colors, ds_hatch)):
    means = [np.mean(res['OC'][ds][m]['auc']) for m in MODEL_NAMES]
    stds  = [np.std(res['OC'][ds][m]['auc'])  for m in MODEL_NAMES]
    ax.bar(x + i * w, means, w, yerr=stds, capsize=3,
           label=ds, color=color, alpha=0.9, hatch=hatch)

ax.set_xticks(x + w)
ax.set_xticklabels(short(MODEL_NAMES), rotation=0)
ax.set_ylim(0.6, 1.0)
ax.set_ylabel('ROC-AUC')
ax.legend()
ax.set_title('Feature Set Comparison — One-Class Protocol (5-Fold CV)')
plt.tight_layout()
plt.savefig(FIG + 'fig6_feature_comparison.pdf', bbox_inches='tight')
plt.savefig(FIG + 'fig6_feature_comparison.png', bbox_inches='tight')
plt.close()
print('Fig6 saved')

print('\nAll 6 figures saved to figures/')
