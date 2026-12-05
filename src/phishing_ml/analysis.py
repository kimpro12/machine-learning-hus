"""Data analysis of the 21 PhishVN URL features (fit on the train split only).

A0  Data description: class balance per split, per-feature statistics before/after
    scaling, the categorical TLD attribute by label.
A1  Feature ranking + selection: mutual information ranking, top-k curve,
    L1 (Lasso) regularisation path.
A2  PCA: effect of scaling, loadings, explained variance, pairwise PC1..PC5 plots,
    per-component AUC.
A3  LDA (Linear Discriminant Analysis) and comparison with PCA.
A4  Relation to the label: feature correlation matrix, per-feature correlation with
    the label, feature distributions by label, statistics of PC1..PC5 and the LDA axis
    and their correlation with the label.
A5  Clustering: K-Means (elbow/silhouette/DB/CH), GMM (BIC), cluster profiles,
    agreement with label vs with source (ARI/NMI), cluster scatter plots.

Everything unsupervised is fitted on train; validation is used only to score the
supervised read-outs (top-k curve, L1 path, per-PC AUC). The test split is
never touched here. Report: outputs/DATA_ANALYSIS.md.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, f1_score,
    normalized_mutual_info_score, roc_auc_score, silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from scipy.stats import kurtosis, skew, spearmanr

from .experiments import SOURCE_FAMILY, url_text
from .features import PHISHVN_FEATURES as FEATS

SEED = 42
K_RANGE = range(2, 11)
SIL_SAMPLE = 5000      # silhouette is O(n^2): score it on a fixed random subsample
PROFILE_K = range(4, 9)  # k for the cluster profile: best silhouette among 4..8 (enough detail to interpret)
LABEL = {0: 'benign', 1: 'phishing'}


# ---------------------------------------------------------------- shared preprocessing
def prep_pipeline(log: bool = True, scale: bool = True) -> Pipeline:
    """median impute -> (log1p) -> (StandardScaler); fitted on train only."""
    steps = [('impute', SimpleImputer(strategy='median'))]
    if log:
        steps.append(('log1p', FunctionTransformer(np.log1p)))
    if scale:
        steps.append(('scale', StandardScaler()))
    return Pipeline(steps)


def _logreg(**kw) -> LogisticRegression:
    return LogisticRegression(C=10.0, max_iter=3000, **kw)


def _sample(n: int, k: int, seed: int = SEED) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))


def _val_scores(y, score) -> tuple[float, float]:
    """(macro-F1 at 0.5, ROC-AUC) on validation."""
    return (float(f1_score(y, (score >= 0.5).astype(int), average='macro', zero_division=0)),
            float(roc_auc_score(y, score)))


def threshold_f1(s_tr, y_tr, s_va, y_va) -> tuple[float, float]:
    """Use one score (a single feature / component) as a classifier: pick the direction and the
    threshold that maximise macro-F1 on train, then apply the same rule to val. Returns (train, val)."""
    s_tr, s_va = np.asarray(s_tr, float), np.asarray(s_va, float)
    best = (-1.0, 0.0, 1)
    for t in np.unique(np.quantile(s_tr, np.linspace(0.005, 0.995, 199))):
        for sign in (1, -1):
            f = f1_score(y_tr, (sign * (s_tr - t) > 0).astype(int), average='macro', zero_division=0)
            if f > best[0]:
                best = (f, t, sign)
    _, t, sign = best
    return float(best[0]), float(f1_score(y_va, (sign * (s_va - t) > 0).astype(int), average='macro', zero_division=0))


# ---------------------------------------------------------------- A0 data description
TOP_TLD = 20  # the categorical TLD attribute keeps its 20 most frequent train values + 'other'


def describe_data(vv: pd.DataFrame) -> dict:
    """Class balance per split, numeric statistics before/after scaling (train), TLD by label (train)."""
    tr = vv[vv['split'] == 'train']
    bal = (vv.groupby(['split', 'label']).size().unstack(fill_value=0)
           .reindex(['train', 'val', 'test']).rename(columns=LABEL))
    bal['total'] = bal.sum(1)
    bal['pct_phishing'] = bal['phishing'] / bal['total']
    Z = prep_pipeline().fit_transform(tr[FEATS])
    raw = tr[FEATS].astype(float)
    num = pd.DataFrame({'feature': FEATS, 'mean': raw.mean().to_numpy(), 'std': raw.std().to_numpy(),
                        'min': raw.min().to_numpy(), 'median': raw.median().to_numpy(), 'max': raw.max().to_numpy(),
                        'pct_zero': (raw == 0).mean().to_numpy(),
                        'scaled_mean': Z.mean(0), 'scaled_std': Z.std(0), 'scaled_min': Z.min(0), 'scaled_max': Z.max(0)})
    tld = tr['tld'].fillna('').astype(str).str.lower().replace('', '(không có)')
    ct = pd.crosstab(tld, tr['label']).rename(columns=LABEL)
    ct['n'] = ct.sum(1)
    ct['pct_phishing'] = ct['phishing'] / ct['n']
    ct = ct.sort_values('n', ascending=False)
    top = ct.head(TOP_TLD).copy()
    rest = ct.iloc[TOP_TLD:]
    top.loc['other'] = [rest['benign'].sum(), rest['phishing'].sum(), rest['n'].sum(), rest['phishing'].sum() / rest['n'].sum()]
    top = top.reset_index().rename(columns={'tld': 'tld'})
    top.columns = ['tld', 'benign', 'phishing', 'n', 'pct_phishing']
    return {'balance': bal.reset_index(), 'numeric': num, 'tld': top, 'n_tld': int(ct.shape[0])}


def data_facts(vv: pd.DataFrame) -> pd.DataFrame:
    """Small counts quoted in the report: TLD coverage, unseen TLDs, tiers, subdomain counts, path/query."""
    tr, va, te = (vv[vv['split'] == s] for s in ('train', 'val', 'test'))
    t = lambda d: d['tld'].fillna('').astype(str).str.lower()  # noqa: E731
    vc = t(tr).value_counts()
    seen = set(vc.index)
    rows = [
        ('n_tld_train', len(vc), 'số đuôi tên miền khác nhau trong tập huấn luyện'),
        ('n_tld_train_le5', int((vc <= 5).sum()), 'số đuôi xuất hiện không quá 5 lần'),
        ('top20_tld_share_train', float(vc.head(TOP_TLD).sum() / len(tr)), 'tỷ lệ URL huấn luyện thuộc 20 đuôi phổ biến nhất'),
        ('unseen_tld_share_val', float((~t(va).isin(seen)).mean()), 'tỷ lệ URL kiểm định có đuôi không có trong tập huấn luyện'),
        ('unseen_tld_share_test', float((~t(te).isin(seen)).mean()), 'tỷ lệ URL kiểm tra có đuôi không có trong tập huấn luyện'),
        ('no_path_share_all', float((vv['path_len'] == 0).mean()), 'tỷ lệ URL không có đường dẫn (toàn bộ dữ liệu)'),
        ('no_query_share_all', float((vv['query_len'] == 0).mean()), 'tỷ lệ URL không có tham số (toàn bộ dữ liệu)'),
        ('digit_cnt_q75_phishing_train', float(tr.loc[tr['label'] == 1, 'digit_cnt'].quantile(0.75)),
         'phân vị 75% của số chữ số, URL phishing huấn luyện'),
        ('is_ip_nonzero_all', int((vv['is_ip'] != 0).sum()), 'số URL có host là địa chỉ IP'),
    ]
    for k, n in vv['tier'].value_counts().items():
        rows.append((f'tier_{k}', int(n), 'số URL theo mức tin cậy của nhãn'))
    sub = tr['subdom_cnt'].clip(upper=2).astype(int)
    for k, g in tr.groupby(sub):
        name = '2+' if k == 2 else str(k)
        rows.append((f'subdom_{name}_benign_train', int((g['label'] == 0).sum()), 'số URL hợp lệ theo số tên miền con'))
        rows.append((f'subdom_{name}_phishing_train', int((g['label'] == 1).sum()), 'số URL phishing theo số tên miền con'))
    return pd.DataFrame(rows, columns=['name', 'value', 'note'])


# ---------------------------------------------------------------- A1 ranking + selection
def feature_ranking(tr: pd.DataFrame, va: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ytr, yva = tr['label'].to_numpy(), va['label'].to_numpy()
    pp = prep_pipeline().fit(tr[FEATS])
    Ztr, Zva = pp.transform(tr[FEATS]), pp.transform(va[FEATS])
    mi = mutual_info_classif(Ztr, ytr, random_state=SEED)
    rank = pd.DataFrame({'feature': FEATS, 'mutual_info': mi})
    rank = rank.sort_values('mutual_info', ascending=False).reset_index(drop=True)
    rank['mi_rank'] = np.arange(1, len(rank) + 1)
    single = {f: threshold_f1(Ztr[:, FEATS.index(f)], ytr, Zva[:, FEATS.index(f)], yva) for f in FEATS}
    rank['single_train_f1'] = rank['feature'].map(lambda f: single[f][0])
    rank['single_val_f1'] = rank['feature'].map(lambda f: single[f][1])

    # top-k curve (features ordered by train mutual information)
    curve = []
    for k in range(1, len(FEATS) + 1):
        cols = [FEATS.index(f) for f in rank['feature'][:k]]
        m = _logreg().fit(Ztr[:, cols], ytr)
        mf1, auc = _val_scores(yva, m.predict_proba(Zva[:, cols])[:, 1])
        curve.append({'k': k, 'added_feature': rank['feature'][k - 1], 'val_macro_f1': mf1, 'val_auc': auc})
    curve = pd.DataFrame(curve)

    # L1 regularisation path: smaller C -> stronger penalty -> more weights exactly 0
    path, entry = [], {}
    for C in np.logspace(-3, 1, 13):
        m = LogisticRegression(penalty='l1', C=C, solver='liblinear', max_iter=5000, random_state=SEED).fit(Ztr, ytr)
        nz = np.flatnonzero(np.abs(m.coef_[0]) > 1e-8)
        for j in nz:
            entry.setdefault(FEATS[j], C)
        mf1, auc = _val_scores(yva, m.predict_proba(Zva)[:, 1])
        path.append({'C': C, 'n_nonzero': len(nz), 'val_macro_f1': mf1, 'val_auc': auc,
                     'kept': ' '.join(FEATS[j] for j in nz)})
    rank['l1_entry_C'] = rank['feature'].map(entry)
    return rank, curve, pd.DataFrame(path)


# ---------------------------------------------------------------- A2 PCA
def pca_analysis(tr: pd.DataFrame, va: pd.DataFrame) -> dict:
    ytr, yva = tr['label'].to_numpy(), va['label'].to_numpy()
    comp = []
    for name, log, scale in [('raw (no scaling)', False, False), ('StandardScaler', False, True),
                             ('log1p + StandardScaler', True, True)]:
        Z = prep_pipeline(log, scale).fit_transform(tr[FEATS])
        p = PCA(random_state=SEED).fit(Z)
        cum = np.cumsum(p.explained_variance_ratio_)
        top = np.argsort(-np.abs(p.components_[0]))[:3]
        comp.append({'preprocessing': name, 'pc1_var': p.explained_variance_ratio_[0],
                     'pc2_var': p.explained_variance_ratio_[1],
                     'n_for_90pct': int(np.searchsorted(cum, 0.90) + 1),
                     'n_for_95pct': int(np.searchsorted(cum, 0.95) + 1),
                     'pc1_top_features': ', '.join(f"{FEATS[j]} ({p.components_[0][j]:+.2f})" for j in top)})
    pp = prep_pipeline().fit(tr[FEATS])
    Ztr, Zva = pp.transform(tr[FEATS]), pp.transform(va[FEATS])
    p = PCA(random_state=SEED).fit(Ztr)
    loadings = pd.DataFrame(p.components_[:5].T, index=FEATS, columns=[f'PC{i}' for i in range(1, 6)])
    Ptr, Pva = p.transform(Ztr), p.transform(Zva)
    pc_auc = []
    for i in range(10):
        m = _logreg().fit(Ptr[:, [i]], ytr)
        auc = roc_auc_score(yva, m.predict_proba(Pva[:, [i]])[:, 1])
        f_tr, f_va = threshold_f1(Ptr[:, i], ytr, Pva[:, i], yva)
        pc_auc.append({'component': f'PC{i + 1}', 'var_ratio': p.explained_variance_ratio_[i],
                       'single_pc_val_auc': max(auc, 1 - auc),
                       'single_pc_train_f1': f_tr, 'single_pc_val_f1': f_va})
    return {'scaling': pd.DataFrame(comp), 'loadings': loadings, 'pc_auc': pd.DataFrame(pc_auc),
            'proj': Ptr[:, :2], 'proj5': Ptr[:, :5], 'evr': p.explained_variance_ratio_}


# ---------------------------------------------------------------- A3 LDA
def lda_analysis(tr: pd.DataFrame, va: pd.DataFrame) -> dict:
    """LDA: the single direction (2 classes -> 1 axis) that best separates the labels."""
    ytr, yva = tr['label'].to_numpy(), va['label'].to_numpy()
    pp = prep_pipeline().fit(tr[FEATS])
    Ztr, Zva = pp.transform(tr[FEATS]), pp.transform(va[FEATS])
    lda = LinearDiscriminantAnalysis().fit(Ztr, ytr)
    s_tr, s_va = lda.transform(Ztr)[:, 0], lda.transform(Zva)[:, 0]
    auc = roc_auc_score(yva, s_va)
    coef = pd.DataFrame({'feature': FEATS, 'lda_coef': lda.scalings_[:, 0]})
    coef = coef.reindex(coef['lda_coef'].abs().sort_values(ascending=False).index).reset_index(drop=True)
    pred = lda.predict(Zva)
    w = lda.scalings_[:, 0] / np.linalg.norm(lda.scalings_[:, 0])
    var_share = float(np.var(Ztr @ w) / Ztr.var(0).sum())
    f_tr, f_va = threshold_f1(s_tr, ytr, s_va, yva)
    return {'axis_tr': s_tr, 'val_auc': max(auc, 1 - auc), 'coef': coef, 'var_share': var_share,
            'single_train_f1': f_tr, 'single_val_f1': f_va,
            'val_macro_f1': float(f1_score(yva, pred, average='macro')),
            'n_components': int(lda.transform(Ztr[:5]).shape[1])}


# ---------------------------------------------------------------- A4 relation to the label
BOX_FEATS = ['url_len', 'dom_len', 'tld_len', 'subdom_cnt', 'digit_cnt', 'dot_cnt', 'letter_ratio', 'entropy']


def relation_to_label(tr: pd.DataFrame, pca: dict, lda: dict) -> dict:
    """Correlations of features / components with the label (train, log1p + StandardScaler)."""
    y = tr['label'].to_numpy()
    Z = prep_pipeline().fit_transform(tr[FEATS])
    keep = Z.std(0) > 0
    corr = pd.DataFrame(np.corrcoef(Z[:, keep].T), index=np.array(FEATS)[keep], columns=np.array(FEATS)[keep])
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.index[i + 1:]]
    pairs = pd.DataFrame(pairs, columns=['feature_a', 'feature_b', 'r'])
    pairs = pairs.reindex(pairs['r'].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def _r(v):
        return float(np.corrcoef(v, y)[0, 1]) if np.std(v) > 0 else 0.0

    def _rho(v):
        return float(spearmanr(v, y)[0]) if np.std(v) > 0 else 0.0

    raw = tr[FEATS].astype(float)
    fl = pd.DataFrame({'feature': FEATS, 'r_label': [_r(Z[:, j]) for j in range(len(FEATS))],
                       'rho_label': [_rho(Z[:, j]) for j in range(len(FEATS))],
                       'median_benign': raw[y == 0].median().to_numpy(), 'median_phishing': raw[y == 1].median().to_numpy(),
                       'mean_benign': raw[y == 0].mean().to_numpy(), 'mean_phishing': raw[y == 1].mean().to_numpy()})
    fl = fl.reindex(fl['r_label'].abs().sort_values(ascending=False).index).reset_index(drop=True)

    auc = dict(zip(pca['pc_auc']['component'], pca['pc_auc']['single_pc_val_auc']))
    pf = pca['pc_auc'].set_index('component')
    rows = []
    comps = [(f'PC{i + 1}', pca['proj5'][:, i], float(pca['evr'][i]), auc.get(f'PC{i + 1}')) for i in range(5)]
    comps.append(('LDA1', lda['axis_tr'], lda['var_share'], lda['val_auc']))
    for name, v, var, a in comps:
        rows.append({'component': name, 'var_share': var, 'mean': v.mean(), 'std': v.std(), 'min': v.min(), 'max': v.max(),
                     'skew': float(skew(v)), 'kurtosis': float(kurtosis(v)),
                     'mean_benign': v[y == 0].mean(), 'mean_phishing': v[y == 1].mean(),
                     'r_label': _r(v), 'rho_label': _rho(v),
                     'single_train_auc': max(roc_auc_score(y, v), 1 - roc_auc_score(y, v)), 'single_val_auc': a,
                     'single_train_f1': lda['single_train_f1'] if name == 'LDA1' else float(pf.loc[name, 'single_pc_train_f1']),
                     'single_val_f1': lda['single_val_f1'] if name == 'LDA1' else float(pf.loc[name, 'single_pc_val_f1'])})
    return {'corr': corr, 'pairs': pairs, 'feat_label': fl, 'comp': pd.DataFrame(rows)}


# ---------------------------------------------------------------- A5 clustering
def _profile_text(row: pd.Series, overall: pd.Series) -> str:
    """Plain-language label for a cluster from its medians/rates vs the whole train set."""
    bits = []
    bits.append('có `www.`' if row['www_rate'] > 0.5 else ('không `www.`' if row['www_rate'] < 0.1 else ''))
    bits.append('đuôi .vn' if row['vn_rate'] > 0.5 else ('không phải .vn' if row['vn_rate'] < 0.1 else ''))
    bits.append('có đường dẫn' if row['median_path_len'] > 0 else 'chỉ domain')
    if row['median_query_len'] > 0:
        bits.append('có tham số truy vấn')
    if row['median_digit_cnt'] > overall['digit_cnt_q75']:
        bits.append('nhiều chữ số')
    if row['median_dash_cnt'] > overall['dash_cnt_q75']:
        bits.append('nhiều dấu gạch ngang')
    if row['median_url_len'] > overall['url_len_q75']:
        bits.append('URL dài')
    elif row['median_url_len'] < overall['url_len_q25']:
        bits.append('URL ngắn')
    return ', '.join(b for b in bits if b)


def clustering(tr: pd.DataFrame) -> dict:
    Z = prep_pipeline().fit_transform(tr[FEATS])
    y = tr['label'].to_numpy()
    fam = tr['source'].map(SOURCE_FAMILY).to_numpy()
    si = _sample(len(Z), SIL_SAMPLE)
    rows, km_labels = [], {}
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        lab = km.labels_
        km_labels[k] = lab
        rows.append({'method': 'kmeans', 'k': k, 'inertia': km.inertia_,
                     'silhouette': silhouette_score(Z[si], lab[si]),
                     'davies_bouldin': davies_bouldin_score(Z, lab),
                     'calinski_harabasz': calinski_harabasz_score(Z, lab),
                     'ari_label': adjusted_rand_score(y, lab), 'ari_source': adjusted_rand_score(fam, lab),
                     'nmi_label': normalized_mutual_info_score(y, lab), 'nmi_source': normalized_mutual_info_score(fam, lab)})
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            gm = GaussianMixture(n_components=k, covariance_type='full', random_state=SEED, reg_covar=1e-4).fit(Z)
        gl = gm.predict(Z)
        rows.append({'method': 'gmm_full', 'k': k, 'bic': gm.bic(Z), 'aic': gm.aic(Z),
                     'silhouette': silhouette_score(Z[si], gl[si]) if len(np.unique(gl[si])) > 1 else np.nan,
                     'ari_label': adjusted_rand_score(y, gl), 'ari_source': adjusted_rand_score(fam, gl),
                     'nmi_label': normalized_mutual_info_score(y, gl), 'nmi_source': normalized_mutual_info_score(fam, gl)})
    sel = pd.DataFrame(rows)

    # profile: best silhouette among PROFILE_K
    km_sel = sel[(sel['method'] == 'kmeans') & sel['k'].isin(list(PROFILE_K))]
    kp = int(km_sel.loc[km_sel['silhouette'].idxmax(), 'k'])
    lab = km_labels[kp]
    www = url_text(tr['url']).str.startswith('www.').to_numpy()
    vn = tr['is_vn'].to_numpy()
    overall = pd.Series({f'{c}_q{q}': np.percentile(tr[c], q) for c in ('digit_cnt', 'dash_cnt', 'url_len') for q in (25, 75)})
    prof = []
    for c in range(kp):
        mk = lab == c
        fams = pd.Series(fam[mk]).value_counts(normalize=True)
        r = {'cluster': c, 'n': int(mk.sum()), 'share': mk.mean(), 'pct_phishing': y[mk].mean(),
             'top_source': fams.index[0], 'top_source_share': fams.iloc[0],
             'www_rate': www[mk].mean(), 'vn_rate': vn[mk].mean()}
        for f in ('url_len', 'dom_len', 'subdom_cnt', 'tld_len', 'digit_cnt', 'dash_cnt', 'path_len', 'query_len', 'entropy'):
            r[f'median_{f}'] = float(np.median(tr[f].to_numpy()[mk]))
        r['description'] = _profile_text(pd.Series(r), overall)
        prof.append(r)
    prof = pd.DataFrame(prof).sort_values('n', ascending=False).reset_index(drop=True)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gl_kp = GaussianMixture(n_components=kp, covariance_type='full', random_state=SEED, reg_covar=1e-4).fit(Z).predict(Z)
    return {'selection': sel, 'profile_k': kp, 'profiles': prof, 'km_labels': lab, 'gmm_labels': gl_kp}


# ---------------------------------------------------------------- figures
FAM_ORDER = ['chongluadao', 'openphish', 'tinnhiemmang', 'tinnhiem (org+web)', 'tranco (global+vn)']
FAM_COLOR = {'chongluadao': '#d62728', 'openphish': '#ff7f0e', 'tinnhiemmang': '#8c564b',
             'tinnhiem (org+web)': '#1f77b4', 'tranco (global+vn)': '#2ca02c'}
LAB_COLOR = {0: '#1f77b4', 1: '#d62728'}


def _scatter_pair(P: np.ndarray, y: np.ndarray, fam: np.ndarray, title: str, path: Path, xl: str, yl: str) -> None:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for lab in (0, 1):
        m = y == lab
        axes[0].scatter(P[m, 0], P[m, 1], s=3, alpha=0.35, c=LAB_COLOR[lab], label=LABEL[lab])
    axes[0].set_title('colour = label')
    for f in FAM_ORDER:
        m = fam == f
        axes[1].scatter(P[m, 0], P[m, 1], s=3, alpha=0.35, c=FAM_COLOR[f], label=f)
    axes[1].set_title('colour = source family')
    for ax in axes:
        ax.set_xlabel(xl)
        ax.legend(markerscale=4, fontsize=7, loc='best')
    axes[0].set_ylabel(yl)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _zoom(ax, x: np.ndarray, y: np.ndarray, q: float = 0.5) -> None:
    """Limit axes to the q..100-q percentile box so a handful of extreme URLs don't squash the plot."""
    (x0, x1), (y0, y1) = np.percentile(x, [q, 100 - q]), np.percentile(y, [q, 100 - q])
    dx, dy = 0.05 * (x1 - x0 or 1), 0.05 * (y1 - y0 or 1)
    ax.set_xlim(x0 - dx, x1 + dx)
    ax.set_ylim(y0 - dy, y1 + dy)
    out = int(((x < x0 - dx) | (x > x1 + dx) | (y < y0 - dy) | (y > y1 + dy)).sum())
    if out:
        ax.text(0.99, 0.01, f'{out} outliers outside view', transform=ax.transAxes, ha='right', va='bottom', fontsize=6, color='grey')


def plot_all(tr, desc, rank, curve, l1, pca, lda, clu, rel, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    y = tr['label'].to_numpy()

    # A4 correlation matrix + correlation of each feature with the label
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw={'width_ratios': [1.35, 1]})
    C = rel['corr']
    im = axes[0].imshow(C.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(C)))
    axes[0].set_xticklabels(C.columns, rotation=90, fontsize=7)
    axes[0].set_yticks(range(len(C)))
    axes[0].set_yticklabels(C.index, fontsize=7)
    axes[0].set_title('Correlation between features (train, log1p + StandardScaler)')
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    fl = rel['feat_label'].iloc[::-1]
    axes[1].barh(fl['feature'], fl['r_label'], color=np.where(fl['r_label'] > 0, '#d62728', '#1f77b4'))
    axes[1].axvline(0, color='k', lw=0.8)
    axes[1].set_xlabel('Pearson r with label (+ = more phishing)')
    axes[1].set_title('Linear correlation of each feature with the label')
    axes[1].tick_params(axis='y', labelsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / 'feature_correlation.png', dpi=150)
    plt.close(fig)

    # A4 feature distributions by label (log1p scale, outliers hidden)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, f in zip(axes.ravel(), BOX_FEATS):
        v = np.log1p(tr[f].astype(float).to_numpy())
        ax.boxplot([v[y == 0], v[y == 1]], showfliers=False, widths=0.6, patch_artist=True,
                   boxprops={'facecolor': '#dbe9f6'}, medianprops={'color': 'k'})
        ax.set_xticks([1, 2])
        ax.set_xticklabels(['benign', 'phishing'])
        r = float(rel['feat_label'].set_index('feature').loc[f, 'r_label'])
        ax.set_title(f'{f}  (r = {r:+.2f})', fontsize=10)
        ax.set_ylabel('log1p(value)', fontsize=8)
    fig.suptitle('Feature distributions by label (train; boxes = quartiles, whiskers = 1.5 IQR, outliers hidden)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'features_by_label.png', dpi=150)
    plt.close(fig)

    # A4 components vs label
    cs = rel['comp'].set_index('component')
    vals = [(f'PC{i + 1}', pca['proj5'][:, i]) for i in range(5)] + [('LDA1', lda['axis_tr'])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (name, v) in zip(axes.ravel(), vals):
        lo, hi = np.percentile(v, [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for lab in (0, 1):
            ax.hist(v[y == lab], bins=bins, alpha=0.55, density=True, color=LAB_COLOR[lab], label=LABEL[lab])
        c = cs.loc[name]
        ax.set_title(f"{name} ({c['var_share']:.1%} var)  r = {c['r_label']:+.2f}, val macro-F1 = {c['single_val_f1']:.2f}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle('Principal components PC1..PC5 and the LDA axis by label (train; axes clipped to 0.5-99.5 percentiles)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'components_vs_label.png', dpi=150)
    plt.close(fig)

    # A1 ranking + top-k curve + L1 path
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    rk = rank.sort_values('mutual_info')
    axes[0].barh(rk['feature'], rk['mutual_info'], color='#4c72b0')
    axes[0].set_xlabel('mutual information with label (train)')
    axes[0].set_title('Feature ranking')
    axes[0].tick_params(axis='y', labelsize=7)
    axes[1].plot(curve['k'], curve['val_macro_f1'], marker='o', label='val macro-F1')
    axes[1].set_xlabel('number of top-MI features kept')
    axes[1].set_title('Performance vs number of features (LogReg)')
    axes[1].legend()
    axes[2].semilogx(l1['C'], l1['val_macro_f1'], marker='o', label='val macro-F1')
    ax2 = axes[2].twinx()
    ax2.semilogx(l1['C'], l1['n_nonzero'], marker='s', color='#dd8452', label='non-zero weights')
    ax2.set_ylabel('features kept (non-zero weights)')
    axes[2].set_xlabel('C (smaller = stronger L1 penalty)')
    axes[2].set_ylabel('val macro-F1')
    axes[2].set_title('L1 (Lasso) regularisation path')
    fig.tight_layout()
    fig.savefig(fig_dir / 'feature_selection.png', dpi=150)
    plt.close(fig)

    # A2 PCA loadings + per-component AUC
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1.1, 1]})
    L = pca['loadings']
    im = axes[0].imshow(L.to_numpy(), cmap='RdBu_r', vmin=-0.6, vmax=0.6, aspect='auto')
    axes[0].set_yticks(range(len(L)))
    axes[0].set_yticklabels(L.index, fontsize=7)
    axes[0].set_xticks(range(L.shape[1]))
    axes[0].set_xticklabels(L.columns)
    fig.colorbar(im, ax=axes[0], shrink=0.8, label='loading')
    axes[0].set_title('PCA loadings (log1p + StandardScaler, train)')
    pa = pca['pc_auc']
    x = np.arange(len(pa))
    axes[1].bar(x - 0.2, pa['var_ratio'], 0.4, label='share of variance')
    axes[1].bar(x + 0.2, pa['single_pc_val_auc'] - 0.5, 0.4, label='val AUC − 0.5 using this PC alone')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pa['component'])
    axes[1].set_title('Variance vs usefulness for the label')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / 'pca_loadings.png', dpi=150)
    plt.close(fig)
    pi = _sample(len(tr), 8000, SEED + 3)
    _scatter_pair(pca['proj'][pi], y[pi], tr['source'].map(SOURCE_FAMILY).to_numpy()[pi],
                  'PCA projection of train URLs (8,000 sampled)', fig_dir / 'pca_2d_label_source.png', 'PC1', 'PC2')

    # A0 TLD (categorical attribute) by label
    td = desc['tld']
    fig, ax = plt.subplots(figsize=(12, 4.5))
    xx = np.arange(len(td))
    ax.bar(xx, td['benign'], color=LAB_COLOR[0], label='benign')
    ax.bar(xx, td['phishing'], bottom=td['benign'], color=LAB_COLOR[1], label='phishing')
    ax.set_xticks(xx)
    ax.set_xticklabels(td['tld'], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('train URLs')
    ax.set_title(f'Categorical attribute: domain suffix (TLD), top {TOP_TLD} + other, by label (train)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / 'tld_by_label.png', dpi=150)
    plt.close(fig)

    # A2 explained variance (per PC + cumulative)
    evr = pca['evr']
    cum = np.cumsum(evr)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    xx = np.arange(1, len(evr) + 1)
    ax.bar(xx, evr, color='#4c72b0', label='explained variance ratio of each PC')
    ax.plot(xx, cum, marker='o', color='#dd8452', label='cumulative')
    for t in (0.90, 0.95):
        ax.axhline(t, color='grey', linestyle=':', linewidth=1)
        ax.text(len(evr) + 0.3, t, f'{t:.0%}', va='center', fontsize=8)
    ax.set_xticks(xx)
    ax.set_xlabel('principal component')
    ax.set_ylim(0, 1.05)
    ax.set_title('PCA explained variance (log1p + StandardScaler, train)')
    ax.legend(loc='center right')
    fig.tight_layout()
    fig.savefig(fig_dir / 'pca_explained_variance.png', dpi=150)
    plt.close(fig)

    # A2 pairwise PC1..PC5 scatter (10 pairs), colour = label
    P5 = pca['proj5'][pi]
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, (i, j) in zip(axes.ravel(), pairs):
        for lab in (0, 1):
            m = y[pi] == lab
            ax.scatter(P5[m, i], P5[m, j], s=2, alpha=0.3, c=LAB_COLOR[lab], label=LABEL[lab])
        _zoom(ax, P5[:, i], P5[:, j])
        ax.set_xlabel(f'PC{i + 1} ({evr[i]:.1%})', fontsize=8)
        ax.set_ylabel(f'PC{j + 1} ({evr[j]:.1%})', fontsize=8)
        ax.tick_params(labelsize=6)
    axes[0, 0].legend(markerscale=5, fontsize=7)
    fig.suptitle('Pairs of principal components PC1..PC5 (8,000 sampled train URLs; % = explained variance; '
                 'axes zoomed to the 0.5-99.5 percentile range)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'pca_pairs.png', dpi=130)
    plt.close(fig)

    # A3 LDA axis by label and by source family
    s_tr = lda['axis_tr']
    fam_all = tr['source'].map(SOURCE_FAMILY).to_numpy()
    bins = np.linspace(np.percentile(s_tr, 0.5), np.percentile(s_tr, 99.5), 60)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for lab in (0, 1):
        axes[0].hist(s_tr[y == lab], bins=bins, alpha=0.55, density=True, color=LAB_COLOR[lab], label=LABEL[lab])
    axes[0].set_title(f'LDA axis by label (val macro-F1 with one threshold {lda["single_val_f1"]:.3f})')
    for f in FAM_ORDER:
        m = fam_all == f
        axes[1].hist(s_tr[m], bins=bins, density=True, histtype='step', linewidth=1.5, color=FAM_COLOR[f], label=f)
    axes[1].set_title('LDA axis by source family')
    for ax in axes:
        ax.set_xlabel('LDA component 1 (the only one for 2 classes)')
        ax.set_ylabel('density')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / 'lda_projection.png', dpi=150)
    plt.close(fig)

    # A5 k selection
    sel = clu['selection']
    km, gm = sel[sel['method'] == 'kmeans'], sel[sel['method'] == 'gmm_full']
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    axes[0].plot(km['k'], km['inertia'], marker='o')
    axes[0].set_title('K-Means elbow (inertia)')
    axes[1].plot(km['k'], km['silhouette'], marker='o', label='K-Means')
    axes[1].plot(gm['k'], gm['silhouette'], marker='s', label='GMM')
    axes[1].set_title('Silhouette (higher = better separated)')
    axes[1].legend(fontsize=8)
    axes[2].plot(gm['k'], gm['bic'], marker='o', color='#55a868')
    axes[2].set_title('GMM (full covariance) BIC (lower = better)')
    for d, nm, mk in ((km, 'K-Means', 'o'), (gm, 'GMM', 's')):
        axes[3].plot(d['k'], d['ari_label'], marker=mk, label=f'{nm}: ARI vs label')
        axes[3].plot(d['k'], d['ari_source'], marker=mk, linestyle='--', label=f'{nm}: ARI vs source')
    axes[3].set_title('Do clusters match label or source?')
    axes[3].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel('k')
    fig.tight_layout()
    fig.savefig(fig_dir / 'clustering_selection.png', dpi=150)
    plt.close(fig)

    # A5 cluster profile heatmap (z-scored medians)
    pr = clu['profiles']
    cols = ['pct_phishing', 'www_rate', 'vn_rate'] + [c for c in pr.columns if c.startswith('median_')]
    M = pr[cols].to_numpy(dtype=float)
    Mz = (M - M.mean(0)) / np.where(M.std(0) > 0, M.std(0), 1)
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(pr) + 2))
    ax.imshow(Mz, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace('median_', '') for c in cols], rotation=35, ha='right', fontsize=8)
    ax.set_yticks(range(len(pr)))
    ax.set_yticklabels([f"cluster {int(r.cluster)} (n={int(r.n)}, {r.top_source})" for r in pr.itertuples()], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f'{v:.2f}' if cols[j].endswith('rate') or cols[j] == 'pct_phishing' or cols[j] == 'median_entropy' else f'{v:.0f}',
                    ha='center', va='center', fontsize=7)
    ax.set_title(f'K-Means k={clu["profile_k"]} cluster profiles (cell = value; colour = relative to other clusters)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'cluster_profiles.png', dpi=150)
    plt.close(fig)

    # A5 clusters on PC1-PC2: colour = cluster, marker = label
    P = pca['proj'][pi]
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, key, nm in ((axes[0], 'km_labels', 'K-Means'), (axes[1], 'gmm_labels', 'GMM')):
        lab_c = clu[key][pi]
        for c in np.unique(lab_c):
            for lab, mk in ((0, 'o'), (1, 'x')):
                m = (lab_c == c) & (y[pi] == lab)
                ax.scatter(P[m, 0], P[m, 1], s=8 if mk == 'o' else 10, marker=mk, alpha=0.45,
                           c=[cmap(int(c) % 10)], linewidths=0.6)
        _zoom(ax, P[:, 0], P[:, 1])
        ax.set_title(f'{nm}, k={clu["profile_k"]}: colour = cluster, marker = label')
        ax.set_xlabel('PC1')
        handles = [plt.Line2D([], [], marker='s', linestyle='', color=cmap(int(c) % 10), label=f'cluster {int(c)}')
                   for c in np.unique(lab_c)]
        handles += [plt.Line2D([], [], marker='o', linestyle='', color='k', label='benign'),
                    plt.Line2D([], [], marker='x', linestyle='', color='k', label='phishing')]
        ax.legend(handles=handles, fontsize=7, loc='best')
    axes[0].set_ylabel('PC2')
    fig.suptitle('Clusters drawn on the PCA plane (8,000 sampled train URLs; axes zoomed to the 0.5-99.5 percentile range)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'cluster_scatter.png', dpi=150)
    plt.close(fig)



# ---------------------------------------------------------------- report
def _f(x, nd: int = 3) -> str:
    return 'n/a' if pd.isna(x) else f'{x:.{nd}f}'


def _table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(fmt[c](r[c]) if c in fmt else (_f(r[c]) if isinstance(r[c], float) else str(r[c]))
                                     for c in cols) + ' |')
    return '\n'.join(out)


def write_report(tr, va, desc, rank, curve, l1, pca, lda, clu, rel, path: Path) -> None:
    pct = lambda x: f'{x:.1%}'  # noqa: E731
    n_tr = len(tr)
    pcs = rel['comp'].iloc[:5]
    ldr = rel['comp'].iloc[5]
    zero_share = int(((tr[FEATS] == 0).mean() > 0.5).sum())

    best = curve['val_macro_f1'].max()
    k99 = int(curve.loc[curve['val_macro_f1'] >= best - 0.005, 'k'].min())
    jumps = curve['val_macro_f1'].diff()
    jk = int(curve.loc[jumps.idxmax(), 'k'])
    jfeat = curve.loc[jumps.idxmax(), 'added_feature']
    jsize = float(jumps.max())
    l1_best = l1['val_macro_f1'].max()
    l1_small = l1[l1['val_macro_f1'] >= l1_best - 0.005].sort_values('n_nonzero').iloc[0]
    top5 = ', '.join(f'`{f}`' for f in rank['feature'][:5])

    sc = pca['scaling']
    raw, ls = sc.iloc[0], sc.iloc[2]
    pa = pca['pc_auc']
    best_pc = pa.loc[pa['single_pc_val_auc'].idxmax()]
    L = pca['loadings']
    pc_desc = []
    for pc in ['PC1', 'PC2', 'PC3']:
        top = L[pc].abs().sort_values(ascending=False).index[:4]
        pc_desc.append(f"- **{pc}**: " + ', '.join(f"`{f}` ({L.loc[f, pc]:+.2f})" for f in top))

    bal = desc['balance']
    num = desc['numeric']
    td = desc['tld']
    td_pure0 = td[(td['pct_phishing'] < 0.05) & (td['tld'] != 'other')]
    td_pure1 = td[(td['pct_phishing'] > 0.95) & (td['tld'] != 'other')]
    evr = pca['evr']
    cum = np.cumsum(evr)
    n90, n95 = int(np.searchsorted(cum, 0.90) + 1), int(np.searchsorted(cum, 0.95) + 1)
    n_third = len(FEATS) // 3
    keep_n = sorted({2, 5, n_third, n90, n95})
    tag = {n_third: ' (= 1/3 số chiều)', n90: ' (≥ 90%)', n95: ' (≥ 95%)'}
    if n_third == n90:
        tag[n90] = ' (= 1/3 số chiều, ≥ 90%)'
    ev_head = '| Số PC giữ lại | ' + ' | '.join(f'{k}{tag.get(k, "")}' for k in keep_n) + ' |'
    ev_sep = '|---|' + '---|' * len(keep_n)
    ev_row = '| Phương sai giải thích tích lũy | ' + ' | '.join(pct(cum[k - 1]) for k in keep_n) + ' |'
    lc = lda['coef']

    sel = clu['selection']
    km = sel[sel['method'] == 'kmeans'].set_index('k')
    gm = sel[sel['method'] == 'gmm_full'].set_index('k')
    k_sil = int(km['silhouette'].idxmax())
    k_bic = int(gm['bic'].idxmin())
    src_wins = int((km['ari_source'] > km['ari_label']).sum())
    prof = clu['profiles']
    prof_lines = ['| Cụm | Số URL (tỷ lệ) | % phishing | Nguồn chính (tỷ lệ) | `www.` | .vn | Mô tả tự động |', '|---|---|---|---|---|---|---|']
    for r in prof.itertuples():
        prof_lines.append(f"| {r.cluster} | {r.n:,} ({pct(r.share)}) | {pct(r.pct_phishing)} | {r.top_source} ({pct(r.top_source_share)}) | "
                          f"{pct(r.www_rate)} | {pct(r.vn_rate)} | {r.description} |")
    big = prof[prof['share'] >= 0.01]
    tiny = prof[prof['share'] < 0.01]
    pure = big[(big['pct_phishing'] > 0.95) | (big['pct_phishing'] < 0.05)]
    pure_src = big[big['top_source_share'] > 0.8]
    top2 = prof.head(2)
    rate_cols = ['www_rate', 'vn_rate', 'pct_phishing']
    gap_col = max(rate_cols, key=lambda c: abs(top2[c].iloc[0] - top2[c].iloc[1]))

    txt = f"""# PhishVN — Mô tả và phân tích dữ liệu (thống kê, chọn feature, PCA, LDA, phân cụm)

Mọi phân tích dùng **tập train** ({n_tr:,} URL) của PhishVN. Tập val chỉ dùng để chấm các thí nghiệm có giám sát (đường cong top-k, đường L1, AUC từng thành phần PCA). **Tập test không được dùng ở đây.**
Trừ khi ghi khác, dữ liệu được tiền xử lý bằng: điền median → `log1p` → `StandardScaler`. Lý do dùng `log1p`: các feature đếm lệch rất mạnh ({zero_share}/{len(FEATS)} feature có hơn 50% giá trị bằng 0, vài URL có giá trị rất lớn); `log1p(x) = log(1 + x)` giữ 0 là 0 và kéo các giá trị cực lớn lại gần, để chúng không lấn át khoảng cách trong PCA và K-Means.

---

## A0. Mô tả dữ liệu

### A0.1 Số mẫu và tỷ lệ nhãn theo từng tập
{_table(bal, ['split', 'benign', 'phishing', 'total', 'pct_phishing'], {'benign': lambda x: f'{int(x):,}', 'phishing': lambda x: f'{int(x):,}', 'total': lambda x: f'{int(x):,}', 'pct_phishing': pct})}

Dữ liệu lệch lớp: phishing chiếm {pct(bal['pct_phishing'].iloc[0])} ở train, nên ngoài accuracy cần xem F1 và macro-F1.

### A0.2 Thống kê 21 thuộc tính số, trước và sau chuẩn hóa (train)
"Sau chuẩn hóa" = `log1p` rồi `StandardScaler`: mỗi feature có trung bình 0 và độ lệch chuẩn 1 (trừ feature hằng số); cột min/max sau chuẩn hóa cho thấy giá trị cực trị còn cách trung bình bao nhiêu độ lệch chuẩn.

{_table(num, ['feature', 'mean', 'std', 'min', 'median', 'max', 'pct_zero', 'scaled_mean', 'scaled_std', 'scaled_min', 'scaled_max'],
        {'pct_zero': pct, 'max': lambda x: f'{x:g}', 'min': lambda x: f'{x:g}', 'median': lambda x: f'{x:g}',
         'scaled_mean': lambda x: f'{x:+.2f}', 'scaled_std': lambda x: f'{x:.2f}', 'scaled_min': lambda x: f'{x:+.2f}', 'scaled_max': lambda x: f'{x:+.2f}'})}

### A0.3 Thuộc tính dạng category: đuôi domain (TLD)
Cột `tld` có {desc['n_tld']} giá trị khác nhau trên train. Giữ {TOP_TLD} giá trị phổ biến nhất, gộp phần còn lại thành `other`; khi đưa vào model, cột này được **one-hot**: mỗi giá trị thành một cột 0/1.

{_table(td, ['tld', 'benign', 'phishing', 'n', 'pct_phishing'], {'benign': lambda x: f'{int(x):,}', 'phishing': lambda x: f'{int(x):,}', 'n': lambda x: f'{int(x):,}', 'pct_phishing': pct})}

- Đuôi gần như chỉ có benign (< 5% phishing): {', '.join(f"`{t}`" for t in td_pure0['tld']) or 'không có'}. Đuôi gần như chỉ có phishing (> 95%): {', '.join(f"`{t}`" for t in td_pure1['tld']) or 'không có'}.
- Lưu ý: `gov.vn` toàn benign vì danh sách benign tinnhiem chủ yếu là website cơ quan nhà nước. Đây vừa là tín hiệu thật (kẻ lừa đảo khó đăng ký `gov.vn`), vừa là đặc điểm của cách thu thập dữ liệu.

Hình: `figures/tld_by_label.png`. Dữ liệu: `class_balance.csv`, `data_description.csv`, `tld_by_label.csv`.

---

## A1. Xếp hạng và chọn feature

**Làm gì:** xếp hạng feature theo **mutual information (MI)** với nhãn: biết giá trị feature thì giảm được bao nhiêu độ bất định về nhãn (0 = feature và nhãn độc lập). MI bắt được cả quan hệ phi tuyến.

Sau đó thử hai cách **chọn feature**: (1) giữ k feature có MI cao nhất, k = 1..21; (2) **L1 / Lasso**: phạt tổng |trọng số| khiến các feature yếu bị đưa trọng số về đúng 0.
**Tại sao:** ít feature hơn thì model đơn giản và dễ giải thích hơn, và cho biết thông tin thật sự nằm ở đâu.

{_table(rank, ['mi_rank', 'feature', 'mutual_info', 'l1_entry_C'],
        {'l1_entry_C': lambda x: 'không vào' if pd.isna(x) else f'{x:.3g}', 'mutual_info': lambda x: f'{x:.3f}'})}

`l1_entry_C`: giá trị C nhỏ nhất (phạt mạnh nhất) mà feature vẫn có trọng số khác 0 trên đường L1. C càng nhỏ mà feature vẫn được giữ thì feature càng quan trọng.

**Đọc kết quả:**
- 5 feature có MI cao nhất: {top5}. Các feature đếm tham số truy vấn (`query_len`, `eq_cnt`, `amp_cnt`…) có MI ≈ 0 vì gần như mọi URL đều không có tham số.
- **Đường cong top-k:** dùng đủ 21 feature đạt val macro-F1 {_f(curve['val_macro_f1'].iloc[-1])}; tốt nhất {_f(best)} tại k={int(curve.loc[curve['val_macro_f1'].idxmax(), 'k'])}. Chỉ cần **{k99} feature** đầu là đã cách mức tốt nhất không quá 0.005. Bước nhảy lớn nhất (+{jsize:.3f} macro-F1) xảy ra ở k={jk}, khi thêm **`{jfeat}`**.{' Đây chính là feature chứa tiền tố `www.` (www được tính là một subdomain), tức dấu vết thu thập dữ liệu đã nói ở `EXPERIMENTS.md` mục 0: phần lớn khả năng phân loại của 21 feature số đến từ nó.' if jfeat == 'subdom_cnt' else ''}
- **Đường L1:** với C={l1_small['C']:.3g}, model chỉ giữ **{int(l1_small['n_nonzero'])} feature** mà val macro-F1 = {_f(l1_small['val_macro_f1'])}, cách mức tốt nhất của đường L1 ({_f(l1_best)}) không quá 0.005. Các feature được giữ: {', '.join(f'`{f}`' for f in l1_small['kept'].split())}.

Hình: `figures/feature_selection.png`. Dữ liệu: `feature_ranking.csv`, `feature_selection_curve.csv`, `l1_path.csv`.

---

## A2. PCA (phân tích thành phần chính)

**Làm gì:** PCA tìm các hướng (thành phần chính, PC) mà dữ liệu biến thiên nhiều nhất. Mỗi PC là tổ hợp tuyến tính của 21 feature; trọng số của từng feature trong một PC gọi là **loading**.
**Tại sao:** giảm chiều, khử các feature trùng thông tin, và vẽ dữ liệu 21 chiều lên mặt phẳng 2D.

### A2.1 Vì sao phải chuẩn hóa trước khi làm PCA
{_table(sc, ['preprocessing', 'pc1_var', 'pc2_var', 'n_for_90pct', 'n_for_95pct', 'pc1_top_features'], {'pc1_var': pct, 'pc2_var': pct})}

Không chuẩn hóa thì PC1 chiếm {pct(raw['pc1_var'])} phương sai và bị chi phối bởi {raw['pc1_top_features'].split(',')[0]}: PCA chỉ "thấy" feature có đơn vị lớn nhất. Sau `log1p + StandardScaler`, phương sai trải đều hơn (PC1 {pct(ls['pc1_var'])}) và cần {int(ls['n_for_90pct'])} thành phần để giữ 90% thông tin. **Đây là lý do luôn chuẩn hóa trước PCA.**

### A2.2 Các thành phần chính có ý nghĩa gì (loadings)
{chr(10).join(pc_desc)}

### A2.3 Phương sai lớn có đồng nghĩa với hữu ích cho việc phân loại không?
{_table(pa, ['component', 'var_ratio', 'single_pc_val_auc'], {'var_ratio': pct})}

PC phân biệt phishing tốt nhất khi đứng một mình là **{best_pc['component']}** (AUC {_f(best_pc['single_pc_val_auc'])}), dù nó chỉ chiếm {pct(best_pc['var_ratio'])} phương sai. PCA chọn hướng theo **phương sai**, không theo **nhãn**; hướng biến thiên nhiều nhất không nhất thiết là hướng tách phishing khỏi benign. Điều này giải thích vì sao giảm chiều bằng PCA làm hồi quy logistic kém đi (`MODELS.md`).

### A2.4 Lượng thông tin được giữ lại (explained variance)
{ev_head}
{ev_sep}
{ev_row}

### A2.5 Trực quan hóa từng cặp thành phần chính (PC1..PC5)
Hình `figures/pca_pairs.png` vẽ 10 cặp (PC1–PC2, PC1–PC3, …, PC4–PC5), tô màu theo nhãn, kèm % phương sai của mỗi PC trên trục. So sánh với bảng A2.3: cặp nào chứa PC có AUC cao thì hai màu tách nhau rõ hơn.

Hình: `figures/pca_explained_variance.png`, `figures/pca_pairs.png`, `figures/pca_loadings.png`, `figures/pca_2d_label_source.png`. Dữ liệu: `pca_scaling_comparison.csv`, `pca_loadings.csv`, `pca_component_auc.csv`.

---

## A3. LDA (Linear Discriminant Analysis) và so sánh với PCA

**Làm gì:** LDA tìm hướng chiếu sao cho **hai lớp cách xa nhau nhất** so với độ trải rộng bên trong mỗi lớp. Khác PCA, LDA **dùng nhãn**. Với C lớp, LDA cho tối đa C − 1 thành phần, nên ở bài toán 2 lớp chỉ có **{lda['n_components']} thành phần**.
**Tại sao:** đề bài yêu cầu ít nhất 2 phương pháp giảm chiều; LDA (có giám sát) so sánh trực tiếp được với PCA (không giám sát).

| Phương pháp | Có dùng nhãn? | Số chiều | Val AUC của 1 thành phần tốt nhất |
|---|---|---|---|
| PCA | Không | 21 → tùy chọn (giữ 90% phương sai cần {n90}) | {_f(best_pc['single_pc_val_auc'])} ({best_pc['component']}) |
| LDA | Có | 21 → 1 | **{_f(lda['val_auc'])}** |

- Chỉ với **1 chiều**, LDA đạt val AUC {_f(lda['val_auc'])}{', cao hơn mọi thành phần PCA đứng riêng, vì LDA được tối ưu đúng cho việc tách nhãn' if lda['val_auc'] > best_pc['single_pc_val_auc'] else ''}. Dùng LDA làm bộ phân loại trực tiếp cho val macro-F1 {_f(lda['val_macro_f1'])}.
- Feature có trọng số lớn nhất trên trục LDA: {', '.join(f"`{r.feature}` ({r.lda_coef:+.2f})" for r in lc.head(5).itertuples())}.{' Đứng đầu là `subdom_cnt`, feature chứa tiền tố `www.`: hướng tách nhãn tốt nhất mà LDA tìm được cũng dựa chủ yếu vào dấu vết thu thập này (giống kết luận ở A1).' if lc['feature'].iloc[0] == 'subdom_cnt' else ''}
- Hình `figures/lda_projection.png`: bên trái là phân phối trục LDA theo nhãn, bên phải theo họ nguồn.

Dữ liệu: `lda_coefficients.csv`.

---

## A4. Quan hệ giữa dữ liệu và đầu ra (nhãn)

### A4.1 Tương quan giữa các feature
Ma trận tương quan Pearson giữa 21 feature (sau `log1p + StandardScaler`, hình `figures/feature_correlation.png` bên trái). Các cặp tương quan mạnh nhất:

{_table(rel['pairs'].head(8), ['feature_a', 'feature_b', 'r'], {'r': lambda x: f'{x:+.2f}'})}

Nhiều feature mang thông tin trùng nhau (ví dụ độ dài URL và số chữ cái). Đây là lý do PCA gộp được nhiều chiều, và là một giả định bị vi phạm của Naive Bayes (các feature độc lập).

### A4.2 Tương quan tuyến tính của từng feature với nhãn
`r_label`: hệ số tương quan **Pearson** giữa feature (đã chuẩn hóa) và nhãn (0 = benign, 1 = phishing), đo quan hệ **tuyến tính**. `rho_label`: hệ số **Spearman**, tính trên thứ hạng nên ít bị giá trị ngoại lai kéo lệch và bắt được quan hệ đơn điệu (tăng/giảm đều) dù không tuyến tính. Giá trị > 0: feature càng lớn càng nghiêng về phishing. |r| nhỏ không có nghĩa feature vô dụng (so với MI ở A1).

{_table(rel['feat_label'], ['feature', 'r_label', 'rho_label', 'median_benign', 'median_phishing', 'mean_benign', 'mean_phishing'],
        {'r_label': lambda x: f'{x:+.2f}', 'rho_label': lambda x: f'{x:+.2f}', 'median_benign': lambda x: f'{x:.3g}', 'median_phishing': lambda x: f'{x:.3g}'})}

- Tương quan tuyến tính mạnh nhất: {', '.join(f"`{r.feature}` ({r.r_label:+.2f})" for r in rel['feat_label'].head(4).itertuples())}. Không feature nào có |r| vượt {abs(rel['feat_label']['r_label']).max():.2f}: **không một feature đơn lẻ nào tách được hai lớp**, cần kết hợp nhiều feature.{(chr(10) + f"- `subdom_cnt` rất quan trọng ở A1 nhưng r chỉ {float(rel['feat_label'].set_index('feature').loc['subdom_cnt', 'r_label']):+.2f}: quan hệ của nó với nhãn **không tuyến tính** (đúng 1 subdomain, đa số là `www.`, thì nghiêng mạnh về phishing; từ 2 subdomain trở lên lại nghiêng về benign). Tương quan tuyến tính không bắt được kiểu quan hệ này, còn MI thì bắt được.") if abs(float(rel['feat_label'].set_index('feature').loc['subdom_cnt', 'r_label'])) < 0.15 else ''}
- Phân phối theo nhãn của {len(BOX_FEATS)} feature chính: `figures/features_by_label.png`.

### A4.3 Thống kê các thành phần chính (PCA) và trục LDA, quan hệ với nhãn
Mỗi thành phần là một "chiều dữ liệu chính" mới. Thống kê trên train (`var_share`: tỷ lệ phương sai của 21 feature chuẩn hóa mà thành phần giữ được; `r_label` / `rho_label`: tương quan Pearson / Spearman với nhãn trên train; `single_train_auc` / `single_val_auc`: AUC khi chỉ dùng thành phần đó để xếp hạng URL, trên train / val):

{_table(rel['comp'], ['component', 'var_share', 'mean', 'std', 'min', 'max', 'skew', 'kurtosis', 'mean_benign', 'mean_phishing', 'r_label', 'rho_label', 'single_train_auc', 'single_val_auc'],
        {'var_share': pct, 'mean': lambda x: f'{x:+.2f}', 'std': lambda x: f'{x:.2f}', 'min': lambda x: f'{x:+.1f}', 'max': lambda x: f'{x:+.1f}',
         'skew': lambda x: f'{x:+.1f}', 'kurtosis': lambda x: f'{x:.0f}', 'mean_benign': lambda x: f'{x:+.2f}', 'mean_phishing': lambda x: f'{x:+.2f}',
         'r_label': lambda x: f'{x:+.2f}', 'rho_label': lambda x: f'{x:+.2f}',
         'single_train_auc': lambda x: f'{x:.3f}', 'single_val_auc': lambda x: f'{x:.3f}'})}

Đọc bảng:
- Các PC có trung bình 0 (do chuẩn hóa) và độ lệch chuẩn giảm dần (PC1 giữ nhiều phương sai nhất). Độ lệch (skew) và độ nhọn (kurtosis) lớn cho thấy phân phối rất lệch, có đuôi dài: vài URL bất thường nằm rất xa phần còn lại.
- Trong PC1..PC5, thành phần liên quan tới nhãn nhiều nhất **trên train** là **{pcs.loc[pcs['single_train_auc'].idxmax(), 'component']}** (AUC {pcs['single_train_auc'].max():.2f}, Spearman |ρ| lớn nhất {pcs['rho_label'].abs().max():.2f} ở {pcs.loc[pcs['rho_label'].abs().idxmax(), 'component']}); **trên val** là **{pcs.loc[pcs['single_val_auc'].idxmax(), 'component']}** (AUC {pcs['single_val_auc'].max():.2f}). {'Không phải PC1 trong cả hai trường hợp. ' if 'PC1' not in (pcs.loc[pcs['single_train_auc'].idxmax(), 'component'], pcs.loc[pcs['single_val_auc'].idxmax(), 'component']) else ''}Mọi PC đều chỉ có tương quan **yếu** với nhãn (|r| ≤ {pcs['r_label'].abs().max():.2f}, |ρ| ≤ {pcs['rho_label'].abs().max():.2f}).{' PC hữu ích nhất thay đổi giữa train và val: val được thu thập ở giai đoạn sau, nên các hướng biến thiên lớn của dữ liệu không gắn ổn định với nhãn.' if pcs.loc[pcs['single_train_auc'].idxmax(), 'component'] != pcs.loc[pcs['single_val_auc'].idxmax(), 'component'] else ''}
- Trục LDA có |r| = **{abs(ldr['r_label']):.2f}** và |ρ| = {abs(ldr['rho_label']):.2f}, cao hơn hẳn mọi PC: LDA được tối ưu để tách nhãn nên có **tương quan tuyến tính rõ rệt** với đầu ra. Đổi lại, trục LDA chỉ giữ {pct(lda['var_share'])} phương sai của dữ liệu: **giữ phương sai (PCA) và tách nhãn (LDA) là hai mục tiêu khác nhau**.
- Hình `figures/components_vs_label.png`: phân phối PC1..PC5 và trục LDA theo nhãn. Hai màu chồng lên nhau càng ít thì thành phần đó càng có quan hệ với nhãn.

Dữ liệu: `feature_correlation.csv`, `feature_label_correlation.csv`, `component_statistics.csv`.

---

## A5. Phân cụm (K-Means, GMM)

**Làm gì:** gom URL thành k nhóm mà **không dùng nhãn**, với k = 2..10, bằng hai thuật toán:
- **K-Means:** mỗi cụm có một tâm; mỗi URL thuộc về tâm gần nhất. Lặp lại cho tới khi tâm không đổi.
- **GMM (Gaussian Mixture Model):** mỗi cụm là một phân phối chuẩn nhiều chiều (hình elip, ma trận hiệp phương sai đầy đủ); mỗi URL có xác suất thuộc từng cụm.

Cách chọn k (không cần nhãn):
- **Elbow:** inertia (tổng bình phương khoảng cách tới tâm) giảm khi k tăng; chọn chỗ đường cong "gãy khúc".
- **Silhouette** (−1..1, càng cao càng tốt): mỗi điểm gần cụm của mình hơn cụm khác bao nhiêu. Tính trên {SIL_SAMPLE:,} URL lấy mẫu.
- **Davies–Bouldin** (càng thấp càng tốt), **Calinski–Harabasz** (càng cao càng tốt).
- **BIC** cho GMM (càng thấp càng tốt): cân bằng giữa độ khớp dữ liệu và số tham số.

Cách đối chiếu với nhãn (chỉ để đánh giá, không dùng khi phân cụm): **ARI** (Adjusted Rand Index, 0 = như ngẫu nhiên, 1 = khớp hoàn toàn) và **NMI** (Normalized Mutual Information, 0..1). Đối chiếu với **cả nhãn lẫn họ nguồn** dữ liệu.

### A5.1 Chọn k
{_table(km.reset_index(), ['k', 'inertia', 'silhouette', 'davies_bouldin', 'calinski_harabasz', 'ari_label', 'ari_source', 'nmi_label', 'nmi_source'],
        {'inertia': lambda x: f'{x:,.0f}', 'calinski_harabasz': lambda x: f'{x:,.0f}'})}

GMM (ma trận hiệp phương sai đầy đủ):

{_table(gm.reset_index(), ['k', 'bic', 'silhouette', 'ari_label', 'ari_source'], {'bic': lambda x: f'{x:,.0f}'})}

- Silhouette cao nhất ở **k={k_sil}** ({_f(km.loc[k_sil, 'silhouette'])}); GMM có BIC thấp nhất ở **k={k_bic}**.
- **Cụm khớp với nguồn nhiều hơn khớp với nhãn ở {src_wins}/{len(km)} giá trị k** (ARI vs nguồn so với ARI vs nhãn, K-Means). Cấu trúc tự nhiên của dữ liệu chủ yếu phản ánh **URL đến từ danh sách nào**. Đây là cùng hiện tượng phụ thuộc nguồn đo được ở `EXPERIMENTS.md`.

### A5.2 Hồ sơ từng cụm (K-Means, k={clu['profile_k']})
k được chọn là k có silhouette cao nhất trong khoảng {PROFILE_K.start}..{PROFILE_K.stop - 1}, đủ chi tiết để diễn giải. Cột "Mô tả tự động" được sinh từ trung vị và tỷ lệ của cụm so với toàn bộ train.

{chr(10).join(prof_lines)}

- Hai cụm lớn nhất (cụm {int(top2['cluster'].iloc[0])} và {int(top2['cluster'].iloc[1])}, cộng lại {pct(top2['share'].sum())} dữ liệu) khác nhau rõ nhất ở **{ {'www_rate': 'tỷ lệ `www.`', 'vn_rate': 'tỷ lệ đuôi .vn', 'pct_phishing': 'tỷ lệ phishing'}[gap_col] }** ({pct(top2[gap_col].iloc[0])} so với {pct(top2[gap_col].iloc[1])}). Khi không có nhãn, K-Means vẫn tự tìm ra đúng dấu vết thu thập mà `EXPERIMENTS.md` mục 0 đã chỉ ra.
- Trong {len(big)} cụm chiếm ≥ 1% dữ liệu: **{len(pure)} cụm gần như thuần một nhãn** (>95% hoặc <5% phishing), **{len(pure_src)} cụm có hơn 80% URL từ cùng một họ nguồn**.{f' Ngoài ra có {len(tiny)} cụm tí hon ({int(tiny[chr(110)].sum())} URL, chủ yếu từ ' + tiny['top_source'].mode().iloc[0] + '): K-Means tách riêng các URL ngoại lai này; xem cột mô tả trong bảng.' if len(tiny) else ''}
- Trung vị chi tiết từng feature theo cụm: `cluster_profiles.csv`.

### A5.3 Trực quan hóa cụm
Hình `figures/cluster_scatter.png` vẽ train lên mặt phẳng PC1–PC2: **màu = cụm** (K-Means bên trái, GMM bên phải, cùng k={clu['profile_k']}), **hình dạng điểm = nhãn** (tròn = benign, chữ x = phishing). Trong cùng một màu có cả hai hình dạng: cụm không trùng với nhãn, đúng như ARI thấp ở A5.1.

Hình: `figures/clustering_selection.png`, `figures/cluster_profiles.png`, `figures/cluster_scatter.png`. Dữ liệu: `clustering_selection.csv`, `cluster_profiles.csv`.

---

## Liên hệ với các phần khác
- Ảnh hưởng của PCA, undersampling và cụm K-Means làm feature lên Logistic Regression (val/test, kèm kiểm định): `EXPERIMENTS.md` mục 1d.
- Logistic Regression và Gaussian Naive Bayes trên dữ liệu gốc, PCA và LDA: `MODELS.md`.
"""
    path.write_text(txt, encoding='utf-8')


# ---------------------------------------------------------------- entry
def run_analysis(vv: pd.DataFrame, out_dir: Path, fig_dir: Path) -> None:
    tr = vv[vv['split'] == 'train'].reset_index(drop=True)
    va = vv[vv['split'] == 'val'].reset_index(drop=True)
    print('  [analysis] A0 data description ...', flush=True)
    desc = describe_data(vv)
    desc['balance'].to_csv(out_dir / 'class_balance.csv', index=False)
    desc['numeric'].to_csv(out_dir / 'data_description.csv', index=False)
    desc['tld'].to_csv(out_dir / 'tld_by_label.csv', index=False)
    data_facts(vv).to_csv(out_dir / 'data_facts.csv', index=False)
    print('  [analysis] A1 feature ranking + selection ...', flush=True)
    rank, curve, l1 = feature_ranking(tr, va)
    rank.to_csv(out_dir / 'feature_ranking.csv', index=False)
    curve.to_csv(out_dir / 'feature_selection_curve.csv', index=False)
    l1.to_csv(out_dir / 'l1_path.csv', index=False)
    print('  [analysis] A2 PCA ...', flush=True)
    pca = pca_analysis(tr, va)
    pca['scaling'].to_csv(out_dir / 'pca_scaling_comparison.csv', index=False)
    pca['loadings'].to_csv(out_dir / 'pca_loadings.csv')
    pca['pc_auc'].to_csv(out_dir / 'pca_component_auc.csv', index=False)
    print('  [analysis] A3 LDA ...', flush=True)
    lda = lda_analysis(tr, va)
    lda['coef'].to_csv(out_dir / 'lda_coefficients.csv', index=False)
    print('  [analysis] A5 clustering (K-Means, GMM) ...', flush=True)
    clu = clustering(tr)
    clu['selection'].to_csv(out_dir / 'clustering_selection.csv', index=False)
    clu['profiles'].to_csv(out_dir / 'cluster_profiles.csv', index=False)
    print('  [analysis] A4 relation to the label ...', flush=True)
    rel = relation_to_label(tr, pca, lda)
    rel['corr'].to_csv(out_dir / 'feature_correlation.csv')
    rel['feat_label'].to_csv(out_dir / 'feature_label_correlation.csv', index=False)
    rel['comp'].to_csv(out_dir / 'component_statistics.csv', index=False)
    plot_all(tr, desc, rank, curve, l1, pca, lda, clu, rel, fig_dir)
    write_report(tr, va, desc, rank, curve, l1, pca, lda, clu, rel, out_dir / 'DATA_ANALYSIS.md')
