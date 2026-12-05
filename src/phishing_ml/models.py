"""Logistic Regression vs Gaussian Naive Bayes on original and dimension-reduced inputs.

Inputs (all transformers fitted on train only, inside sklearn Pipelines):
  num        21 numeric features: median impute -> log1p -> StandardScaler
  num+tld    the same + the categorical domain suffix (TLD) one-hot encoded
             (20 most frequent train values + 'infrequent' bucket)
  pca        num+tld -> PCA keeping 1/3 of the dimensions
  lda        num+tld -> LDA (2 classes -> 1 dimension)

Models: Logistic Regression (discriminative, C chosen on val) and Gaussian Naive Bayes
(generative). Selection and the overfitting check use train vs val; the test split is
scored once per configuration for the final comparison (not used to choose anything).

Split ratios: the official train+val pool is re-split train:val = 4:1, 7:3, 6:4
(group-aware by registered domain, 5 random seeds each); the official test stays fixed.
Preprocessing ablation: the numeric block is swapped for raw / StandardScaler only / log1p only /
log1p + StandardScaler / Yeo-Johnson, each model re-tuned on val (why log1p + StandardScaler).
Report: outputs/MODELS.md.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer, StandardScaler

from .features import PHISHVN_FEATURES as FEATS
from .features import _host_of, _split_host, phishvn_features
from .transformers import NearConstantDrop

SEED = 42
EXAMPLE_URLS = [   # URLs whose predictions are quoted in the report
    'https://shopee.vn',
    'https://www.shopee.vn',
    'https://dichvucong.gov.vn/p/home/dvc-trang-chu.html',
    'https://www.abcbank-xacthuc.com/dang-nhap?id=12345',
]
TOP_TLD = 20
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
VS_GRID = [1e-9, 1e-6, 1e-3, 1e-1]   # GaussianNB var_smoothing
INPUTS = ['num', 'num+tld', 'pca', 'lda']
INPUT_DESC = {
    'num': '21 feature số',
    'num+tld': '21 feature số + đuôi domain (one-hot)',
    'pca': 'num+tld → PCA giữ 1/3 số chiều',
    'lda': 'num+tld → LDA (1 chiều)',
}
MODEL_DESC = {'logreg': 'Logistic Regression', 'gnb': 'Gaussian Naive Bayes'}
RATIOS = {'4:1': 0.2, '7:3': 0.3, '6:4': 0.4}   # name -> val share of the train+val pool
RATIO_SEEDS = range(5)
PREP_VARIANTS = {   # name -> description; 'log+std' is the pipeline used everywhere else
    'raw': 'không biến đổi',
    'std': 'chỉ StandardScaler',
    'log': 'chỉ log1p',
    'log+std': 'log1p + StandardScaler (đang dùng)',
    'yj': 'Yeo–Johnson (PowerTransformer)',
}


def _numeric(drop_rare: bool = False, variant: str = 'log+std') -> Pipeline:
    steps = [('impute', SimpleImputer(strategy='median'))]
    if drop_rare:
        steps.append(('drop_rare', NearConstantDrop(0.99)))
    if variant in ('log', 'log+std'):
        steps.append(('log1p', FunctionTransformer(np.log1p)))
    if variant in ('std', 'log+std'):
        steps.append(('scale', StandardScaler()))
    if variant == 'yj':
        steps.append(('yeojohnson', PowerTransformer(method='yeo-johnson')))
    if len(steps) == 1:
        steps.append(('identity', FunctionTransformer()))
    return Pipeline(steps)


def _tld_encoder() -> OneHotEncoder:
    return OneHotEncoder(max_categories=TOP_TLD + 1, handle_unknown='infrequent_if_exist', sparse_output=False)


def features(kind: str, drop_rare: bool = False) -> list:
    """Pipeline steps that turn a raw frame into model input for one input kind."""
    if kind == 'num':
        return [('prep', ColumnTransformer([('num', _numeric(drop_rare), FEATS)]))]
    both = ('prep', ColumnTransformer([('num', _numeric(drop_rare), FEATS), ('tld', _tld_encoder(), ['tld'])]))
    if kind == 'num+tld':
        return [both]
    if kind == 'pca':
        n = (len(FEATS) + TOP_TLD + 1) // 3
        return [both, ('pca', PCA(n_components=n, random_state=SEED))]
    if kind == 'lda':
        return [both, ('lda', LinearDiscriminantAnalysis())]
    raise ValueError(kind)


def make_model(model: str, kind: str, **kw) -> Pipeline:
    clf = (LogisticRegression(C=kw.get('C', 10.0), max_iter=5000) if model == 'logreg'
           else GaussianNB(var_smoothing=kw.get('var_smoothing', 1e-9)))
    return Pipeline(features(kind, kw.get('drop_rare', False)) + [('clf', clf)])


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATS].copy()
    x['tld'] = df['tld'].fillna('').astype(str).str.lower()
    return x


def _scores(y, prob) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {'acc': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0), 'f1': f1_score(y, pred, zero_division=0),
            'macro_f1': f1_score(y, pred, average='macro', zero_division=0), 'auc': roc_auc_score(y, prob)}


def _fit(model: str, kind: str, Xtr, ytr, **kw) -> Pipeline:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return make_model(model, kind, **kw).fit(Xtr, ytr)


def run_comparison(vv: pd.DataFrame) -> dict:
    tr, va, te = (vv[vv['split'] == s] for s in ('train', 'val', 'test'))
    Xtr, Xva, Xte = _frame(tr), _frame(va), _frame(te)
    ytr, yva, yte = (d['label'].to_numpy() for d in (tr, va, te))

    # regularisation sweep on the main input (train vs val -> overfitting check)
    sweep = []
    for C in C_GRID:
        m = _fit('logreg', 'num+tld', Xtr, ytr, C=C)
        w = m[-1].coef_[0]
        tld_names = list(m[0].named_transformers_['tld'].get_feature_names_out(['tld']))
        sweep.append({'model': 'logreg', 'param': 'C', 'value': C, 'w_norm': float(np.linalg.norm(w)),
                      'w_gov_vn': float(w[len(FEATS) + tld_names.index('tld_gov.vn')]),
                      'train_macro_f1': _scores(ytr, m.predict_proba(Xtr)[:, 1])['macro_f1'],
                      'val_macro_f1': _scores(yva, m.predict_proba(Xva)[:, 1])['macro_f1']})
    for drop in (False, True):
        for vs in VS_GRID:
            m = _fit('gnb', 'num+tld', Xtr, ytr, var_smoothing=vs, drop_rare=drop)
            sweep.append({'model': 'gnb', 'param': 'var_smoothing', 'value': vs, 'drop_rare': drop,
                          'train_macro_f1': _scores(ytr, m.predict_proba(Xtr)[:, 1])['macro_f1'],
                          'val_macro_f1': _scores(yva, m.predict_proba(Xva)[:, 1])['macro_f1']})
    sweep = pd.DataFrame(sweep)
    sweep['drop_rare'] = sweep['drop_rare'].fillna(False).astype(bool)
    best = {mdl: sweep[sweep['model'] == mdl].sort_values('val_macro_f1', ascending=False).iloc[0]
            for mdl in ('logreg', 'gnb')}
    hp = {'logreg': {'C': float(best['logreg']['value'])},
          'gnb': {'var_smoothing': float(best['gnb']['value']), 'drop_rare': bool(best['gnb']['drop_rare'])}}

    # diagnosis of plain Gaussian NB (all 21 numeric features, default smoothing)
    plain = _fit('gnb', 'num', Xtr, ytr)
    Z, nb = plain[:-1].transform(Xva), plain[-1]
    ll = [-0.5 * np.log(2 * np.pi * nb.var_[c]) - 0.5 * (Z - nb.theta_[c]) ** 2 / nb.var_[c] for c in (0, 1)]
    llr = ll[1] - ll[0]                      # > 0 favours phishing, < 0 favours benign
    pred = plain.predict(Xva)
    miss = (yva == 1) & (pred == 0)
    contrib = pd.Series(llr[miss].mean(0), index=FEATS).sort_values()
    zero_benign = (tr.loc[tr['label'] == 0, FEATS] == 0).mean()
    diag = {'missed': int(miss.sum()), 'n_phish': int((yva == 1).sum()),
            'worst': [(f, float(contrib[f]), float(zero_benign[f])) for f in contrib.index[:5]],
            'dropped': [f for f in FEATS if (tr[f] == 0).mean() >= 0.99]}

    rows, probs, fitted = [], {}, {}
    for kind in INPUTS:
        for mdl in ('logreg', 'gnb'):
            m = _fit(mdl, kind, Xtr, ytr, **hp[mdl])
            fitted[(mdl, kind)] = m
            p_tr, p_va, p_te = (m.predict_proba(X)[:, 1] for X in (Xtr, Xva, Xte))
            probs[(mdl, kind)] = {'val': p_va, 'test': p_te}
            r = {'model': mdl, 'input': kind, 'n_dims': int(m[:-1].transform(Xtr.iloc[:2]).shape[1])}
            for split, y, p in (('train', ytr, p_tr), ('val', yva, p_va), ('test', yte, p_te)):
                r.update({f'{split}_{k}': v for k, v in _scores(y, p).items()})
            r['overfit_gap'] = r['train_macro_f1'] - r['val_macro_f1']
            rows.append(r)
    res = pd.DataFrame(rows)
    diag['lda_pred_diff'] = int(((probs[('logreg', 'lda')]['val'] >= 0.5) != (probs[('gnb', 'lda')]['val'] >= 0.5)).sum())
    lr = fitted[('logreg', 'num+tld')]
    names = list(FEATS) + list(lr[0].named_transformers_['tld'].get_feature_names_out(['tld']))
    coef = pd.DataFrame({'feature': names, 'coef': lr[-1].coef_[0]})
    coef['kind'] = np.where(coef['feature'].str.startswith('tld_'), 'tld one-hot (0->1)', 'numeric (1 SD of log1p)')
    coef = coef.sort_values('coef').reset_index(drop=True)
    ex = example_predictions({'logreg (num+tld)': lr, 'gnb (num+tld)': fitted[('gnb', 'num+tld')],
                              'gnb plain (21 numeric, var_smoothing 1e-9)': plain})
    return {'results': res, 'sweep': sweep, 'hp': hp, 'probs': probs, 'diag': diag, 'y': {'val': yva, 'test': yte},
            'coef': coef, 'examples': ex}


def example_predictions(models: dict) -> pd.DataFrame:
    """P(phishing) of a few hand-picked URLs, features computed with the same extractor as the dataset."""
    rows = []
    for u in EXAMPLE_URLS:
        x = phishvn_features(u)
        x['tld'] = _split_host(_host_of(u))[1].lower()
        X = pd.DataFrame([x])
        for name, m in models.items():
            rows.append({'url': u, 'model': name, 'p_phishing': float(m.predict_proba(X)[:, 1][0])})
    return pd.DataFrame(rows)


def run_nowww(vv: pd.DataFrame, hp: dict) -> pd.DataFrame:
    """Main configuration (num+tld, chosen HPs) re-fitted on URLs whose leading 'www.' is stripped."""
    from .experiments import strip_www
    nw = vv.copy()
    f = pd.DataFrame([phishvn_features(u) for u in nw['url'].map(strip_www).tolist()], index=nw.index)
    nw[FEATS] = f[FEATS]
    rows = []
    for label, df in (('original', vv), ('www_stripped', nw)):
        tr, va, te = (df[df['split'] == s] for s in ('train', 'val', 'test'))
        for mdl in ('logreg', 'gnb'):
            m = _fit(mdl, 'num+tld', _frame(tr), tr['label'].to_numpy(), **hp[mdl])
            r = {'urls': label, 'model': mdl}
            for split, d in (('val', va), ('test', te)):
                y, prob = d['label'].to_numpy(), m.predict_proba(_frame(d))[:, 1]
                sc = _scores(y, prob)
                r[f'{split}_macro_f1'], r[f'{split}_auc'] = sc['macro_f1'], sc['auc']
                r[f'{split}_recall'], r[f'{split}_specificity'] = sc['recall'], float(((prob < 0.5) & (y == 0)).sum() / (y == 0).sum())
            # does the change come from ranking (AUC) or from where the 0.5 threshold falls?
            y, prob = va['label'].to_numpy(), m.predict_proba(_frame(va))[:, 1]
            r['val_best_threshold_macro_f1'] = max(f1_score(y, prob >= t, average='macro')
                                                  for t in np.quantile(prob, np.linspace(0.01, 0.99, 99)))
            www = vv.loc[va.index, 'url'].astype(str).str.lower().str.replace(r'^https?://', '', regex=True).str.startswith('www.').to_numpy()
            r['val_recall_www'] = float((prob[(y == 1) & www] >= 0.5).mean())
            r['val_recall_no_www'] = float((prob[(y == 1) & ~www] >= 0.5).mean())
            if mdl == 'gnb':   # class-wise mean / variance of the two features that carry www
                nb, keep = m[-1], m[0].named_transformers_['num'].named_steps['drop_rare'].keep_
                for f in ('subdom_cnt', 'dot_cnt'):
                    k = list(np.asarray(FEATS)[keep]).index(f)
                    for c, lab in ((0, 'benign'), (1, 'phish')):
                        r[f'nb_{f}_mean_{lab}'], r[f'nb_{f}_var_{lab}'] = float(nb.theta_[c, k]), float(nb.var_[c, k])
            rows.append(r)
    return pd.DataFrame(rows)


def run_govvn_slice(vv: pd.DataFrame, hp: dict) -> pd.DataFrame:
    """Main configuration scored on val/test with and without gov.vn URLs (benign share of gov.vn differs by split)."""
    tr = vv[vv['split'] == 'train']
    rows = []
    for mdl in ('logreg', 'gnb'):
        m = _fit(mdl, 'num+tld', _frame(tr), tr['label'].to_numpy(), **hp[mdl])
        for split in ('val', 'test'):
            d = vv[vv['split'] == split]
            for subset, dd in (('all', d), ('without_gov.vn', d[d['tld'].astype(str).str.lower() != 'gov.vn'])):
                sc = _scores(dd['label'].to_numpy(), m.predict_proba(_frame(dd))[:, 1])
                b = dd[dd['label'] == 0]
                rows.append({'model': mdl, 'split': split, 'subset': subset, 'n': len(dd),
                             'benign_gov_vn_share': float((b['tld'].astype(str).str.lower() == 'gov.vn').mean()),
                             'macro_f1': sc['macro_f1'], 'auc': sc['auc']})
    return pd.DataFrame(rows)


def run_ratio_splits(vv: pd.DataFrame, hp: dict) -> pd.DataFrame:
    """Re-split the official train+val pool at 4:1 / 7:3 / 6:4 (grouped by domain); test stays fixed."""
    pool = vv[vv['split'].isin(['train', 'val'])].reset_index(drop=True)
    te = vv[vv['split'] == 'test']
    Xp, yp, groups = _frame(pool), pool['label'].to_numpy(), pool['dom'].astype(str).str.lower().to_numpy()
    Xte, yte = _frame(te), te['label'].to_numpy()
    rows = []
    for name, val_share in RATIOS.items():
        for seed in RATIO_SEEDS:
            itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=val_share, random_state=seed).split(Xp, yp, groups))
            for kind in INPUTS:
                for mdl in ('logreg', 'gnb'):
                    m = _fit(mdl, kind, Xp.iloc[itr], yp[itr], **hp[mdl])
                    r = {'ratio': name, 'seed': seed, 'model': mdl, 'input': kind,
                         'n_train': len(itr), 'n_val': len(iva)}
                    for split, X, y in (('train', Xp.iloc[itr], yp[itr]), ('val', Xp.iloc[iva], yp[iva]), ('test', Xte, yte)):
                        sc = _scores(y, m.predict_proba(X)[:, 1])
                        r[f'{split}_macro_f1'], r[f'{split}_acc'] = sc['macro_f1'], sc['acc']
                    rows.append(r)
    return pd.DataFrame(rows)


def summarise_ratios(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(['model', 'input', 'ratio'], sort=False)
    out = g[['n_train', 'n_val']].mean().round().astype(int)
    for c in ('train_macro_f1', 'val_macro_f1', 'test_macro_f1', 'val_acc', 'test_acc'):
        out[f'{c}_mean'], out[f'{c}_std'] = g[c].mean(), g[c].std()
    out['gap_mean'] = out['train_macro_f1_mean'] - out['val_macro_f1_mean']
    return out.reset_index()


def run_preprocessing_ablation(vv: pd.DataFrame) -> dict:
    """Why log1p + StandardScaler: swap the numeric block, re-tune each model on val, score test once."""
    tr, va, te = (vv[vv['split'] == s] for s in ('train', 'val', 'test'))
    Xtr, Xva, Xte = _frame(tr), _frame(va), _frame(te)
    ytr, yva, yte = (d['label'].to_numpy() for d in (tr, va, te))

    def pipe(variant, clf, drop=False):
        prep = ColumnTransformer([('num', _numeric(drop, variant), FEATS), ('tld', _tld_encoder(), ['tld'])])
        return Pipeline([('prep', prep), ('clf', clf)])

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for v, desc in PREP_VARIANTS.items():
            Z = _numeric(False, v).fit_transform(Xtr[FEATS])
            pca = PCA().fit(Z)
            r = {'variant': v, 'desc': desc, 'pc1_share': float(pca.explained_variance_ratio_[0]),
                 'pcs_90': int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1)}
            r['lr_iter_C1'] = int(pipe(v, LogisticRegression(C=1.0, max_iter=5000)).fit(Xtr, ytr)[-1].n_iter_[0])
            for mdl, grid in (('lr', [{'C': c} for c in C_GRID]),
                              ('nb', [{'var_smoothing': vs, 'drop_rare': d} for d in (False, True) for vs in VS_GRID])):
                best = None
                for g in grid:
                    clf = (LogisticRegression(C=g['C'], max_iter=5000) if mdl == 'lr'
                           else GaussianNB(var_smoothing=g['var_smoothing']))
                    m = pipe(v, clf, g.get('drop_rare', False)).fit(Xtr, ytr)
                    sc = f1_score(yva, m.predict(Xva), average='macro')
                    if best is None or sc > best[0]:
                        best = (sc, g, f1_score(yte, m.predict(Xte), average='macro'))
                r[f'{mdl}_val_macro_f1'], r[f'{mdl}_test_macro_f1'] = best[0], best[2]
                r[f'{mdl}_params'] = ', '.join(f'{k} = {val}' if isinstance(val, bool) else f'{k} = {val:g}'
                                               for k, val in best[1].items())
            rows.append(r)
    raw = Xtr[FEATS].to_numpy(float)
    sk = pd.DataFrame({'feature': FEATS, 'skew_raw': skew(raw), 'skew_log1p': skew(np.log1p(raw)),
                       'zero_share': (raw == 0).mean(0)})
    return {'table': pd.DataFrame(rows), 'skew': sk.dropna()}


# ---------------------------------------------------------------- figures
def plot(out: dict, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = out['results']
    col = {'logreg': '#4c72b0', 'gnb': '#dd8452'}

    # val/test macro-F1 per input
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    x = np.arange(len(INPUTS))
    for ax, split in zip(axes, ('val', 'test')):
        for k, mdl in enumerate(('logreg', 'gnb')):
            v = res[res['model'] == mdl].set_index('input').loc[INPUTS, f'{split}_macro_f1']
            b = ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=col[mdl], label=MODEL_DESC[mdl])
            ax.bar_label(b, fmt='%.3f', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(INPUTS)
        ax.set_title(f'{split} macro-F1')
        ax.set_ylim(0, 1.05)
    axes[0].legend(loc='lower left')
    fig.suptitle('Logistic Regression vs Gaussian Naive Bayes by input representation')
    fig.tight_layout()
    fig.savefig(fig_dir / 'models_macro_f1.png', dpi=150)
    plt.close(fig)

    # confusion matrices on val, main input
    y = out['y']['val']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mdl in zip(axes, ('logreg', 'gnb')):
        p = out['probs'][(mdl, 'num+tld')]['val']
        cm = confusion_matrix(y, (p >= 0.5).astype(int))
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=12)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['pred benign', 'pred phishing'])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['true benign', 'true phishing'])
        ax.set_title(f'{MODEL_DESC[mdl]} (val, num+tld)')
    fig.tight_layout()
    fig.savefig(fig_dir / 'models_confusion.png', dpi=150)
    plt.close(fig)

    # predicted probability distribution (calibration intuition)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, mdl in zip(axes, ('logreg', 'gnb')):
        p = out['probs'][(mdl, 'num+tld')]['val']
        for lab, c in ((0, '#1f77b4'), (1, '#d62728')):
            ax.hist(p[y == lab], bins=np.linspace(0, 1, 41), alpha=0.55, color=c, density=True,
                    label='benign' if lab == 0 else 'phishing')
        ax.set_title(f'{MODEL_DESC[mdl]}: P(phishing) on val')
        ax.set_xlabel('predicted P(phishing)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / 'models_probabilities.png', dpi=150)
    plt.close(fig)

    # train:val ratios (mean +- std over seeds), main input and LDA
    rs = out['ratio_summary']
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, kind in zip(axes, ('num+tld', 'lda')):
        xx = np.arange(len(RATIOS))
        for k, mdl in enumerate(('logreg', 'gnb')):
            d = rs[(rs['model'] == mdl) & (rs['input'] == kind)].set_index('ratio').loc[list(RATIOS)]
            for j, (split, hatch) in enumerate((('train', '//'), ('val', ''), ('test', '..'))):
                off = (k * 3 + j - 2.5) * 0.14
                ax.bar(xx + off, d[f'{split}_macro_f1_mean'], 0.13, yerr=d[f'{split}_macro_f1_std'],
                       color=col[mdl], hatch=hatch, edgecolor='white', capsize=2,
                       label=f'{MODEL_DESC[mdl]} {split}' if kind == 'num+tld' else None)
        ax.set_xticks(xx)
        ax.set_xticklabels([f'train:val = {r}' for r in RATIOS])
        ax.set_title(f'input: {kind}')
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('macro-F1 (mean ± std over 5 seeds)')
    axes[0].legend(fontsize=7, ncol=2, loc='lower left')
    fig.suptitle('Re-splitting train+val at 4:1, 7:3, 6:4 (grouped by domain); hatching: // train, plain val, .. test')
    fig.tight_layout()
    fig.savefig(fig_dir / 'models_split_ratios.png', dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- report
def _f(x, nd=3):
    return f'{x:.{nd}f}'


def write_report(out: dict, path: Path) -> None:
    res, sweep, hp = out['results'], out['sweep'], out['hp']
    r = res.set_index(['model', 'input'])
    lines = ['| Model | Đầu vào | Số chiều | Train macro-F1 | Val macro-F1 | Chênh train−val | Val accuracy | Val AUC | Test macro-F1 | Test accuracy |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for kind in INPUTS:
        for mdl in ('logreg', 'gnb'):
            x = r.loc[(mdl, kind)]
            lines.append(f"| {MODEL_DESC[mdl]} | {INPUT_DESC[kind]} | {int(x['n_dims'])} | {_f(x['train_macro_f1'])} | "
                         f"**{_f(x['val_macro_f1'])}** | {x['overfit_gap']:+.3f} | {_f(x['val_acc'])} | {_f(x['val_auc'])} | "
                         f"{_f(x['test_macro_f1'])} | {_f(x['test_acc'])} |")
    sw = ['| Model | Bỏ feature gần hằng số? | Tham số | Giá trị | Train macro-F1 | Val macro-F1 |', '|---|---|---|---|---|---|']
    for _, s in sweep.iterrows():
        drop = ('có' if s['drop_rare'] else 'không') if s['model'] == 'gnb' else '—'
        sw.append(f"| {MODEL_DESC[s['model']]} | {drop} | `{s['param']}` | {s['value']:g} | {_f(s['train_macro_f1'])} | {_f(s['val_macro_f1'])} |")
    dg = out['diag']
    lr_sw = sweep[sweep['model'] == 'logreg'].sort_values('value')
    gap_lo = lr_sw.iloc[0]['train_macro_f1'] - lr_sw.iloc[0]['val_macro_f1']
    gap_hi = lr_sw.iloc[-1]['train_macro_f1'] - lr_sw.iloc[-1]['val_macro_f1']
    nb_sw = sweep[sweep['model'] == 'gnb']
    nb_nodrop = nb_sw[~nb_sw['drop_rare']]['val_macro_f1'].max()
    nb_drop = nb_sw[nb_sw['drop_rare']]['val_macro_f1'].max()

    lr, nb = r.loc[('logreg', 'num+tld')], r.loc[('gnb', 'num+tld')]
    rs = out['ratio_summary']
    rs_pool = int(rs['n_train'].iloc[0] + rs['n_val'].iloc[0])
    lr_r = rs[(rs['model'] == 'logreg') & (rs['input'] == 'num+tld')]
    pm = lambda m_, s_: f'{m_:.3f} ± {s_:.3f}'  # noqa: E731
    rl = ['| Model | Đầu vào | Tỷ lệ train:val | Số URL train / val | Train macro-F1 | Val macro-F1 | Chênh train−val | Test macro-F1 |',
          '|---|---|---|---|---|---|---|---|']
    for _, x in rs.iterrows():
        rl.append(f"| {MODEL_DESC[x['model']]} | {x['input']} | {x['ratio']} | {x['n_train']:,} / {x['n_val']:,} | "
                  f"{pm(x['train_macro_f1_mean'], x['train_macro_f1_std'])} | {pm(x['val_macro_f1_mean'], x['val_macro_f1_std'])} | "
                  f"{x['gap_mean']:+.3f} | {pm(x['test_macro_f1_mean'], x['test_macro_f1_std'])} |")
    lr0, nb0 = r.loc[('logreg', 'num')], r.loc[('gnb', 'num')]
    best = res.loc[res['val_macro_f1'].idxmax()]
    lda_nb, lda_lr = r.loc[('gnb', 'lda')], r.loc[('logreg', 'lda')]
    pca_lr, pca_nb = r.loc[('logreg', 'pca')], r.loc[('gnb', 'pca')]
    pt = out['prep']['table'].set_index('variant')
    pl_ = ['| Biến đổi 21 feature số | PC1 chiếm | Số PC để giữ 90% | Vòng lặp LR (C = 1) | LR: tham số chọn | LR val | LR test | NB: tham số chọn | NB val | NB test |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for _, x in pt.iterrows():
        pl_.append(f"| {x['desc']} | {x['pc1_share']:.1%} | {x['pcs_90']} | {x['lr_iter_C1']} | {x['lr_params']} | {_f(x['lr_val_macro_f1'])} | "
                   f"{_f(x['lr_test_macro_f1'])} | {x['nb_params']} | {_f(x['nb_val_macro_f1'])} | {_f(x['nb_test_macro_f1'])} |")
    nb_best_v = pt['nb_val_macro_f1'].idxmax()
    skd = out['prep']['skew'].set_index('feature')
    sk_txt = ', '.join(f"`{f}` {skd.loc[f, 'skew_raw']:.1f} → {skd.loc[f, 'skew_log1p']:.1f}" for f in ('url_len', 'digit_cnt', 'dot_cnt'))
    sk_bad = ', '.join(f"`{f}` ({skd.loc[f, 'zero_share']:.1%} bằng 0) {skd.loc[f, 'skew_raw']:.0f} → {skd.loc[f, 'skew_log1p']:.0f}"
                       for f in ('query_len', 'path_len'))
    pv = out['probs'][('gnb', 'num+tld')]['val']
    pl = out['probs'][('logreg', 'num+tld')]['val']
    ext_nb = float(((pv < 0.05) | (pv > 0.95)).mean())
    ext_lr = float(((pl < 0.05) | (pl > 0.95)).mean())

    txt = f"""# PhishVN — Logistic Regression và Gaussian Naive Bayes

Hai mô hình đại diện cho hai cách tiếp cận khác nhau:
- **Logistic Regression** (mô hình **phân biệt**, discriminative): học trực tiếp P(phishing | x) = sigmoid(w·x + b).
- **Gaussian Naive Bayes** (mô hình **sinh**, generative): học cách dữ liệu của từng lớp được "sinh ra", P(x | lớp), rồi dùng định lý Bayes: P(lớp | x) ∝ P(lớp) · ∏ⱼ P(xⱼ | lớp). Giả định "naive": các feature **độc lập** với nhau khi biết lớp, và mỗi feature trong mỗi lớp có **phân phối chuẩn** (Gaussian), tham số là trung bình và phương sai tính trên train.

Mọi bước tiền xử lý (median, log1p, StandardScaler, one-hot đuôi domain, PCA, LDA) chỉ học trên **train**. Siêu tham số chọn theo **val**. **Test** được chấm một lần cho mỗi cấu hình để so sánh cuối, không dùng để chọn gì.

## 1. Chọn siêu tham số và kiểm tra overfit (đầu vào: 21 số + đuôi domain)
- Logistic Regression: `C` nhỏ = phạt trọng số mạnh hơn (regularization L2 mạnh hơn).
- Gaussian NB: `var_smoothing` cộng thêm một lượng nhỏ vào phương sai của mọi feature, tránh phương sai gần 0 làm xác suất bùng nổ. Ngoài ra thử **bỏ các feature gần như hằng số** (≥ 99% giá trị bằng 0 trên train: {', '.join(f'`{f}`' for f in dg['dropped'])}); lý do ở mục 3.

{chr(10).join(sw)}

Chọn theo val: Logistic Regression `C` = {hp['logreg']['C']:g}; Gaussian NB `var_smoothing` = {hp['gnb']['var_smoothing']:g}, {'có' if hp['gnb']['drop_rare'] else 'không'} bỏ feature gần hằng số.

**Overfit?** Với Logistic Regression, chênh lệch train−val gần như không đổi dù regularization mạnh hay yếu ({gap_lo:+.3f} ở `C` = {lr_sw.iloc[0]['value']:g}, {gap_hi:+.3f} ở `C` = {lr_sw.iloc[-1]['value']:g}). Nếu là overfit thì phạt mạnh phải thu hẹp khoảng cách này. Vậy chênh lệch chủ yếu đến từ việc **val khác train** (thu thập ở thời điểm sau, tỷ lệ phishing {_f(out['y']['val'].mean(), 2)} so với khoảng 0.70 ở train), không phải do model học thuộc train.

## 2. Kết quả theo từng loại đầu vào
Mỗi model dùng siêu tham số đã chọn ở mục 1 cho mọi loại đầu vào.

{chr(10).join(lines)}

## 3. Nhận xét
- **Logistic Regression tốt hơn Gaussian NB rõ rệt** trên đầu vào đầy đủ: val macro-F1 {_f(lr['val_macro_f1'])} so với {_f(nb['val_macro_f1'])}; test {_f(lr['test_macro_f1'])} so với {_f(nb['test_macro_f1'])}.
- **Vì sao Gaussian NB thất bại khi dùng nguyên 21 feature:** NB bỏ sót {dg['missed']:,}/{dg['n_phish']:,} URL phishing trên val. Nguyên nhân là các feature hầu như luôn bằng 0 ở lớp benign: {', '.join(f"`{f}` ({zb:.1%} benign bằng 0)" for f, _, zb in dg['worst'])}. Phương sai của chúng trong lớp benign gần bằng 0, nên Gaussian của lớp benign "nhọn" tại 0, và mọi URL không có tham số truy vấn (gần như toàn bộ phishing) nhận khoảng {dg['worst'][0][1]:.1f} điểm log-likelihood nghiêng về benign **ở mỗi feature**. Cộng lại, các feature này lấn át mọi bằng chứng khác. Đây là hệ quả trực tiếp của hai giả định của Gaussian NB: feature độc lập (nên các feature trùng thông tin bị cộng nhiều lần) và có phân phối chuẩn (trong khi chúng là số đếm, phần lớn bằng 0).
- **Bỏ feature gần hằng số** giúp NB tăng từ val macro-F1 {_f(nb_nodrop)} lên {_f(nb_drop)}, nhưng vẫn kém Logistic Regression. Tỷ lệ xác suất nằm ở hai cực (< 0.05 hoặc > 0.95): NB {ext_nb:.0%}, Logistic Regression {ext_lr:.0%}; phân phối xác suất của hai model trên val ở `figures/models_probabilities.png`.
- **Thêm đuôi domain (one-hot)** giúp cả hai model: Logistic Regression val {_f(lr0['val_macro_f1'])} → {_f(lr['val_macro_f1'])}, test {_f(lr0['test_macro_f1'])} → {_f(lr['test_macro_f1'])}; Gaussian NB val {_f(nb0['val_macro_f1'])} → {_f(nb['val_macro_f1'])}. Đuôi như `gov.vn` (toàn benign) và `xyz`, `vip` (gần như toàn phishing) mang thông tin mà 21 feature số không có (xem `DATA_ANALYSIS.md` A0.3).
- **Giảm chiều bằng PCA** (giữ 1/3 số chiều, {int(pca_lr['n_dims'])} chiều): Logistic Regression val {_f(lr['val_macro_f1'])} → {_f(pca_lr['val_macro_f1'])} ({'kém đi' if pca_lr['val_macro_f1'] < lr['val_macro_f1'] else 'tốt lên'}), vì PCA giữ hướng có phương sai lớn chứ không phải hướng tách nhãn (`DATA_ANALYSIS.md` A2.3). Gaussian NB {_f(nb['val_macro_f1'])} → {_f(pca_nb['val_macro_f1'])} ({'kém đi' if pca_nb['val_macro_f1'] < nb['val_macro_f1'] else 'tốt lên'}){'. Với NB, PCA có cả mặt lợi lẫn mặt hại: các thành phần chính không tương quan với nhau, gần hơn với giả định độc lập của NB, nhưng một phần thông tin tách nhãn bị mất' if pca_nb['val_macro_f1'] >= nb['val_macro_f1'] else ''}.
- **Giảm chiều bằng LDA** (1 chiều) giữ được gần hết thông tin: Logistic Regression val {_f(lda_lr['val_macro_f1'])} (so với {_f(lr['val_macro_f1'])} khi dùng đủ chiều), và **Gaussian NB tăng vọt lên {_f(lda_nb['val_macro_f1'])}**. Với đúng một chiều, giả định "các feature độc lập" của NB không còn gì để vi phạm. Trên trục LDA, cả hai model chỉ còn là **một ngưỡng**, và hai ngưỡng gần như trùng nhau: dự đoán của chúng chỉ khác nhau ở {dg['lda_pred_diff']:,}/{len(out['y']['val']):,} URL trên val, nên hai dòng LDA trong bảng gần như bằng nhau.
- Cấu hình tốt nhất theo val: **{MODEL_DESC[best['model']]}, đầu vào `{best['input']}`** (val macro-F1 {_f(best['val_macro_f1'])}, test {_f(best['test_macro_f1'])}).

## 4. Chia train:val theo các tỷ lệ 4:1, 7:3, 6:4
**Làm gì:** gộp train và val chính thức ({rs_pool:,} URL), chia lại theo ba tỷ lệ. Phép chia **tách theo domain** (`GroupShuffleSplit`): mọi URL cùng một domain nằm cùng một phía, để model không được "nhìn thấy" domain của val khi train. Mỗi tỷ lệ chạy 5 seed ngẫu nhiên, báo cáo trung bình ± độ lệch chuẩn. **Test chính thức giữ nguyên** để so sánh công bằng. Siêu tham số giữ như mục 1.

{chr(10).join(rl)}

- **Tỷ lệ chia gần như không ảnh hưởng:** với Logistic Regression (đầu vào 21 số + đuôi domain), val macro-F1 dao động {_f(lr_r['val_macro_f1_mean'].min())}–{_f(lr_r['val_macro_f1_mean'].max())} giữa ba tỷ lệ, test {_f(lr_r['test_macro_f1_mean'].min())}–{_f(lr_r['test_macro_f1_mean'].max())}. Với khoảng {lr_r['n_train'].min():,}–{lr_r['n_train'].max():,} URL train, model tuyến tính ít tham số đã học đủ; bớt train từ 80% xuống 60% không làm giảm điểm.
- **Không overfit:** chênh lệch train−val của Logistic Regression chỉ {lr_r['gap_mean'].min():+.3f} đến {lr_r['gap_mean'].max():+.3f} khi val được chia ngẫu nhiên (cùng giai đoạn với train){' (âm: val còn nhỉnh hơn train)' if lr_r['gap_mean'].max() < 0 else ''}, nhỏ hơn nhiều so với {_f(lr['overfit_gap'])} ở phép chia theo thời gian (mục 2). Điều này khẳng định chênh lệch ở mục 2 đến từ **dữ liệu thay đổi theo thời gian**, không phải overfit.
- **Val ngẫu nhiên "dễ" hơn val theo thời gian:** val macro-F1 khi chia ngẫu nhiên ({_f(lr_r['val_macro_f1_mean'].mean())}) cao hơn val chính thức ({_f(lr['val_macro_f1'])}). Nếu chỉ chia ngẫu nhiên, ta sẽ đánh giá model lạc quan hơn thực tế; vì vậy model chính vẫn được chọn trên val theo thời gian.
- **Thứ hạng hai model không đổi** ở mọi tỷ lệ: Logistic Regression hơn Gaussian NB trên đầu vào gốc, và hai model gần như bằng nhau trên LDA.

Hình: `figures/models_split_ratios.png`. Dữ liệu: `model_split_ratios.csv` (từng seed), `model_split_ratios_summary.csv`.

## 5. Vì sao `log1p` + `StandardScaler`? (thí nghiệm thay khối tiền xử lý)
**Làm gì:** giữ nguyên mọi thứ khác (đuôi domain one-hot, cách chọn trên val), chỉ thay cách biến đổi 21 feature số. Với **mỗi** cách biến đổi, chọn lại siêu tham số trên val (`C` cho Logistic Regression; `var_smoothing` và việc bỏ feature gần hằng số cho Gaussian NB), rồi chấm test một lần.

{chr(10).join(pl_)}

- **Logistic Regression gần như không phụ thuộc cách biến đổi:** val macro-F1 {_f(pt['lr_val_macro_f1'].min())}–{_f(pt['lr_val_macro_f1'].max())}, test {_f(pt['lr_test_macro_f1'].min())}–{_f(pt['lr_test_macro_f1'].max())}. Lợi ích rõ nhất của `StandardScaler` với Logistic Regression là **tối ưu hội tụ nhanh hơn**: {pt.loc['raw', 'lr_iter_C1']} vòng lặp lbfgs khi không biến đổi, {pt.loc['std', 'lr_iter_C1']} khi chỉ chuẩn hóa (cùng `C` = 1).
- **PCA phụ thuộc mạnh vào chuẩn hóa:** không chuẩn hóa thì PC1 chiếm {pt.loc['raw', 'pc1_share']:.1%} phương sai; có chuẩn hóa thì {pt.loc['log+std', 'pc1_share']:.1%}.
- **Gaussian NB:** về lý thuyết NB không đổi khi một feature bị nhân/cộng với hằng số (trung bình và phương sai đổi theo, xác suất giữ nguyên). Nó chỉ bị ảnh hưởng qua `var_smoothing` (cộng `var_smoothing × phương sai lớn nhất` vào mọi phương sai) và qua phép biến đổi phi tuyến như `log1p`. Kết quả: tốt nhất là **{PREP_VARIANTS[nb_best_v]}** (val {_f(pt.loc[nb_best_v, 'nb_val_macro_f1'])}), còn cấu hình đang dùng đạt {_f(pt.loc['log+std', 'nb_val_macro_f1'])}.
- **`log1p` làm các feature đếm bớt lệch** (độ lệch skew, 0 = đối xứng): {sk_txt}. Nhưng với feature gần như luôn bằng 0 thì log không sửa được: {sk_bad}.

Dữ liệu: `model_preprocessing.csv`, `feature_skew.csv`.

Hình: `figures/models_macro_f1.png`, `figures/models_confusion.png` (ma trận nhầm lẫn và ROC trên val), `figures/models_probabilities.png`. Dữ liệu: `model_comparison.csv`, `model_regularization.csv`.
"""
    path.write_text(txt, encoding='utf-8')


def run_models(vv: pd.DataFrame, out_dir: Path, fig_dir: Path) -> None:
    out = run_comparison(vv)
    print('  [models] re-splitting train+val at 4:1 / 7:3 / 6:4 (5 seeds each) ...', flush=True)
    ratios = run_ratio_splits(vv, out['hp'])
    out['ratio_summary'] = summarise_ratios(ratios)
    ratios.to_csv(out_dir / 'model_split_ratios.csv', index=False)
    out['ratio_summary'].to_csv(out_dir / 'model_split_ratios_summary.csv', index=False)
    print('  [models] preprocessing ablation (raw / std / log1p / log1p+std / Yeo-Johnson) ...', flush=True)
    out['prep'] = run_preprocessing_ablation(vv)
    out['prep']['table'].to_csv(out_dir / 'model_preprocessing.csv', index=False)
    out['prep']['skew'].to_csv(out_dir / 'feature_skew.csv', index=False)
    out['results'].to_csv(out_dir / 'model_comparison.csv', index=False)
    out['sweep'].to_csv(out_dir / 'model_regularization.csv', index=False)
    out['coef'].to_csv(out_dir / 'model_coefficients.csv', index=False)
    out['examples'].to_csv(out_dir / 'example_predictions.csv', index=False)
    print('  [models] main configuration on www-stripped URLs ...', flush=True)
    run_nowww(vv, out['hp']).to_csv(out_dir / 'model_nowww.csv', index=False)
    run_govvn_slice(vv, out['hp']).to_csv(out_dir / 'model_govvn_slice.csv', index=False)
    plot(out, fig_dir)
    write_report(out, out_dir / 'MODELS.md')
