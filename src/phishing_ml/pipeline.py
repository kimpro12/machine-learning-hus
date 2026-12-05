"""PhishVN pipeline: data loading, audit, and the entry points of the midterm analyses.

Running::

    python -m phishing_ml.cli run          # audit -> data analysis -> models -> supplementary experiments
    python -m phishing_ml.cli analysis     # only the data analysis   (analysis.py -> outputs/DATA_ANALYSIS.md)
    python -m phishing_ml.cli models       # only LogReg vs Gaussian NB (models.py   -> outputs/MODELS.md)

reproduces everything under outputs/ from data/phishvn/data/*.csv (official
release, MANIFEST-verified). PhishVN is the only dataset used.

Conventions (must stay stable for reproducibility):
- PhishVN label: 1 = phishing, 0 = benign. Positive class = phishing (1).
- Features: PHISHVN_FEATURES (21 numeric, scheme-stripped, is_https excluded).
- Official group-aware temporal split (split column) is preserved; HP selection
  uses validation only; the test split is only used for reporting.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .features import PHISHVN_FEATURES as FEATS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs'
FIG = ROOT / 'outputs' / 'figures'
PHISHVN_DATA = ROOT / 'data' / 'phishvn' / 'data'


def norm_key(s: object) -> str:
    """Normalized join key: strip scheme, lowercase, drop trailing slash."""
    t = str(s).strip().lower()
    if t.startswith('http://'):
        t = t[7:]
    elif t.startswith('https://'):
        t = t[8:]
    return t.rstrip('/')


def load_frames():
    """Load release tables + merge source/scenario via normalized key."""
    v = pd.read_csv(PHISHVN_DATA / 'vn_compphish.csv', low_memory=False)
    d = pd.read_csv(PHISHVN_DATA / 'dataset_url.csv', low_memory=False)
    v['k'] = v['url'].map(norm_key)
    d['k'] = d['url'].map(norm_key)
    vv = pd.merge(v, d[['k', 'source', 'scenario']], on='k', how='left')
    vv['has_path'] = (vv['path_len'] > 0).astype(int)
    vv['has_query'] = (vv['query_len'] > 0).astype(int)
    vv['is_vn'] = vv['tld'].astype(str).str.lower().isin(
        ['vn', 'com.vn', 'gov.vn', 'edu.vn', 'net.vn', 'org.vn']).astype(int)
    return vv


# ---------------------------------------------------------------- audit
def run_audit(vv: pd.DataFrame) -> dict:
    stats: dict = {
        'n': int(len(vv)),
        'label_counts': {int(k): int(n) for k, n in vv['label'].value_counts().items()},
        'tier_counts': {str(k): int(n) for k, n in vv['tier'].value_counts().items()},
        'split_counts': {str(k): int(n) for k, n in vv['split'].value_counts().items()},
        'exact_url_dups': int(vv.duplicated(subset=['url'], keep='first').sum()),
    }
    nk = vv['url'].astype(str).str.strip().str.lower().map(
        lambda s: s[7:] if s.startswith('http://') else (s[8:] if s.startswith('https://') else s))
    vc = nk.value_counts()
    stats['norm_dup_groups'] = int((vc > 1).sum())
    stats['norm_extra_rows'] = int((vc[vc > 1] - 1).sum()) if stats['norm_dup_groups'] else 0
    doms = vv['dom'].astype(str).str.lower()
    tr, va, te = (set(doms[vv['split'] == s]) for s in ('train', 'val', 'test'))
    stats['domain_overlap'] = {
        'train_val': len(tr & va), 'train_test': len(tr & te), 'val_test': len(va & te)}
    h = vv.copy()
    stats['is_https_by_label'] = {
        str(k): float(x) for k, x in h.groupby('label')['is_https'].mean().items()}
    rows = []
    for c in FEATS + ['is_https']:
        g = vv.groupby('label')[c]
        rows.append({
            'feature': c,
            'mean_phish': float(g.mean().loc[1]), 'mean_benign': float(g.mean().loc[0]),
            'median_phish': float(g.median().loc[1]), 'median_benign': float(g.median().loc[0]),
            'excluded_from_model': c == 'is_https',
            'reason': 'collection artefact per authors' if c == 'is_https'
                      else 'lexical, URL-computable',
        })
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'feature_audit.csv', index=False)
    return stats


# ---------------------------------------------------------------- orchestrator
def missing_inputs() -> list[str]:
    """Input files the full pipeline + reports need; empty list = ready to run."""
    need = [PHISHVN_DATA / 'vn_compphish.csv', PHISHVN_DATA / 'dataset_url.csv']
    return [str(p.relative_to(ROOT)) for p in need if not p.exists()]


def run_supplementary(vv: pd.DataFrame | None = None) -> int:
    """Post-hoc LogReg experiments: preprocessing ablation + leave-one-source-out."""
    from .experiments import run_experiments
    if vv is None:
        if _blocked():
            return 2
        vv = load_frames()
    print('[phishvn] supplementary experiments (preprocessing ablation + LOSO)...', flush=True)
    t0 = time.time()
    run_experiments(vv, OUT, FIG)
    print(f'[phishvn] supplementary DONE in {time.time() - t0:.1f}s -> outputs/EXPERIMENTS.md', flush=True)
    return 0


def run_data_analysis(vv: pd.DataFrame | None = None) -> int:
    """data description, feature selection, PCA, LDA, clustering on train -> outputs/DATA_ANALYSIS.md."""
    from .analysis import run_analysis
    if vv is None:
        if _blocked():
            return 2
        vv = load_frames()
    print('[phishvn] data analysis (description, feature selection, PCA, LDA, clustering)...', flush=True)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    run_analysis(vv, OUT, FIG)
    print(f'[phishvn] data analysis DONE in {time.time() - t0:.1f}s -> outputs/DATA_ANALYSIS.md', flush=True)
    return 0


def run_model_comparison(vv: pd.DataFrame | None = None) -> int:
    """Logistic Regression vs Gaussian Naive Bayes on num / num+TLD / PCA / LDA -> outputs/MODELS.md."""
    from .models import run_models
    if vv is None:
        if _blocked():
            return 2
        vv = load_frames()
    print('[phishvn] model comparison (Logistic Regression vs Gaussian NB)...', flush=True)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    run_models(vv, OUT, FIG)
    print(f'[phishvn] model comparison DONE in {time.time() - t0:.1f}s -> outputs/MODELS.md', flush=True)
    return 0


def _blocked() -> bool:
    miss = missing_inputs()
    if miss:
        print('BLOCKED: missing input files:')
        for m in miss:
            print(f'  {m}')
        print('PhishVN: download from Mendeley DOI 10.17632/b97hxbxtpd.4 and extract into data/phishvn/.')
    return bool(miss)


def run_pipeline() -> int:
    if _blocked():
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print('[phishvn] loading data...', flush=True)
    vv = load_frames()
    print('[phishvn] audit...', flush=True)
    audit = run_audit(vv)
    print(f"[phishvn] audit: n={audit['n']} dups={audit['exact_url_dups']} "
          f"overlap={audit['domain_overlap']}", flush=True)
    run_data_analysis(vv)
    run_model_comparison(vv)
    run_supplementary(vv)
    print(f'[phishvn] DONE in {time.time() - t0:.1f}s -> outputs/', flush=True)
    return 0
