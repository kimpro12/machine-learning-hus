"""Tests for the custom transformers (transformers.py) and data-analysis helpers (analysis.py)."""
import numpy as np
import pandas as pd

from phishing_ml.analysis import _profile_text, prep_pipeline
from phishing_ml.features import PHISHVN_FEATURES
from phishing_ml.transformers import KMeansOneHot, resample_indices


def test_kmeans_onehot_appends_one_cluster_column():
    X = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 10])
    out = KMeansOneHot(2, 0).fit(X).transform(X)
    assert out.shape == (20, 4)
    assert np.all(out[:, 2:].sum(1) == 1)
    assert len({tuple(r) for r in out[:, 2:]}) == 2


def test_resample_indices_balance():
    y = np.array([0] * 10 + [1] * 30)
    under = resample_indices(y, 'under')
    over = resample_indices(y, 'over')
    assert np.bincount(y[under]).tolist() == [10, 10]
    assert np.bincount(y[over]).tolist() == [30, 30]
    assert len(set(under)) == 20  # under-sampling never duplicates


def test_prep_pipeline_fits_on_train_only():
    tr = pd.DataFrame({c: [0.0, 1.0, 3.0] for c in PHISHVN_FEATURES})
    te = pd.DataFrame({c: [1000.0] for c in PHISHVN_FEATURES})
    pp = prep_pipeline().fit(tr)
    mean_before = pp.named_steps['scale'].mean_.copy()
    pp.transform(te)
    assert np.allclose(pp.named_steps['scale'].mean_, mean_before)
    assert np.allclose(mean_before, np.log1p([0.0, 1.0, 3.0]).mean())


def test_profile_text_mentions_www_and_query():
    overall = pd.Series({'digit_cnt_q75': 1, 'dash_cnt_q75': 0, 'url_len_q75': 20, 'url_len_q25': 10})
    row = pd.Series({'www_rate': 0.9, 'vn_rate': 0.0, 'median_path_len': 0, 'median_query_len': 5,
                     'median_digit_cnt': 3, 'median_dash_cnt': 0, 'median_url_len': 30})
    t = _profile_text(row, overall)
    assert 'có `www.`' in t and 'tham số truy vấn' in t and 'URL dài' in t and 'nhiều chữ số' in t


def test_near_constant_drop_learns_on_train():
    from phishing_ml.transformers import NearConstantDrop
    X = np.column_stack([np.r_[np.zeros(199), 5.0], np.arange(200.0)])
    d = NearConstantDrop(0.99).fit(X)
    assert d.keep_.tolist() == [1]
    assert d.transform(np.ones((3, 2))).shape == (3, 1)


def test_models_tld_onehot_handles_unseen_suffix():
    from phishing_ml.models import make_model
    n = 60
    tr = pd.DataFrame({c: np.r_[np.zeros(n // 2), np.ones(n // 2)] for c in PHISHVN_FEATURES})
    tr['tld'] = ['gov.vn'] * (n // 2) + ['xyz'] * (n // 2)
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)].astype(int)
    for model in ('logreg', 'gnb'):
        m = make_model(model, 'num+tld').fit(tr, y)
        new = tr.iloc[:2].copy()
        new['tld'] = ['never-seen', 'gov.vn']
        assert m.predict_proba(new).shape == (2, 2)


def test_numeric_variants_raw_is_identity_and_log_std_is_default():
    from phishing_ml.models import _numeric
    X = pd.DataFrame({'a': [0.0, 1.0, 9.0], 'b': [2.0, 2.0, 5.0]})
    assert np.allclose(_numeric(variant='raw').fit_transform(X), X.to_numpy())
    z = _numeric().fit_transform(X)
    assert np.allclose(z.mean(0), 0) and np.allclose(z.std(0), 1)
    assert np.allclose(_numeric(variant='log').fit_transform(X), np.log1p(X.to_numpy()))


def test_gaussian_nb_is_invariant_to_feature_scaling():
    # Why StandardScaler is not needed by Gaussian NB in theory: x -> a*x + b only rescales mean/variance.
    from sklearn.naive_bayes import GaussianNB
    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 1, (200, 3)), rng.normal(1, 2, (200, 3))])
    y = np.r_[np.zeros(200), np.ones(200)]
    a, b = np.array([100.0, 0.01, 7.0]), np.array([5.0, -3.0, 0.0])
    p1 = GaussianNB(var_smoothing=1e-15).fit(X, y).predict_proba(X)
    p2 = GaussianNB(var_smoothing=1e-15).fit(X * a + b, y).predict_proba(X * a + b)
    assert np.allclose(p1, p2)


def test_lda_direction_matches_fisher_formula():
    # Fisher: w ∝ S_w^-1 (mu1 - mu0); sklearn's LDA projection must be the same axis.
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng = np.random.RandomState(1)
    cov = [[2.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 0.5]]
    X = np.vstack([rng.multivariate_normal([0, 0, 0], cov, 300), rng.multivariate_normal([1, 2, 0.5], cov, 300)])
    y = np.r_[np.zeros(300), np.ones(300)]
    Sw = sum(np.cov(X[y == c].T) * ((y == c).sum() - 1) for c in (0, 1))
    w = np.linalg.solve(Sw, X[y == 1].mean(0) - X[y == 0].mean(0))
    z = LinearDiscriminantAnalysis().fit(X, y).transform(X)[:, 0]
    assert abs(np.corrcoef(X @ w, z)[0, 1]) > 0.9999
