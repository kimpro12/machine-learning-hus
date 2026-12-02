"""Smoke tests for the PhishVN pipeline (src/phishing_ml/pipeline.py)."""
import numpy as np
from phishing_ml.pipeline import grids, norm_key, _slice_frame


def test_norm_key():
    assert norm_key('http://Example.COM/a/') == 'example.com/a'
    assert norm_key('https://EXAMPLE.com') == 'example.com'
    assert norm_key('example.com/') == 'example.com'
    assert norm_key('  HTTP://A.vn/X ') == 'a.vn/x'


def test_grids_spec_stable():
    g = grids()
    names = [m[0] for m in g]
    assert names == ['dummy_most_frequent',
                     'logreg_C0.1', 'logreg_C1', 'logreg_C10',
                     'rf_mdNone_msl1', 'rf_md16_msl1', 'rf_mdNone_msl3',
                     'linsvc_C0.1', 'linsvc_C1', 'linsvc_C10']
    assert len(names) == 10


def test_slice_frame_flags_tiny_n():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    s = np.array([0.1, 0.9, 0.8, 0.7])
    r = _slice_frame(y, p, s, 'x', 'FULL')
    assert r['n'] == 4 and r['tiny_n_flag'] is True
    assert r['accuracy'] == 0.75


def test_run_blocks_cleanly_when_inputs_missing(tmp_path, monkeypatch, capsys):
    import phishing_ml.pipeline as pl
    monkeypatch.setattr(pl, 'PHISHVN_DATA', tmp_path / 'phishvn')
    monkeypatch.setattr(pl, 'ROOT', tmp_path)
    assert pl.run_pipeline('quick') == 2
    out = capsys.readouterr().out
    assert 'BLOCKED' in out and 'vn_compphish.csv' in out and 'Mendeley' in out
