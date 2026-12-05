"""Smoke tests for the PhishVN pipeline (src/phishing_ml/pipeline.py)."""
from phishing_ml.pipeline import norm_key


def test_norm_key():
    assert norm_key('http://Example.COM/a/') == 'example.com/a'
    assert norm_key('https://EXAMPLE.com') == 'example.com'
    assert norm_key('example.com/') == 'example.com'
    assert norm_key('  HTTP://A.vn/X ') == 'a.vn/x'


def test_run_blocks_cleanly_when_inputs_missing(tmp_path, monkeypatch, capsys):
    import phishing_ml.pipeline as pl
    monkeypatch.setattr(pl, 'PHISHVN_DATA', tmp_path / 'phishvn')
    monkeypatch.setattr(pl, 'ROOT', tmp_path)
    assert pl.run_pipeline() == 2
    out = capsys.readouterr().out
    assert 'BLOCKED' in out and 'vn_compphish.csv' in out and 'Mendeley' in out
