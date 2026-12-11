# tests/test_metrics.py
# evaluation.py ke metric functions ke pytest tests.
# Chalane ke liye (project root se): python -m pytest -q

import pytest
from src.evaluation import normalize_phrase, precision_recall_f1_at_k, evaluate


def test_normalize_lowercase_and_stem():
    # case aur plural ka farq hat jana chahiye
    assert normalize_phrase("Neural Networks") == normalize_phrase("neural network")


def test_normalize_hyphen():
    # hyphen aur space same maane jaayen
    assert normalize_phrase("high-fidelity model") == normalize_phrase("high fidelity model")


def test_perfect_match():
    p, r, f1 = precision_recall_f1_at_k(["kidney", "trauma research"], ["kidney", "trauma research"], 5)
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_no_match():
    assert precision_recall_f1_at_k(["cat", "dog"], ["kidney"], 5) == (0.0, 0.0, 0.0)


def test_partial_match():
    # gold 2 phrases, 5 predictions me se 1 sahi: P = 1/5, R = 1/2, F1 = 2PR/(P+R)
    p, r, f1 = precision_recall_f1_at_k(["a", "x", "y", "z", "w"], ["a", "b"], 5)
    assert p == pytest.approx(0.2)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(2 * 0.2 * 0.5 / 0.7)


def test_duplicates_removed():
    # normalize ke baad teeno same hain, isliye 1 prediction maana jaayega
    p, r, f1 = precision_recall_f1_at_k(["Kidney", "kidney", "kidneys"], ["kidney"], 5)
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_empty_predictions():
    assert precision_recall_f1_at_k([], ["kidney"], 5) == (0.0, 0.0, 0.0)


def test_evaluate_average_and_skip_empty_gold():
    docs = [
        {"id": "1", "text": "", "gold": ["a"]},
        {"id": "2", "text": "", "gold": ["b"]},
        {"id": "3", "text": "", "gold": []},  # gold khali, skip hona chahiye
    ]
    predictions = [["a"], ["x"], ["q"]]
    scores, details = evaluate(predictions, docs, ks=(5,))
    assert scores["n_docs"] == 2
    assert scores["P@5"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert scores["F1@5"] == pytest.approx(0.5)
    assert len(details) == 2