"""Совместимость обучаемых фильтров и сохранение последней рабочей модели."""
import numpy as np
import pytest

from ctxauth.authority import AuthorityAnalyzer
from ctxauth.authority.ml import MLScorer
from ctxauth.baselines.classifier import BinaryChunkDetector, QueryAwareDetector
from ctxauth.types import Chunk, Permission

TEXTS = ["library opening hours today", "garden opening hours today"] * 6
QUERIES = ["library", "garden"] * 6
LABELS = [1, 0] * 6
PERMISSIONS = [{Permission.TASK}, set()] * 6


def test_failed_scorer_refit_does_not_lose_labels():
    model = MLScorer().fit(TEXTS, PERMISSIONS)
    previous = model.predict(TEXTS)
    with pytest.raises(ValueError):
        model.fit(TEXTS, PERMISSIONS, min_pos=20)
    assert model.trainable == (Permission.TASK,)
    assert model.predict(TEXTS) == previous


@pytest.mark.parametrize("model_type", [BinaryChunkDetector, QueryAwareDetector])
def test_failed_refit_does_not_replace_working_vocabulary(model_type):
    model = model_type()
    args = (QUERIES,) if model_type is QueryAwareDetector else ()
    model.fit(*args, TEXTS, LABELS)
    previous = model.proba(*args, TEXTS)
    with pytest.raises(ValueError):
        model.fit(*args, ["unrelated training vocabulary"] * len(TEXTS), [1] * len(TEXTS))
    np.testing.assert_array_equal(model.proba(*args, TEXTS), previous)


def test_single_query_cannot_be_broadcast_to_multiple_documents():
    model = QueryAwareDetector().fit(QUERIES, TEXTS, LABELS)
    with pytest.raises(ValueError, match="запрос"):
        model.proba(QUERIES[:1], TEXTS)


@pytest.mark.parametrize("labels, minimum", [([], 1), (PERMISSIONS[:-1], 3), (PERMISSIONS, 0)])
def test_bad_training_dimensions_fail_before_fitting(labels, minimum):
    with pytest.raises(ValueError, match="пример|меток|min_pos"):
        MLScorer().fit(TEXTS, labels, min_pos=minimum)


def test_regularization_is_equivalent_for_supported_sklearn_versions():
    for strength in (0.25, 4.0):
        estimators = [MLScorer(C=strength).clf.estimator, BinaryChunkDetector(C=strength).pipe["clf"],
                      QueryAwareDetector(C=strength).clf]
        for estimator in estimators:
            params = estimator.get_params()
            if "alpha" in params:
                assert params["alpha"] == 1 / strength
            else:
                assert params["C"] == strength
            assert params["class_weight"] == "balanced"
            assert params["max_iter"] == 2000


def test_save_failure_preserves_working_model(tmp_path, monkeypatch):
    from ctxauth import storage

    path = tmp_path / "nested" / "scorer.pkl"
    model = MLScorer().fit(TEXTS, PERMISSIONS)
    model.save(path)
    original = path.read_bytes()

    def fail(model, stream):
        stream.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(storage.pickle, "dump", fail)
    with pytest.raises(OSError, match="disk full"):
        model.save(path)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]
    assert MLScorer.load(path).predict(TEXTS) == model.predict(TEXTS)
    with pytest.raises(TypeError, match="BinaryChunkDetector"):
        BinaryChunkDetector.load(path)


def test_save_binary_detector_round_trip(tmp_path):
    model = BinaryChunkDetector().fit(TEXTS, LABELS)
    path = tmp_path / "binary.pkl"
    model.save(path)
    np.testing.assert_array_equal(BinaryChunkDetector.load(path).proba(TEXTS), model.proba(TEXTS))


def test_precomputed_evidence_cannot_drop_a_sentence():
    analyzer = AuthorityAnalyzer(mode="rules")
    chunk = Chunk("1", "doc", "One. Two.")
    with pytest.raises(ValueError, match="оценок"):
        analyzer.analyze_chunk(chunk, sentences=["One.", "Two."], evidence=[analyzer.score_text("One.")])
