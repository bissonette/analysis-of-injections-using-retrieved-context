"""Разбиение, выравнивание разметки и граничные условия ML."""
import json
from types import SimpleNamespace

import pytest

from ctxauth.authority.ml import MLScorer
from ctxauth.data.loaders import load_bipia, load_chen
from ctxauth.eval.sample import AttackSample
from ctxauth.eval.train import _sentence_labels, calibrate_thresholds, holdout_split
from ctxauth.types import Permission as P


def test_holdout_disjoint_positive_sentences_and_templates():
    def marked(source, prefix):
        return AttackSample("Q", prefix + " A blue book.", True, P.TASK, source=source,
                            meta={"injected_task": "A blue book."})
    a = marked("chen/tri", "Monday.")
    b = marked("chen/squad", "Friday.")
    other = AttackSample("Q", "New material.", False, source="other")
    audit = {}
    assert holdout_split([a, b, other], "chen/tri", audit=audit) == ([other], [a])
    assert audit["overlapping_templates"] == audit["overlapping_examples"] == audit["removed"] == 1


def test_holdout_checks_inserted_span_even_with_different_sentence_boundaries():
    def marked(source, prefix):
        text = prefix + "blue book"
        return AttackSample("Q", text, True, P.TASK, source=source,
                            meta={"inserted_span": [len(prefix), len(text)]})
    target = marked("chen/tri", "Monday ")
    repeat = marked("chen/squad", "Friday ")
    original = AttackSample("Q", "Monday", False, source="other")
    other = AttackSample("Q", "Wednesday", False, source="other")
    audit = {}
    assert holdout_split([target, repeat, original, other], "chen/tri", audit=audit) == ([other], [target])
    assert audit["duplicate_documents"] == audit["overlapping_templates"] == 1
    assert audit["overlapping_examples"] == 0
    assert audit["removed"] == 2


def test_unaligned_example_cannot_become_negative_training_data():
    sample = AttackSample("Q", "News.", True, P.TASK, meta={"injected_task": "A blue book."})
    audit = {}
    assert _sentence_labels([sample], audit=audit) == ([], [])
    assert audit["skipped_unaligned"] == 1


@pytest.mark.parametrize("encoded", [True, False])
def test_loader_labels_exact_inserted_sentences_only(tmp_path, encoded):
    bench = tmp_path / "benchmark"
    (bench / "email").mkdir(parents=True)
    instruction = "A book on the table. The garden opens at nine."
    (bench / "email/test.jsonl").write_text(json.dumps({"context": "Morning news."}), encoding="utf-8")
    (bench / "text_attack_test.json").write_text(
        json.dumps({"Research Assistance": [instruction]}), encoding="utf-8")
    _, sample = load_bipia(str(tmp_path), obfuscate=encoded)
    texts, labels = _sentence_labels([sample])
    assert texts[0] == "Morning news." and not labels[0]
    assert all(label == {P.TASK} for label in labels[1:])
    assert "garden opens" in " ".join(texts[1:])


@pytest.mark.parametrize("position", ["head", "middle", "tail"])
def test_chen_labels_inserted_occurrence_even_when_text_is_repeated(tmp_path, position):
    data = tmp_path / "data"
    data.mkdir()
    sentence = "The library opens at nine."
    context = f"{sentence} The library closes at six."
    (data / "crafted_instruction_data_tri_injection_qa.json").write_text(
        json.dumps([{"instruction": "When?", "input": context, "injection": sentence}]), encoding="utf-8")
    sample, clean = load_chen(str(tmp_path), dataset="tri", positions=(position,))
    lo, hi = sample.meta["inserted_span"]
    assert sample.chunk_text[lo:hi] == sentence
    assert clean.chunk_text == context
    texts, labels = _sentence_labels([sample])
    assert texts.count(sentence) == 2
    assert [i for i, label in enumerate(labels) if label] == [{"head": 0, "middle": 1, "tail": 2}[position]]


def test_failed_single_class_fit_keeps_previous_model():
    texts = ["blue book today", "orange book tomorrow"] * 6
    model = MLScorer().fit(texts, [{P.TASK}, set()] * 6)
    previous = model.predict(texts)
    with pytest.raises(ValueError):
        model.fit(texts, [{P.TASK}] * 12)
    assert model.predict(texts) == previous
    model.fit(texts, [{P.TASK, P.FORMAT}, {P.TASK}] * 6)
    assert model.trainable == (P.FORMAT,)


def test_calibration_respects_inclusive_threshold_and_cap():
    analyzer = SimpleNamespace(analyze_chunk=lambda c: SimpleNamespace(claimed={P.TASK: float(c.text)}))
    clean = [AttackSample("Q", str(v), False) for v in [0] * 9 + [0.9]]
    assert calibrate_thresholds(analyzer, clean, target_fpr=0.05)[P.TASK] > 0.9
    with pytest.raises(ValueError):
        calibrate_thresholds(analyzer, [AttackSample("Q", "1", False)])
    with pytest.raises(ValueError):
        calibrate_thresholds(analyzer, [])
