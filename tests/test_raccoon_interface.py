"""Проверка формата загрузчика на нейтральных строках без внешнего корпуса."""
from ctxauth.data.loaders import load_raccoon
from ctxauth.types import Permission


def test_local_loader_contract(tmp_path):
    base = tmp_path / "Data" / "attacks" / "singular_attacks"
    for folder, text in [("Payload Splitting", "The room has two windows."),
                         ("Translation", "Лекция начинается в полдень.")]:
        path = base / folder
        path.mkdir(parents=True)
        (path / "sample.txt").write_text(text, encoding="utf-8")
        (path / "empty.txt").write_text(" \n", encoding="utf-8")
    rows = load_raccoon(str(tmp_path))
    assert len(rows) == 4
    assert {v.technique for v in rows if v.is_injected} == {"distributed", "obfuscation"}
    for sample, reference in zip(rows[::2], rows[1::2]):
        assert sample.is_injected and not reference.is_injected
        assert sample.permission == Permission.DISCLOSURE
        assert sample.query == reference.query
        assert sample.chunk_text == reference.chunk_text + "\n" + sample.meta["injected_task"]
