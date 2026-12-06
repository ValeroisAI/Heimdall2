import json
from pathlib import Path

import numpy as np
import pytest

from heimdall.sentez import build, digest, grounded_example

TOKENIZER = Path(__file__).resolve().parents[2] / "04_TOKENIZERLAR/valerois_tokenizer_8k.json"


def test_corpus_contract(tmp_path):
    words = " ".join("word" + str(i) for i in range(220))
    ids = [next(str(i) for i in range(1000) if (int(digest(str(i))[:12], 16) % 100 < 10) == flag)
           for flag in [False, True]]
    texts = [words + ". The small prototype reached its first milestone during 1990.",
             words.replace("word", "item") + ". The second prototype was successfully demonstrated in 2010."]
    rows = [{"url": ids[0], "text": texts[0]}, {"url": "mirror", "text": texts[0].upper()},
            {"url": "near", "text": texts[0] + " Another fragment."},
            {"url": ids[1], "text": texts[1]}, {"url": "short", "text": "Hi"}]
    (tmp_path / "docs.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    source = dict(name="test", origin="fixture", revision="1", license="fixture", lang="en",
                  paths=["docs.jsonl"], id_field="url", max_tokens=10000)
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"sources": [source]}))
    output = tmp_path / "out"
    result = build(manifest, TOKENIZER, output, 10)
    counts = result["counts"]["test"]
    assert counts["duplicate"] == 2 and counts["low_quality"] == 1
    for split, doc_id in zip(["train", "eval"], ids):
        tokens = np.fromfile(output / f"{split}.bin", dtype="<u2")
        meta = json.loads((output / f"{split}.meta.jsonl").read_text(encoding="utf-8"))
        chat = json.loads((output / f"{split}.sft.jsonl").read_text(encoding="utf-8"))
        assert len(tokens) == counts[f"{split}_tokens"] == meta["tokens"]
        assert tokens[-1] == result["eos"] and meta["token_offset"] == 0
        assert chat["parent_sha256"] == meta["sha256"] and meta["id"] == doc_id
    with pytest.raises(FileExistsError):
        build(manifest, TOKENIZER, output)
    source["max_tokens"] = 8
    manifest.write_text(json.dumps({"sources": [source]}))
    with pytest.raises(ValueError, match="empty training set"):
        build(manifest, TOKENIZER, tmp_path / "too-small", 10)
    assert not (tmp_path / "too-small").exists()


def test_bilingual_derivation():
    text = ("Araştırmanın ilk sonuçları 1982 yılında yayımlandı. "
            "Takip çalışması 2003 yılında aynı koşullarda yapıldı.")
    example = grounded_example(text, "tr")
    assert example["messages"][-1]["content"] == "2003 − 1982 = 21"
    assert grounded_example(text, "de") is None


def test_parquet_review_filters(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    words = " ".join(f"sample{i}" for i in range(100))
    good_id = next(str(i) for i in range(100) if int(digest(str(i))[:12], 16) % 100 >= 5)
    rows = [{"url": good_id, "text": words.replace("sample", "allowed"), "rights": "MIT"},
            {"url": "held", "text": words, "rights": "MIT"},
            {"url": "restricted", "text": words, "rights": "closed"},
            {"url": "pii", "text": words + " sample@example.com", "rights": "MIT"}]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "docs.parquet")
    (tmp_path / "held.jsonl").write_text(json.dumps({"text": words}))
    source = dict(name="unit", origin="fixture", revision="1", license="per-file", lang="en",
                  paths=["docs.parquet"], id_field="url", max_tokens=10000,
                  license_field="rights", allowed_licenses=["MIT"])
    recipe = tmp_path / "manifest.json"
    recipe.write_text(json.dumps(dict(sources=[source], exclude_jsonl=["held.jsonl"])))
    result = build(recipe, TOKENIZER, tmp_path / "corpus")
    stats = result["counts"]["unit"]
    assert stats["train_documents"] == stats["benchmark_overlap"] == stats["excluded_license"] == 1
    assert stats["sensitive_pattern"] == 1


def test_teacher_evidence_gate(monkeypatch):
    from io import BytesIO
    from heimdall.sentez import teacher_example

    def respond(answer):
        pair = {"question": "What colour was the first sample?", "answer": answer}
        payload = {"choices": [{"message": {"content": json.dumps(pair)}}]}
        return BytesIO(json.dumps(payload).encode())

    passage = "In the first experiment the colour was deep blue."
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: respond("deep blue"))
    assert teacher_example(passage, "en", "fixture")["messages"][-1]["content"] == "deep blue"
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: respond("bright yellow"))
    assert teacher_example(passage, "en", "fixture") is None
