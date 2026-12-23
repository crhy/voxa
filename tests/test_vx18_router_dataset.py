"""vx18: the router fine-tune corpus is split honestly.

The whole point of data/router/{train,eval}.jsonl is that nothing in eval was
ever trained on - real rows included - and that the chat rows load as-is.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from router_make_dataset import LABELS, SYSTEM, normalize  # noqa: E402

DATA = ROOT / "data" / "router"


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_both_splits_exist_and_are_chat_format() -> None:
    for name in ("train.jsonl", "eval.jsonl"):
        assert (DATA / name).stat().st_size > 0, name
        for row in rows(name):
            msgs = row["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            assert msgs[0]["content"] == SYSTEM
            assert msgs[1]["content"].strip()
            assert msgs[2]["content"] in LABELS


def test_train_is_big_enough_and_covers_every_label() -> None:
    train = rows("train.jsonl")
    assert len(train) >= 3000
    labels = {row["messages"][2]["content"] for row in train}
    assert labels == set(LABELS)


def test_no_utterance_is_in_both_splits() -> None:
    train = {normalize(row["messages"][1]["content"]) for row in rows("train.jsonl")}
    # every eval row - held-out real or holdout - stays out of train
    for row in rows("eval.jsonl"):
        assert normalize(row["messages"][1]["content"]) not in train


def test_holdout_rows_are_eval_only_and_small_or_big() -> None:
    evalr = rows("eval.jsonl")
    hold = [row for row in evalr if row["source"] == "holdout"]
    assert len(hold) >= 60
    assert all(row["messages"][2]["content"] in ("small", "big") for row in hold)
    train_sources = {row["source"] for row in rows("train.jsonl")}
    assert "holdout" not in train_sources


def test_real_rows_mark_the_relabel_and_sources_are_kept_separate() -> None:
    real = [row for row in rows("train.jsonl") + rows("eval.jsonl") if row["source"] == "real"]
    assert real and any(row.get("relabelled") for row in real)
    assert all(isinstance(row.get("relabelled"), bool) for row in real)
    assert any(row["source"] == "gen" for row in rows("train.jsonl"))


def test_no_personal_data_shipped() -> None:
    pii = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\bmy (?:email|address|phone number) is\b", re.I)
    for name in ("train.jsonl", "eval.jsonl"):
        for row in rows(name):
            assert not pii.search(row["messages"][1]["content"]), row["messages"][1]["content"]


def test_readme_documents_sources_and_license() -> None:
    readme = (DATA / "README.md").read_text(encoding="utf-8")
    for word in ("real", "holdout", "generated", "licence", "rhy license 1.0"):
        assert word in readme.lower(), word
