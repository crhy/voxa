"""vx18: the router eval harness works end-to-end on a fake model.

The harness (tools/router_eval.py) must count per-label accuracy, build a
confusion matrix and report p50/p95 latency for any `run:` predictor - here a
tiny script that answers from a fixed table - so the fine-tuned router can be
scored the same way without a GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import router_eval  # noqa: E402


def row(utterance: str, label: str) -> str:
    return json.dumps({
        "messages": [
            {"role": "system", "content": "router"},
            {"role": "user", "content": utterance},
            {"role": "assistant", "content": label},
        ]
    })


def fake_model(tmp_path: Path, answers: dict[str, str]) -> str:
    script = tmp_path / "fake_router.py"
    script.write_text(
        "import json, sys\n"
        f"answers = {json.dumps(answers)}\n"
        "for line in sys.stdin:\n"
        "    print(answers.get(line.strip(), ''))\n",
        encoding="utf-8",
    )
    return f"python3 {script}"


def test_fake_model_scores_exact_and_reports_confusion(tmp_path: Path) -> None:
    rows = [json.loads(line) for line in (
        row("set a timer", "tool"),
        row("what is the capital of peru", "small"),
        row("who won the final", "search"),
        row("write me a poem", "big"),
    )]
    answers = {
        "set a timer": "tool",
        "what is the capital of peru": "big",      # wrong: small -> big
        "who won the final": "I think search.",    # right, wrapped in chatter
        "write me a poem": "",                     # wrong: said nothing
    }
    predict = router_eval.make_predictor("run:" + fake_model(tmp_path, answers))
    report = router_eval.evaluate(rows, predict)
    assert report["rows"] == 4
    assert report["overall"] == 0.5
    assert report["per_label"]["tool"]["accuracy"] == 1.0
    assert report["per_label"]["small"]["accuracy"] == 0.0
    assert report["confusion"]["small->big"] == 1
    assert report["confusion"]["big->"] == 1
    assert report["confusion"]["search->search"] == 1
    assert report["latency_ms"]["p50"] >= 0
    assert report["latency_ms"]["p95"] >= report["latency_ms"]["p50"]


def test_parse_label_picks_the_first_label_word() -> None:
    assert router_eval.parse_label("tool") == "tool"
    assert router_eval.parse_label("I think the label is big.") == "big"
    assert router_eval.parse_label("small brain, not big") == "small"
    assert router_eval.parse_label("no idea") == ""


def test_voxa_mode_predicts_without_any_subprocess() -> None:
    predict = router_eval.make_predictor("voxa")
    assert predict("set a timer for 10 minutes") == "tool"
    assert predict("start dictation") == "dictation"
    assert predict("how do I learn python?") == "big"
