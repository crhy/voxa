"""The demo script's cited tools must exist in the registry (vdemo01).

docs/demo/spaced-linux-youtube.md lists every Voxa tool the YouTube tour script relies on in a
```demo-tools block. A renamed, removed or misspelled tool must break this test until the script
is corrected, so the filming document can never cite a capability the router does not have.
"""

from pathlib import Path

from voxa.agent.tools import default_registry

DOC = Path(__file__).resolve().parents[1] / "docs" / "demo" / "spaced-linux-youtube.md"
BLOCK = "```demo-tools"


def _cited_tools() -> list[str]:
    text = DOC.read_text(encoding="utf-8")
    start = text.index(BLOCK) + len(BLOCK)
    end = text.index("```", start)
    return [line.strip() for line in text[start:end].splitlines() if line.strip()]


def test_demo_script_cites_registered_tools_only():
    cited = _cited_tools()
    assert cited, "the demo script has no demo-tools block"
    names = set(default_registry().names())
    missing = [tool for tool in cited if tool not in names]
    assert not missing, f"demo script cites unregistered tools: {missing}"


def test_demo_script_covers_the_core_sequence_tools():
    cited = set(_cited_tools())
    # The task's core sequence: all themes, dictation into a fresh document, website + search,
    # and a YouTube URL playing in VLC. Each needs its tool cited in the script.
    for tool in ("change_theme", "file_dialog", "open_url", "web_search", "play_video"):
        assert tool in cited, f"the demo script must cite {tool}"