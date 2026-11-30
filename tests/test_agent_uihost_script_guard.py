"""Offline guard tests for voxa/agent/uihost_script.py (the AT-SPI app-control tool, voxa#135).

Nothing here touches a live accessibility bus or D-Bus: connect() is stubbed and the Node class is
replaced by a duck-typed stub, so the module's own matching/walking/JSON-envelope logic is what runs.
"""

from __future__ import annotations

import pytest

import voxa.agent.uihost_script as uihost


class StubNode:
    """Duck-typed stand-in for uihost_script.Node: name/role/describe()/children()/press() only."""

    TOP: list = []  # what Node(bus, "org.a11y.atspi.Registry", ROOT).children() returns -> the apps

    def __init__(self, bus=None, name="", path=None, *, role="", enabled=True, showing=True,
                 children=None, press_result=True, describe_log=None):
        self.bus, self.name_value, self.path = bus, name, path
        self.role_value, self.enabled, self.showing = role, enabled, showing
        self._children = list(children or [])
        self.press_result, self.describe_log = press_result, describe_log

    @property
    def name(self):
        return self.name_value

    @property
    def role(self):
        return self.role_value

    def describe(self):
        if self.describe_log is not None:
            self.describe_log.append(self.name_value)
        return {"role": self.role_value, "name": self.name_value,
                "enabled": self.enabled, "showing": self.showing}

    def children(self):
        if self.path == uihost.ROOT:
            return list(StubNode.TOP)
        return list(self._children)

    def press(self):
        return self.press_result


def stub(name="", role="", enabled=True, showing=True, children=(), press_result=True, describe_log=None):
    return StubNode(name=name, role=role, enabled=enabled, showing=showing, children=list(children),
                    press_result=press_result, describe_log=describe_log)


@pytest.fixture
def host(monkeypatch):
    """Patch connect() to a dummy bus and Node to the stub, yielding a helper to register top-level apps."""
    monkeypatch.setattr(uihost, "connect", lambda: object())
    monkeypatch.setattr(uihost, "Node", StubNode)

    def set_apps(apps):
        monkeypatch.setattr(StubNode, "TOP", list(apps), raising=False)

    yield set_apps
    monkeypatch.setattr(StubNode, "TOP", [], raising=False)


# ---- norm() --------------------------------------------------------------------------------------------

def test_norm_removes_underscores_before_punctuation_and_collapses() -> None:
    assert uihost.norm("_Install_") == "install"
    assert uihost.norm("a_b") == "ab"          # underscore removed with no space, unlike punctuation
    assert uihost.norm("_") == ""
    assert uihost.norm("Save As…") == "save as"  # trailing ellipsis (punctuation) collapses to a word+space
    assert uihost.norm("Hello, World!") == "hello world"
    assert uihost.norm("a...b") == "a b"        # each punctuation char becomes a space, then collapses
    assert uihost.norm("Hi!!!   there") == "hi there"
    assert uihost.norm("Straße") == "strasse"  # casefold, not lower


def test_norm_handles_empty_and_none() -> None:
    assert uihost.norm("") == ""
    assert uihost.norm(None) == ""


# ---- score() ladder ------------------------------------------------------------------------------------

def test_score_ladder_exact_prefix_contains_none() -> None:
    assert uihost.score("Install", "_Install_") == 3          # both norm to "install"
    assert uihost.score("ins", "Install") == 2                # have.startswith(wanted)
    assert uihost.score("stall", "Install") == 1              # wanted in have
    assert uihost.score("nope", "Install") == 0               # no relationship


def test_score_empty_side_is_zero() -> None:
    assert uihost.score("", "Install") == 0
    assert uihost.score("Install", "") == 0
    assert uihost.score("", "") == 0


def test_score_normalizes_both_sides() -> None:
    assert uihost.score("hello, world!", "Hello World") == 3
    assert uihost.score("install", "install extra") == 2      # startswith wins over contains
    assert uihost.score("install extra", "install") == 0      # longer wanted not inside shorter have


# ---- find_app() ----------------------------------------------------------------------------------------

def test_find_app_matches_name_then_window_title(host) -> None:
    app = stub(name="spaced-update.py", children=[stub(name="Spaced Update")])
    host([app])
    assert uihost.find_app(object(), "Spaced Update") is app
    assert uihost.find_app(object(), "spaced update.py") is app


def test_find_app_prefers_higher_score_app(host) -> None:
    weak = stub(name="Update Notes", children=[])             # scores 1 (contains)
    strong = stub(name="Update", children=[])                 # scores 3 (exact)
    host([weak, strong])
    assert uihost.find_app(object(), "Update") is strong


def test_find_app_first_best_on_ties(host) -> None:
    first = stub(name="Editor", children=[])
    second = stub(name="Editor", children=[])
    host([first, second])
    assert uihost.find_app(object(), "Editor") is first


def test_find_app_none_when_nothing_matches(host) -> None:
    host([stub(name="Firefox", children=[])])
    assert uihost.find_app(object(), "Calculator") is None


def test_find_app_ignores_nameless_apps(host) -> None:
    host([stub(name="", children=[stub(name="Wanted")])])
    assert uihost.find_app(object(), "Wanted") is None


# ---- walk() --------------------------------------------------------------------------------------------

def test_walk_is_breadth_first() -> None:
    deep = stub(name="deep", children=[stub(name="deepest")])
    w2 = stub(name="w2", children=[deep])
    w1 = stub(name="w1", children=[])
    app = stub(name="app", children=[w1, w2])
    assert [n.name for n in uihost.walk(app)] == ["app", "w1", "w2", "deep", "deepest"]


def test_walk_caps_at_max_nodes(monkeypatch) -> None:
    monkeypatch.setattr(uihost, "MAX_NODES", 2)
    app = stub(name="app", children=[stub(name="w1", children=[stub(name="b1")]), stub(name="w2")])
    assert [n.name for n in uihost.walk(app)] == ["app", "w1"]


# ---- find_item() ---------------------------------------------------------------------------------------

def test_find_item_requires_role_and_showing() -> None:
    label = stub(name="Install", role="label")                # wrong role for PRESSABLE
    hidden = stub(name="Install", role="push button", showing=False)
    button = stub(name="Install", role="push button")
    app = stub(name="app", children=[label, hidden, button])
    assert uihost.find_item(app, "Install") == (button, button.describe())


def test_find_item_best_score_wins() -> None:
    near = stub(name="Install", role="push button")           # score 3
    far = stub(name="Installer", role="push button")          # score 2 (contains-ish startswith)
    app = stub(name="app", children=[far, near])
    node, info = uihost.find_item(app, "Install")
    assert node is near and info["name"] == "Install"


def test_find_item_short_circuits_on_score3_enabled() -> None:
    log: list[str] = []
    hit = stub(name="Install", role="push button", enabled=True, describe_log=log)
    later = stub(name="Install", role="push button", enabled=True, describe_log=log)
    app = stub(name="app", children=[hit, later])
    node, _ = uihost.find_item(app, "Install")
    assert node is hit
    assert log == ["Install"]                                # the second candidate was never described


# ---- main() JSON envelopes -----------------------------------------------------------------------------

def test_main_empty_argv() -> None:
    assert uihost.main([]) == {"ok": False, "error": "no command"}


def test_main_unknown_command(host) -> None:
    host([stub(name="MyApp")])
    assert uihost.main(["frobnicate", "MyApp"]) == {"ok": False, "error": "unknown command"}


def test_main_missing_app_argument() -> None:
    assert uihost.main(["list"]) == {"ok": False, "error": "which program?"}


def test_main_app_not_found(host) -> None:
    host([stub(name="Firefox")])
    assert uihost.main(["list", "Calculator"]) == {"ok": False, "error": "program not found"}


def test_main_apps_lists_names_and_windows(host) -> None:
    app = stub(name="spaced-update.py", children=[stub(name="Spaced Update"), stub(name="")])
    host([app])
    assert uihost.main(["apps"]) == {"ok": True, "apps": [{"name": "spaced-update.py", "windows": ["Spaced Update"]}]}


def test_main_list_defaults_to_pressable_roles(host) -> None:
    button = stub(name="Install", role="push button")
    label = stub(name="Status", role="label")
    app = stub(name="MyApp", children=[button, label])
    host([app])
    result = uihost.main(["list", "MyApp"])
    assert result["ok"] and result["app"] == "MyApp"
    assert result["items"] == [button.describe()]


def test_main_list_custom_roles(host) -> None:
    button = stub(name="Install", role="push button")
    label = stub(name="Status", role="label")
    app = stub(name="MyApp", children=[button, label])
    host([app])
    result = uihost.main(["list", "MyApp", "label"])
    assert result["items"] == [label.describe()]


def test_main_text_walks_textual_showing_deduped_in_order(host) -> None:
    a = stub(name="First", role="label")
    b = stub(name="Second", role="heading")
    dup = stub(name="First", role="label")
    hidden = stub(name="Hidden", role="label", showing=False)
    button = stub(name="Button", role="push button")
    app = stub(name="MyApp", children=[a, b, dup, hidden, button])
    host([app])
    assert uihost.main(["text", "MyApp"]) == {"ok": True, "app": "MyApp", "text": ["First", "Second"]}


def test_main_press_without_label(host) -> None:
    host([stub(name="MyApp")])
    assert uihost.main(["press", "MyApp"]) == {"ok": False, "error": "which button?"}


def test_main_press_disabled_refuses_with_item(host) -> None:
    button = stub(name="Install", role="push button", enabled=False)
    app = stub(name="MyApp", children=[button])
    host([app])
    assert uihost.main(["press", "MyApp", "Install"]) == {
        "ok": False, "app": "MyApp", "error": "disabled", "item": button.describe()}


def test_main_press_enabled_returns_pressed(host) -> None:
    button = stub(name="Install", role="push button", enabled=True, press_result=True)
    app = stub(name="MyApp", children=[button])
    host([app])
    assert uihost.main(["press", "MyApp", "Install"]) == {"ok": True, "app": "MyApp", "pressed": button.describe()}


def test_main_press_propagates_false_from_node_press(host) -> None:
    button = stub(name="Install", role="push button", enabled=True, press_result=False)
    app = stub(name="MyApp", children=[button])
    host([app])
    assert uihost.main(["press", "MyApp", "Install"]) == {"ok": False, "app": "MyApp", "pressed": button.describe()}


def test_main_press_respects_custom_role(host) -> None:
    button = stub(name="Install", role="push button", enabled=True)
    label = stub(name="Install", role="label", enabled=False)
    app = stub(name="MyApp", children=[label, button])
    host([app])
    # role "label" restricts the search to labels, so the enabled button is ignored and the
    # disabled label is found (and refused because it is not enabled).
    assert uihost.main(["press", "MyApp", "Install", "label"]) == {
        "ok": False, "app": "MyApp", "error": "disabled", "item": label.describe()}


def test_main_wait_without_label(host) -> None:
    host([stub(name="MyApp")])
    assert uihost.main(["wait", "MyApp"]) == {"ok": False, "error": "which button?"}


def test_main_wait_returns_found_info(host) -> None:
    label = stub(name="Ready", role="label")
    app = stub(name="MyApp", children=[label])
    host([app])
    assert uihost.main(["wait", "MyApp", "Ready", "5"]) == {"ok": True, "app": "MyApp", "found": label.describe()}
