from voxa.agent.intents import ToolCall, route
from voxa.agent.policy import RiskLevel
from voxa.agent.tools import default_registry


def test_spoken_clean_verbs_route_to_mail_clean():
    for phrase in (
        "clean up my inbox",
        "clean out my inbox",
        "clean my inbox",
        "clean up the inbox",
        "unsubscribe from my newsletters",
        "unsubscribe my newsletters",
        "archive my newsletters",
    ):
        assert route(phrase) == ToolCall("mail_clean", {}), f"{phrase!r}"


def test_mail_and_cleanup_routing_unchanged():
    keeps = [
        ("clean up my email", ToolCall("cleanup_text", {"scope": "document"})),
        ("clean up this selection", ToolCall("cleanup_text", {})),
        ("fix the paragraph", ToolCall("cleanup_text", {})),
        ("clean this up", ToolCall("cleanup_text", {})),
        ("clean it up", ToolCall("cleanup_text", {})),
        ("read me the email from Sam", ToolCall("mail_read", {"who": "Sam"})),
        ("how many unread emails", ToolCall("mail_summary", {})),
        ("open gmail", ToolCall("open_site", {"name": "gmail"})),
    ]
    for phrase, expected in keeps:
        assert route(phrase) == expected, f"{phrase!r}"


def test_mail_clean_is_registered_reversible():
    tool = default_registry().get("mail_clean")
    assert tool.risk == RiskLevel.REVERSIBLE