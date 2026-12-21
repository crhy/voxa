import json
from unittest.mock import Mock

from voxa import report_issue


def test_public_report_excludes_free_text_and_requires_opt_in_for_speech():
    action = {"heard": "private words", "speech": "private reply", "args": {"query": "secret"},
              "detail": "secret", "route": "search", "ms": 854}
    files = {"report.txt": b"problem", "system.json": b"{}", "performance.json": b"{}",
             "logs/barge.log": b"secret", "logs/actions.jsonl": json.dumps(action).encode()}
    body = report_issue.public_body("VXR-TEST", files, False)
    assert "private" not in body and "secret" not in body
    assert "search" in body and "854" in body
    body = report_issue.public_body("VXR-TEST", files, True)
    assert "private words" in body and "private reply" in body and "secret" not in body
    files["report.txt"] = ("😀" * 50000).encode()
    body = report_issue.public_body("VXR-TEST", files, False)
    assert len(body.encode()) <= 60000 and "trimmed" in body


def test_public_issue_uses_only_voxa_website(monkeypatch):
    monkeypatch.setattr(report_issue.simulation, "actions_simulated", lambda: False)
    factory = Mock()
    monkeypatch.setattr(report_issue.http.client, "HTTPSConnection", factory)
    connection = factory.return_value
    response = connection.getresponse.return_value
    response.status = 201
    url = "https://github.com/crhy/voxa/issues/42"
    response.read.return_value = json.dumps({"url": url}).encode()
    result = report_issue.create_issue("VXR-1234-56", "reviewed data")
    assert result["success"] and result["url"] == url
    factory.assert_called_once_with("voxaai.me", timeout=30)
    assert connection.request.call_args.args == ("POST", "/api/reports")
    assert json.loads(connection.request.call_args.kwargs["body"]) == {"code": "VXR-1234-56", "body": "reviewed data"}
    connection.close.assert_called_once()
    for status in (200, 302, 404, 429, 502, 503):
        response.status = status
        assert not report_issue.create_issue("VXR-1234-56", "text")["success"]
    response.status = 201
    response.read.return_value = b'{"url":"https://example.com/issues/42"}'
    assert not report_issue.create_issue("VXR-1234-56", "text")["success"]
    connection.request.side_effect = TimeoutError
    assert "before retrying" in report_issue.create_issue("VXR-1234-56", "text")["message"]
    factory.reset_mock()
    monkeypatch.setattr(report_issue.simulation, "actions_simulated", lambda: True)
    assert not report_issue.create_issue("VXR-1234-56", "text")["success"]
    factory.assert_not_called()
