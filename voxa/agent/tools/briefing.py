from __future__ import annotations

import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime

from voxa.agent import briefing, expenses, mailread, orders
from voxa.agent.calendar_local import entries, on_day, spoken_day
from voxa.agent.dates import spoken_upcoming, upcoming
from voxa.agent.policy import RiskLevel
from voxa.agent.registry import Tool
from voxa.agent.reminders import ReminderStore
from voxa.agent.result import ToolResult
from voxa.agent.tools import system
from voxa.agent.tools.calendar_local import _read
from voxa.agent.tools.dates import _read as _dates_read
from voxa.agent.tools.expenses import _read as _expenses_read
from voxa.agent.tools.mailread import _configured, _settings
from voxa.agent.tools.orders import _read as _orders_read

get_location: Callable[[], str] | None = None   # set by the window: the saved place, or "" to detect it
offline: bool = False   # set by the window: True while Voxa is in OFFLINE mode, so the mail part never connects


def _fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Voxa"})
    with urllib.request.urlopen(request, timeout=6) as response:  # noqa: S310 - fixed https address
        return response.read().decode("utf-8", "replace")


def daily_briefing(args: dict[str, str], now: datetime | None = None, fetch=None) -> ToolResult:
    now = now or datetime.now()
    date_sentence = ""
    try:
        told = system.tell_date({})
        date_sentence = told.speech if told.ok else ""
    except Exception:  # noqa: BLE001 - every part of the briefing is optional
        pass
    weather = ""
    try:
        place = get_location() if get_location is not None else ""
        text = (fetch or _fetch)(f"https://wttr.in/{urllib.parse.quote(place or '')}?format=j1")
        weather = briefing.parse_weather(text, briefing.uses_fahrenheit(text))
    except Exception:  # noqa: BLE001 - no network: leave the weather out
        pass
    reminders = ""
    try:
        reminders = briefing.reminders_today(ReminderStore().upcoming(), now)
    except Exception:  # noqa: BLE001
        pass
    calendar = ""
    try:
        items = entries(_read())
        if on_day(items, now.date()):
            calendar = spoken_day(items, now.date(), now.date())
    except Exception:  # noqa: BLE001 - calendar is optional
        pass
    dates = ""
    try:
        if upcoming(_dates_read(), now.date(), 2):
            dates = spoken_upcoming(_dates_read(), now.date(), days=2)
    except Exception:  # noqa: BLE001 - dates are optional
        pass
    money = ""
    try:
        ledger = _expenses_read()
        money = briefing.money_line(expenses.entries(ledger), expenses.budgets(ledger), now.date())
    except Exception:  # noqa: BLE001 - the bills part is optional
        pass
    arriving = ""
    try:
        arriving = briefing.arriving_line(orders.parse(_orders_read()), now.date())
    except Exception:  # noqa: BLE001 - the deliveries part is optional
        pass
    mail = ""
    try:
        if not offline:
            settings = _settings()
            if _configured(settings):
                client = mailread.connect(settings)
                if client is not None:
                    try:
                        inbox = mailread.unread(client)
                        if inbox is not None:
                            mail = briefing.mail_line(mailread.important(inbox.messages, settings.contacts))
                    finally:
                        mailread.close(client)
    except Exception:  # noqa: BLE001 - a slow or failed account leaves the mail part out
        pass
    text = briefing.compose(briefing.greeting_for(now.hour), date_sentence, weather, reminders, calendar, money, arriving, mail)
    if dates:
        text = f"{text} {dates}".strip()
    return ToolResult.success(text)


def briefing_tools() -> list[Tool]:
    return [
        Tool(name="daily_briefing", description="Speak a short briefing: date, weather, today's reminders, today's calendar, this month's bills, what is arriving today and tomorrow, and the important mail.",
             parameters={}, risk=RiskLevel.READ_ONLY, handler=daily_briefing),
    ]
