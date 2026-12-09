"""The morning briefing: the day, the weather, what is due, the bills, the arriving
orders and the important mail — each part optional."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta

from voxa.agent.expenses import period_start, spoken_budget, spoken_total, total
from voxa.agent.mailread import spoken_important
from voxa.agent.orders import spoken_arriving


def parse_weather(json_text: str, fahrenheit: bool = True) -> str:
    """One sentence from wttr.in's ``format=j1`` answer; "" on anything unexpected."""
    try:
        data = json.loads(json_text)
        now = data["current_condition"][0]
        today = data["weather"][0]
        place = data["nearest_area"][0]["areaName"][0]["value"]
        unit = "F" if fahrenheit else "C"
        sky = now["weatherDesc"][0]["value"].strip().lower()
        return (
            f"In {place} it is {sky} and {now['temp_' + unit]} degrees, "
            f"with a high of {today['maxtemp' + unit]} and a low of {today['mintemp' + unit]}."
        )
    except (ValueError, KeyError, IndexError, TypeError):
        return ""


def uses_fahrenheit(json_text: str) -> bool:
    """Fahrenheit for the United States, Celsius elsewhere."""
    try:
        country = json.loads(json_text)["nearest_area"][0]["country"][0]["value"]
    except (ValueError, KeyError, IndexError, TypeError):
        return True
    return "united states" in country.lower()


def reminders_today(reminders, now: datetime) -> str:
    """"You have 2 reminders today: call Bob at 3:00 PM, and …"; "" when there are none."""
    due = sorted((r for r in reminders if r.due.date() == now.date() and r.due >= now), key=lambda r: r.due)
    if not due:
        return ""
    parts = [f"{r.text} at {r.due.strftime('%-I:%M %p')}" for r in due[:3]]
    listed = ", and ".join(parts) if len(parts) > 1 else parts[0]
    more = f", and {len(due) - 3} more" if len(due) > 3 else ""
    noun = "reminder" if len(due) == 1 else "reminders"
    return f"You have {len(due)} {noun} today: {listed}{more}."


def money_line(items, budgets, today: date) -> str:
    """"You have spent 12 dollars and 50 cents this month."; "" when nothing was spent this month.

    A set budget that is actually over adds its own sentence; a budget still within reach adds nothing.
    """
    start, _words = period_start("", today)
    if not total(items, start):
        return ""
    line = spoken_total(items, today, "", None)
    for category, budget in budgets.items():
        if total(items, start, category) > budget:
            line = f"{line} {spoken_budget(items, budgets, today, category)}"
    return line


def _due_on(rows, day: date) -> list[dict[str, str]]:
    """The order rows whose expected date is exactly ``day``; unparseable dates are skipped."""
    due = []
    for row in rows:
        try:
            expected = date.fromisoformat(row.get("expected date", ""))
        except ValueError:
            continue
        if expected == day:
            due.append(row)
    return due


def arriving_line(rows, today: date) -> str:
    """"One order is due today: …" plus tomorrow's; "" when nothing is due today or tomorrow."""
    parts = []
    for when, day in (("today", today), ("tomorrow", today + timedelta(days=1))):
        due = _due_on(rows, day)
        if due:
            parts.append(spoken_arriving(due, when, today))
    return " ".join(parts)


def mail_line(messages) -> str:
    """"The important ones are …"; "" when no unread message stands out."""
    if not messages:
        return ""
    return spoken_important(messages)


def compose(
    greeting: str,
    date_sentence: str,
    weather: str,
    reminders: str,
    calendar: str = "",
    money: str = "",
    arriving: str = "",
    mail: str = "",
) -> str:
    parts = [greeting, date_sentence, weather, reminders or "Nothing is on your reminder list today.", calendar, money, arriving, mail]
    return " ".join(part.strip() for part in parts if part and part.strip())


def greeting_for(hour: int) -> str:
    if hour < 12:
        return "Good morning."
    return "Good afternoon." if hour < 18 else "Good evening."
