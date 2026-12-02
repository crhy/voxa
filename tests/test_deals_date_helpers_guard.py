"""Never-tested deal date/site helpers in voxa/agent/deals.py.

tests/test_deals.py already pins build_url/describe/parse_request/detect_location.
This file guards the six date/site helpers those tests never touch: find_date,
_resolve_day, _slash, _dash, _spoken_site and _month_day. deals.py is pure stdlib
(json/re/time/urllib/dataclass/datetime) and imports offline, so this is a plain
offline guard of what the code measures at this tip. Not a hearing module.

Observed behaviour is the contract: probes are re-run at this tip and pinned
as-is, including the known Feb-29 leap-year bug in _resolve_day.
"""

from __future__ import annotations

import unittest
from datetime import date

from voxa.agent import deals

# today == Monday 2026-11-30 across these probes.
MON = date(2026, 11, 30)


class TestFindDate(unittest.TestCase):
    def test_month_day_explicit(self):
        # plain "<month> <day>", input with the match removed -> ""
        self.assertEqual(deals.find_date("dec 25", MON), (date(2026, 12, 25), ""))

    def test_month_day_with_preposition_removed(self):
        # "on|for|come|..." phrase matches the md-with-prep pattern, so the
        # leading preposition is stripped too: rest collapses whitespace runs.
        self.assertEqual(deals.find_date("leave on dec 25 ok", MON),
                         (date(2026, 12, 25), "leave ok"))

    def test_month_day_fly_phrase(self):
        # "on december 25" is removed together with its "on"; the fly text stays.
        self.assertEqual(deals.find_date("fly to paris on december 25", MON),
                         (date(2026, 12, 25), "fly to paris"))

    def test_month_only_is_the_tenth(self):
        # month-only resolves to the 10th of that month this year.
        self.assertEqual(deals.find_date("in december", MON),
                         (date(2026, 12, 10), ""))

    def test_month_only_rollover_next_year(self):
        # January 10 2026 is before today, so it rolls forward to 2027.
        self.assertEqual(deals.find_date("in january", MON),
                         (date(2027, 1, 10), ""))

    def test_weekday_next_weekday(self):
        # "next friday": first Friday strictly after Mon 2026-11-30.
        self.assertEqual(deals.find_date("next friday", MON),
                         (date(2026, 12, 4), ""))

    def test_weekday_strictly_after_today(self):
        # when today is already that weekday, next <weekday> skips to the 7th out.
        fri = date(2026, 12, 4)
        self.assertEqual(deals.find_date("next friday", fri),
                         (date(2026, 12, 11), ""))

    def test_bare_weekday_not_matched(self):
        # the weekday pattern only fires for "next <weekday>"; a bare day name
        # is left as an unknown passthrough.
        self.assertEqual(deals.find_date("friday", MON), (None, "friday"))

    def test_tomorrow(self):
        self.assertEqual(deals.find_date("tomorrow", MON), (date(2026, 12, 1), ""))

    def test_tomorrow_rest_stripped(self):
        self.assertEqual(deals.find_date("fly tomorrow please", MON),
                         (date(2026, 12, 1), "fly please"))

    def test_week_is_seven_days(self):
        self.assertEqual(deals.find_date("next week", MON), (date(2026, 12, 7), ""))

    def test_month_is_thirty_days(self):
        self.assertEqual(deals.find_date("next month", MON), (date(2026, 12, 30), ""))

    def test_rest_collapses_and_strips_runs(self):
        # whitespace runs of 2+ collapse to one space, leading/trailing stripped.
        self.assertEqual(deals.find_date("a  b  december 25  c", MON),
                         (date(2026, 12, 25), "a b c"))

    def test_unknown_passthrough(self):
        self.assertEqual(deals.find_date("nope", MON), (None, "nope"))

    def test_iso_passthrough(self):
        # there is no ISO-date pattern, so an ISO string is passed through.
        self.assertEqual(deals.find_date("2012-12-21", MON), (None, "2012-12-21"))


class TestResolveDay(unittest.TestCase):
    def test_year_rollover_loop(self):
        # found is before today -> bump year until it lands on/after today.
        self.assertEqual(deals._resolve_day(date(2026, 1, 5), date(2026, 11, 30)),
                         date(2027, 1, 5))

    def test_multiple_year_bumps(self):
        self.assertEqual(deals._resolve_day(date(2026, 1, 5), date(2027, 3, 1)),
                         date(2028, 1, 5))

    def test_one_day_before_bumps_once(self):
        self.assertEqual(deals._resolve_day(date(2026, 11, 29), date(2026, 11, 30)),
                         date(2027, 11, 29))

    def test_on_or_after_today_unchanged(self):
        self.assertEqual(deals._resolve_day(date(2026, 12, 25), MON),
                         date(2026, 12, 25))
        self.assertEqual(deals._resolve_day(date(2026, 11, 30), MON),
                         date(2026, 11, 30))

    def test_month_day_after_rollover_via_find_date(self):
        # the year-rollover path reached through find_date's month-day branch.
        self.assertEqual(deals.find_date("jan 5", MON), (date(2027, 1, 5), ""))

    def test_feb29_leap_rollover_raises(self):
        # KNOWN BUG (pinned as-is): found == Feb 29 of a leap year replaces
        # year+1 into a non-leap year that has no Feb 29 -> ValueError.
        with self.assertRaises(ValueError):
            deals._resolve_day(date(2024, 2, 29), date(2026, 11, 30))


class TestFormatHelpers(unittest.TestCase):
    def test_slash_pads_month_and_day(self):
        self.assertEqual(deals._slash(date(2026, 1, 5)), "01/05/2026")
        self.assertEqual(deals._slash(date(2026, 12, 31)), "12/31/2026")

    def test_dash_iso_pads_all(self):
        self.assertEqual(deals._dash(date(2026, 1, 5)), "2026-01-05")
        self.assertEqual(deals._dash(date(2026, 12, 31)), "2026-12-31")

    def test_month_day_name_no_day_pad(self):
        self.assertEqual(deals._month_day(date(2026, 1, 5)), "January 5")
        self.assertEqual(deals._month_day(date(2026, 11, 30)), "November 30")
        self.assertEqual(deals._month_day(date(2026, 1, 1)), "January 1")
        self.assertEqual(deals._month_day(date(2026, 12, 31)), "December 31")


class TestSpokenSite(unittest.TestCase):
    @staticmethod
    def _req(site: str) -> deals.DealRequest:
        return deals.DealRequest(kind="flight", what="paris", site=site)

    def test_expedia_rule_wins(self):
        # used == "Expedia" -> "Expedia" regardless of req.site.
        self.assertEqual(deals._spoken_site(self._req(""), "Expedia"), "Expedia")
        self.assertEqual(deals._spoken_site(self._req("amazon"), "Expedia"),
                         "Expedia")

    def test_each_site_name(self):
        self.assertEqual(deals._spoken_site(self._req("kayak"), "cars.com"), "Kayak")
        self.assertEqual(deals._spoken_site(self._req("google"), "cars.com"), "Google")
        self.assertEqual(deals._spoken_site(self._req("amazon"), "cars.com"), "Amazon")
        self.assertEqual(deals._spoken_site(self._req("ebay"), "cars.com"), "eBay")

    def test_fallthrough_verbatim(self):
        # req.site not in the known set and used != "Expedia" -> used verbatim.
        self.assertEqual(deals._spoken_site(self._req("booking"), "cars.com"),
                         "cars.com")
        self.assertEqual(deals._spoken_site(self._req(""), "Google Shopping"),
                         "Google Shopping")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
