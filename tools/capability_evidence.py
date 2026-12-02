#!/usr/bin/env python3
"""Sum up what has actually worked on a real desktop, from Voxa's own action log.

Each log line is one turn as JSON (time, heard, route, tool, args, ok, timings...).
This reads ONLY the paths given on the command line and reports, per tool (and,
for the 'model' and 'search' routes where no tool ran, per route), how many times
it was used, how many of those came back ok=true, the first and last date it was
seen, and the median act_ms timing.

It prints only counts, dates and medians: never any spoken text, arguments or
detail, so the table can be pasted into a public document without leaking what
was said.

    python3 tools/capability_evidence.py LOG [LOG ...]
"""

import json
import statistics
import sys
from collections import defaultdict

ROUTES_WITHOUT_TOOLS = ("model", "search")


def load(paths):
    recs = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    recs.append(json.loads(line))
                except ValueError:
                    continue
    return recs


def group(recs):
    groups = defaultdict(list)
    for rec in recs:
        tool = (rec.get("tool") or "").strip()
        route = (rec.get("route") or "").strip()
        if tool:
            groups[tool].append(rec)
        elif route in ROUTES_WITHOUT_TOOLS:
            groups["route:" + route].append(rec)
    return groups


def median_act_ms(recs):
    values = []
    for rec in recs:
        timing = rec.get("timings") or {}
        value = timing.get("act_ms")
        if isinstance(value, (int, float)):
            values.append(value)
    return round(statistics.median(values)) if values else None


def day(rec):
    stamp = rec.get("time") or ""
    return stamp[:10]


def rows(groups):
    out = []
    for key in sorted(groups):
        recs = sorted(groups[key], key=lambda r: r.get("time") or "")
        ok_true = sum(1 for r in recs if r.get("ok") is True)
        ok_false = sum(1 for r in recs if r.get("ok") is False)
        last_ok = max((r.get("time") or "" for r in recs if r.get("ok") is True), default=None)
        last_fail = max((r.get("time") or "" for r in recs if r.get("ok") is False), default=None)
        failed_after_ok = bool(last_fail and last_ok and last_fail >= last_ok)
        out.append(
            {
                "key": key,
                "uses": len(recs),
                "ok": ok_true,
                "fail": ok_false,
                "first": day(recs[0]) if recs else "",
                "last": day(recs[-1]) if recs else "",
                "median_act_ms": median_act_ms(recs),
                "failed_after_ok": failed_after_ok,
            }
        )
    return out


def main(argv):
    paths = argv[1:]
    if not paths:
        print("usage: capability_evidence.py LOG [LOG ...]", file=sys.stderr)
        return 2

    groups = group(load(paths))
    header = (
        f"{'capability/tool':<22} {'uses':>4} {'ok':>4} {'fail':>4} "
        f"{'first seen':>10} {'last seen':>10} {'med act_ms':>10}  ok>=1 & clean"
    )
    print(header)
    print("-" * len(header))
    for row in rows(groups):
        clean = "yes" if (row["ok"] >= 1 and not row["failed_after_ok"]) else "no"
        med = "" if row["median_act_ms"] is None else str(row["median_act_ms"])
        print(
            f"{row['key']:<22} {row['uses']:>4} {row['ok']:>4} {row['fail']:>4} "
            f"{row['first']:>10} {row['last']:>10} {med:>10}  {clean}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
