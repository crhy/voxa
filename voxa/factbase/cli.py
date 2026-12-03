"""factbase CLI: ingest / ask / list / forget / export."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .db import FactDB
from .ingest import Ingester, default_dirs
from .query import ask, export_jsonl, forget, list_facts
from .schema import Schema


def main(argv: list[str] | None = None) -> int:
    dirs = default_dirs()
    ap = argparse.ArgumentParser(
        prog="factbase",
        description="Offline fact memory for a small model (facts live in "
                    "the DB, never in the weights).")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--db", default=str(dirs["db"]), help="facts.db path")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="extract facts from ~/factbase/inbox/*")
    p.add_argument("--inbox", default=str(dirs["inbox"]))
    p.add_argument("--done", default=str(dirs["done"]))
    p.add_argument("--llm", action="store_true",
                   help="also use the Ollama annotator for leftovers")
    p.add_argument("--llm-model", default="qwen3.5-0.8b-q4km")
    p.add_argument("--keep", action="store_true",
                   help="do not move processed files to done/")

    p = sub.add_parser("ask", help="look up a stored fact")
    p.add_argument("question", nargs="+")

    p = sub.add_parser("list", help="list facts, whole entity optional")
    p.add_argument("entity", nargs="?")

    p = sub.add_parser("forget", help="delete a fact id, or entity [+ relation]")
    p.add_argument("target")
    p.add_argument("relation", nargs="?")

    p = sub.add_parser("export", help="write all facts as JSONL")
    p.add_argument("dest", nargs="?", default="facts.jsonl")

    args = ap.parse_args(argv)
    db = FactDB(args.db)
    try:
        return _run(args, db, dirs)
    finally:
        db.close()


def _run(args, db: FactDB, dirs) -> int:
    schema = Schema()
    if args.cmd == "ingest":
        inbox, done = Path(args.inbox), Path(args.done)
        files = Ingester.inbox_files(inbox)
        if not files:
            print(f"nothing to ingest in {inbox}")
            return 0
        use_llm = args.llm
        ing = Ingester(db, schema, use_llm=use_llm, llm_model=args.llm_model)
        total_conflicts = 0
        for f in files:
            log = ing.ingest_file(f)
            print(f"ingested {f.name}: {len(log)} contradiction(s)")
            for c in log:
                print("  " + str(c))
            total_conflicts += len(log)
            if not args.keep:
                ing.move_done(f, done)
        print(f"done: {len(files)} file(s), {total_conflicts} contradiction(s)")
        return 0
    if args.cmd == "ask":
        ans = ask(db, schema, " ".join(args.question))
        if ans is None:
            print("no stored fact matches.")
            return 1
        for r in ans.rows:
            print(f"{r['entity']} {r['relation']} = {r['value']}   "
                  f"[{r['source']}:{r['line']} conf {r['confidence']}]")
        return 0
    if args.cmd == "list":
        rows = list_facts(db, args.entity)
        if not rows:
            print("no facts.")
            return 0
        for r in rows:
            print(f"{r['id']:>4}  {r['entity']}  {r['relation']:<12}"
                  f" {r['value']}")
        return 0
    if args.cmd == "forget":
        n = forget(db, args.target, args.relation)
        print(f"deleted {n} fact(s); old rows kept in history table")
        return 0
    if args.cmd == "export":
        n = export_jsonl(db, Path(args.dest))
        print(f"wrote {n} facts to {args.dest}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
