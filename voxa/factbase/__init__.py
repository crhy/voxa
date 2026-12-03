"""factbase: an offline personal fact memory (LMLM-style, CPU + Ollama).

Vendored for task vd03b from crhy/spaced-0.8b, package `factbase` at commit
4ae4c1440306ee9ef0feef9cdbd437f48ebf5a6d (the last commit touching it on main;
merged in 7eb37db). Pure stdlib, so Voxa can ship and import it unchanged.

Two things were added here rather than upstream, and a future re-vendor must keep
them (they are marked in the files that carry them):

* the `notes` table (voxa/factbase/db.py, ingest.py): a line of rhY's own
  fact-base text that the rule extractor cannot turn into a fact row is stored
  verbatim as a note instead of being dropped;
* `fact_context` accepts a sequence of db paths, so Voxa can read the user's own
  ~/factbase/facts.db before the database the release ships.
"""

__version__ = "0.1"
