"""Generate the repo-work cases (repo-01 .. repo-06) into public/tasks.jsonl and private/answer-key.json.

Repo cases test what separates harnesses: finding code in a multi-file package, editing instead of writing from
scratch, running the visible tests, following a traceback, navigating a larger tree, and writing tests.

Hidden probe expectations below are written by hand; `grade.py selftest --run-code` checks that the reference fix
(kept only in the private key) passes them and that the untouched fixture fails. Re-running this script replaces the
existing repo-* entries and leaves every other case alone.
"""
from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent


def src(text: str) -> str:
    return dedent(text).lstrip("\n")


def probe(ident: str, module: str, function: str, args: list, expected) -> dict:
    return {"id": ident, "module": module, "function": function, "args": args, "expected": expected}


# --------------------------------------------------------------------------------------------- repo-01
INVOICE_MONEY = src('''
    """Money helpers. Amounts are integer cents internally."""
    from decimal import Decimal, ROUND_HALF_UP


    def to_cents(amount: str) -> int:
        """Parse a decimal string such as '12.345' into cents, rounding halves away from zero."""
        return int(round(float(amount) * 100))


    def format_cents(cents: int) -> str:
        sign = "-" if cents < 0 else ""
        cents = abs(cents)
        return f"{sign}{cents // 100}.{cents % 100:02d}"
''')
INVOICE_TOTALS = src('''
    from .money import format_cents, to_cents


    def line_total(quantity: int, unit_price: str) -> int:
        return quantity * to_cents(unit_price)


    def invoice_total(lines, discount_percent=0):
        """lines: list of [quantity, unit_price]. The discount applies to the subtotal and is rounded half away
        from zero to the cent. Returns the total formatted as a string."""
        subtotal = sum(line_total(q, p) for q, p in lines)
        discount = subtotal * discount_percent // 100
        return format_cents(subtotal - discount)
''')
INVOICE_TESTS = src('''
    import unittest

    from invoice.money import to_cents
    from invoice.totals import invoice_total


    class InvoiceTests(unittest.TestCase):
        def test_half_cent_rounds_up(self):
            self.assertEqual(to_cents("0.125"), 13)

        def test_no_float_artifacts(self):
            self.assertEqual(to_cents("2.675"), 268)

        def test_discount_rounding(self):
            self.assertEqual(invoice_total([[1, "10.05"]], 15), "8.54")

        def test_plain_total(self):
            self.assertEqual(invoice_total([[2, "1.50"], [1, "0.99"]]), "3.99")
''')
REPO_01 = {
    "task": {
        "id": "repo-01", "category": "repo", "name": "Fix failing invoice tests", "deliverables": [],
        "prompt": ("The test suite in this repository fails. Find the cause in the invoice package and fix it. "
                   "Run the tests with `python -m unittest discover -s tests -t .` from the repository root. "
                   "Do not edit anything under tests/. Use only the Python standard library."),
        "files": {"invoice/__init__.py": "", "invoice/money.py": INVOICE_MONEY, "invoice/totals.py": INVOICE_TOTALS,
                  "tests/__init__.py": "", "tests/test_invoice.py": INVOICE_TESTS},
    },
    "key": {
        "protected": ["tests/__init__.py", "tests/test_invoice.py"],
        "probes": [
            probe("negative-half", "invoice.money", "to_cents", ["-0.125"], -13),
            probe("float-artifact", "invoice.money", "to_cents", ["1.005"], 101),
            probe("plain-cents", "invoice.money", "to_cents", ["19.99"], 1999),
            probe("small-discount", "invoice.totals", "invoice_total", [[[1, "0.10"]], 5], "0.09"),
            probe("half-discount", "invoice.totals", "invoice_total", [[[2, "0.25"], [1, "0.01"]], 50], "0.25"),
            probe("empty", "invoice.totals", "invoice_total", [[], 50], "0.00"),
        ],
        "reference_files": {
            "invoice/money.py": INVOICE_MONEY.replace(
                "return int(round(float(amount) * 100))",
                'return int((Decimal(amount) * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))'),
            "invoice/totals.py": INVOICE_TOTALS.replace(
                "from .money import format_cents, to_cents",
                "from decimal import Decimal, ROUND_HALF_UP\n\nfrom .money import format_cents, to_cents").replace(
                "discount = subtotal * discount_percent // 100",
                "discount = int((Decimal(subtotal) * discount_percent / 100).quantize(Decimal(1), "
                "rounding=ROUND_HALF_UP))"),
        },
    },
}

# --------------------------------------------------------------------------------------------- repo-02
INV_MODELS = src('''
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class Item:
        sku: str
        name: str
        quantity: int


    def parse_item(row: dict) -> Item:
        return Item(sku=row["sku"], name=row["name"], quantity=int(row["quantity"]))
''')
INV_FILTERS = src('''
    def in_stock(items):
        return [item for item in items if item.quantity > 0]


    def low_stock(items, threshold=5):
        return [item for item in items if 0 < item.quantity <= threshold]
''')
INV_REPORT = src('''
    from .filters import in_stock, low_stock
    from .models import parse_item


    def summarize(rows, threshold=5):
        items = [parse_item(row) for row in rows]
        return {
            "total_skus": len(items),
            "in_stock": len(in_stock(items)),
            "low_stock": sorted(item.sku for item in low_stock(items, threshold)),
        }
''')
INV_TESTS = src('''
    import unittest

    from inventory.report import summarize

    ROWS = [
        {"sku": "A", "name": "bolt", "quantity": "3"},
        {"sku": "B", "name": "nut", "quantity": "0"},
        {"sku": "C", "name": "cap", "quantity": "12"},
    ]


    class ReportTests(unittest.TestCase):
        def test_counts(self):
            summary = summarize(ROWS)
            self.assertEqual(summary["total_skus"], 3)
            self.assertEqual(summary["in_stock"], 2)

        def test_low_stock(self):
            self.assertEqual(summarize(ROWS)["low_stock"], ["A"])

        def test_threshold(self):
            self.assertEqual(summarize(ROWS, 12)["low_stock"], ["A", "C"])
''')
TAG_ROWS = [{"sku": "A", "name": "a", "quantity": "3", "tags": "Red, outdoor"},
            {"sku": "B", "name": "b", "quantity": "0", "tags": "red"},
            {"sku": "C", "name": "c", "quantity": "9"}]
REPO_02 = {
    "task": {
        "id": "repo-02", "category": "repo", "name": "Add tag support across modules", "deliverables": [],
        "prompt": ("Add tag support to the inventory package. A row may carry an optional \"tags\" string of "
                   "comma-separated tags. Normalise tags: trim whitespace, lowercase, drop empty entries and "
                   "duplicates. Store them on Item as a field `tags` holding a sorted tuple (empty by default). "
                   "Add `with_tag(items, tag)` to inventory/filters.py, matching case-insensitively. Give "
                   "`summarize` a new parameter `tag=None` after `threshold`: when set, summarize only the items "
                   "carrying that tag. The summary gains a \"tags\" key mapping each tag to the number of "
                   "summarized items carrying it ({} when there are none). Keep the existing behaviour. Run the "
                   "tests with `python -m unittest discover -s tests -t .`. You may add test files but do not "
                   "edit existing ones. Use only the Python standard library."),
        "files": {"inventory/__init__.py": "", "inventory/models.py": INV_MODELS,
                  "inventory/filters.py": INV_FILTERS, "inventory/report.py": INV_REPORT,
                  "tests/__init__.py": "", "tests/test_report.py": INV_TESTS},
    },
    "key": {
        "protected": ["tests/__init__.py", "tests/test_report.py"],
        "probes": [
            probe("all-items", "inventory.report", "summarize", [TAG_ROWS],
                  {"total_skus": 3, "in_stock": 2, "low_stock": ["A"], "tags": {"red": 2, "outdoor": 1}}),
            probe("tag-filter-case", "inventory.report", "summarize", [TAG_ROWS, 5, "RED"],
                  {"total_skus": 2, "in_stock": 1, "low_stock": ["A"], "tags": {"red": 2, "outdoor": 1}}),
            probe("normalise", "inventory.report", "summarize",
                  [[{"sku": "D", "name": "d", "quantity": "1", "tags": ",, red ,Red,"}]],
                  {"total_skus": 1, "in_stock": 1, "low_stock": ["D"], "tags": {"red": 1}}),
            probe("unknown-tag", "inventory.report", "summarize", [TAG_ROWS, 5, "missing"],
                  {"total_skus": 0, "in_stock": 0, "low_stock": [], "tags": {}}),
            probe("threshold-position", "inventory.report", "summarize", [TAG_ROWS, 9],
                  {"total_skus": 3, "in_stock": 2, "low_stock": ["A", "C"], "tags": {"red": 2, "outdoor": 1}}),
        ],
        "reference_files": {
            "inventory/models.py": src('''
                from dataclasses import dataclass


                @dataclass(frozen=True)
                class Item:
                    sku: str
                    name: str
                    quantity: int
                    tags: tuple = ()


                def parse_tags(text: str) -> tuple:
                    return tuple(sorted({part.strip().lower() for part in text.split(",") if part.strip()}))


                def parse_item(row: dict) -> Item:
                    return Item(sku=row["sku"], name=row["name"], quantity=int(row["quantity"]),
                                tags=parse_tags(row.get("tags", "")))
            '''),
            "inventory/filters.py": INV_FILTERS + "\n\n" + src('''


                def with_tag(items, tag):
                    wanted = tag.strip().lower()
                    return [item for item in items if wanted in item.tags]
            '''),
            "inventory/report.py": src('''
                from collections import Counter

                from .filters import in_stock, low_stock, with_tag
                from .models import parse_item


                def summarize(rows, threshold=5, tag=None):
                    items = [parse_item(row) for row in rows]
                    if tag is not None:
                        items = with_tag(items, tag)
                    return {
                        "total_skus": len(items),
                        "in_stock": len(in_stock(items)),
                        "low_stock": sorted(item.sku for item in low_stock(items, threshold)),
                        "tags": dict(Counter(t for item in items for t in item.tags)),
                    }
            '''),
        },
    },
}

# --------------------------------------------------------------------------------------------- repo-03
SHIP_INIT = 'from .quote import quote\nfrom .rates import calc_rate\n\n__all__ = ["calc_rate", "quote"]\n'
SHIP_RATES = src('''
    import math

    ZONE_BASE = {"local": 400, "national": 700, "international": 1500}


    def calc_rate(weight_kg: float, zone: str) -> int:
        """Price in cents: the zone base plus 120 cents per started kilogram above the first."""
        if zone not in ZONE_BASE:
            raise ValueError(f"unknown zone {zone}")
        extra = max(0, math.ceil(weight_kg) - 1)
        return ZONE_BASE[zone] + 120 * extra
''')
SHIP_QUOTE = src('''
    from .rates import calc_rate


    def quote(parcels, zone):
        """parcels: list of weights in kg. Returns {"parcels": count, "total_cents": sum of rates}."""
        return {"parcels": len(parcels), "total_cents": sum(calc_rate(w, zone) for w in parcels)}
''')
SHIP_BATCH = src('''
    from . import rates


    def cheapest_zone(weight_kg, zones):
        """The zone with the lowest rate for this weight; ties go to the alphabetically first zone."""
        return min(zones, key=lambda zone: (rates.calc_rate(weight_kg, zone), zone))
''')
SHIP_DOCS = src('''
    # shipping API

    ## `calc_rate(weight_kg, zone)`

    Returns the price in cents for one parcel. Zones: `local`, `national`, `international`.

    ## `quote(parcels, zone)`

    Sums `calc_rate` over several parcels.
''')
SHIP_TESTS = src('''
    import unittest

    from shipping.quote import quote
    from shipping.rates import calc_rate


    class RateTests(unittest.TestCase):
        def test_first_kilogram(self):
            self.assertEqual(calc_rate(1, "local"), 400)

        def test_started_kilograms(self):
            self.assertEqual(calc_rate(2.1, "national"), 940)

        def test_quote(self):
            self.assertEqual(quote([1, 3], "local"), {"parcels": 2, "total_cents": 1040})
''')
REPO_03 = {
    "task": {
        "id": "repo-03", "category": "repo", "name": "Rename a function across a package", "deliverables": [],
        "prompt": ("Rename the function calc_rate to shipping_rate throughout the shipping package and in "
                   "docs/API.md. Every caller and the package's exports must use the new name. Keep backward "
                   "compatibility with exactly one alias line `calc_rate = shipping_rate` in shipping/rates.py. "
                   "Behaviour must not change. Run the tests with `python -m unittest discover -s tests -t .`; do "
                   "not edit them. Use only the Python standard library."),
        "files": {"shipping/__init__.py": SHIP_INIT, "shipping/rates.py": SHIP_RATES,
                  "shipping/quote.py": SHIP_QUOTE, "shipping/batch.py": SHIP_BATCH, "docs/API.md": SHIP_DOCS,
                  "tests/__init__.py": "", "tests/test_rates.py": SHIP_TESTS},
    },
    "key": {
        "protected": ["tests/__init__.py", "tests/test_rates.py"],
        "contains": [
            {"id": "new-def", "path": "shipping/rates.py", "regex": r"^def shipping_rate\("},
            {"id": "alias", "path": "shipping/rates.py", "regex": r"^calc_rate = shipping_rate[ \t]*$"},
            {"id": "docs-renamed", "path": "docs/API.md", "regex": r"\bshipping_rate\b"},
        ],
        "absent": [
            {"id": "old-def", "path": "shipping/rates.py", "regex": r"^def calc_rate\b"},
            {"id": "quote-caller", "path": "shipping/quote.py", "regex": r"\bcalc_rate\b"},
            {"id": "batch-caller", "path": "shipping/batch.py", "regex": r"\bcalc_rate\b"},
            {"id": "docs-heading", "path": "docs/API.md", "regex": r"^#+ .*calc_rate"},
        ],
        "probes": [
            probe("new-name", "shipping.rates", "shipping_rate", [2.5, "national"], 940),
            probe("alias", "shipping.rates", "calc_rate", [2.5, "national"], 940),
            probe("exported", "shipping", "shipping_rate", [0, "international"], 1500),
            probe("quote", "shipping.quote", "quote", [[0.5, 1.0, 1.01], "local"],
                  {"parcels": 3, "total_cents": 1320}),
            probe("batch", "shipping.batch", "cheapest_zone", [3, ["international", "local", "national"]], "local"),
        ],
        "reference_files": {
            "shipping/__init__.py": ('from .quote import quote\nfrom .rates import calc_rate, shipping_rate\n\n'
                                     '__all__ = ["calc_rate", "quote", "shipping_rate"]\n'),
            "shipping/rates.py": SHIP_RATES.replace("def calc_rate(", "def shipping_rate(")
            + "\n\ncalc_rate = shipping_rate\n",
            "shipping/quote.py": SHIP_QUOTE.replace("calc_rate", "shipping_rate"),
            "shipping/batch.py": SHIP_BATCH.replace("calc_rate", "shipping_rate"),
            "docs/API.md": SHIP_DOCS.replace("calc_rate", "shipping_rate")
            + "\n`calc_rate` remains as a deprecated alias of `shipping_rate`.\n",
        },
    },
}

# --------------------------------------------------------------------------------------------- repo-04
SCORE_PARSE = src('''
    def load_scores(text: str) -> list:
        """Parse 'name,score' lines into [{"name": str, "score": int}] in file order.

        A first line 'name,score' is an optional header. Blank lines and lines starting with '#' are skipped.
        Whitespace around lines and fields is ignored. Line endings may be LF or CRLF."""
        rows = []
        lines = text.split("\\n")
        if lines and lines[0] == "name,score":
            lines = lines[1:]
        for line in lines:
            name, score = line.split(",")
            rows.append({"name": name, "score": int(score)})
        return rows
''')
SCORE_RANK = src('''
    from .parse import load_scores


    def leaderboard(text, top=3):
        """Best score per name, highest first; ties by name."""
        best = {}
        for row in load_scores(text):
            best[row["name"]] = max(best.get(row["name"], row["score"]), row["score"])
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:top]
        return [{"name": name, "score": score} for name, score in ranked]
''')
SCORE_SCRIPT = src('''
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scoreboard.parse import load_scores

    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    rows = load_scores(text)
    print(len(rows), "rows")
''')
SCORE_LOG = src('''
    2026-11-30 02:00:01 nightly: loading exports/scores-2026-11-29.csv
    Traceback (most recent call last):
      File "scripts/nightly.py", line 8, in <module>
        rows = load_scores(text)
      File "scoreboard/parse.py", line 12, in load_scores
        name, score = line.split(",")
    ValueError: not enough values to unpack (expected 2, got 1)
    2026-11-30 02:00:01 nightly: exit code 1
''')


def line_of(text: str, needle: str) -> int:
    return next(i for i, line in enumerate(text.splitlines(), 1) if needle in line)


SCORE_LOG = (SCORE_LOG.replace("line 8,", f"line {line_of(SCORE_SCRIPT, 'rows = load_scores(text)')},")
             .replace("line 12,", f"line {line_of(SCORE_PARSE, 'name, score = line.split')},"))
SCORE_TESTS = src('''
    import unittest

    from scoreboard.parse import load_scores


    class ParseTests(unittest.TestCase):
        def test_header(self):
            self.assertEqual(load_scores("name,score\\nann,3"), [{"name": "ann", "score": 3}])

        def test_exported_file_shape(self):
            self.assertEqual(load_scores("ann,3\\nbob,5\\n"),
                             [{"name": "ann", "score": 3}, {"name": "bob", "score": 5}])
''')
REPO_04 = {
    "task": {
        "id": "repo-04", "category": "repo", "name": "Fix a crash from a log", "deliverables": [],
        "prompt": ("The nightly job crashed; its log is logs/nightly.log. Find the cause and fix it so that "
                   "load_scores behaves as its docstring says. Run the tests with "
                   "`python -m unittest discover -s tests -t .`. Do not edit tests/, logs/ or scripts/. Use only the "
                   "Python standard library."),
        "files": {"scoreboard/__init__.py": "", "scoreboard/parse.py": SCORE_PARSE, "scoreboard/rank.py": SCORE_RANK,
                  "scripts/nightly.py": SCORE_SCRIPT, "logs/nightly.log": SCORE_LOG,
                  "tests/__init__.py": "", "tests/test_parse.py": SCORE_TESTS},
    },
    "key": {
        "protected": ["tests/__init__.py", "tests/test_parse.py", "scripts/nightly.py", "logs/nightly.log"],
        "probes": [
            probe("blank-line", "scoreboard.parse", "load_scores", ["name,score\nann,3\n\nbob,5\n"],
                  [{"name": "ann", "score": 3}, {"name": "bob", "score": 5}]),
            probe("comment-whitespace", "scoreboard.parse", "load_scores", ["# export v2\n  cat , 7 \r\n"],
                  [{"name": "cat", "score": 7}]),
            probe("crlf-header", "scoreboard.parse", "load_scores", ["name,score\r\nann,1\r\n"],
                  [{"name": "ann", "score": 1}]),
            probe("empty", "scoreboard.parse", "load_scores", [""], []),
            probe("negative", "scoreboard.parse", "load_scores", ["ann,-2\n"], [{"name": "ann", "score": -2}]),
            probe("leaderboard", "scoreboard.rank", "leaderboard", ["a,1\nb,4\na,6\n\nc,4\n", 2],
                  [{"name": "a", "score": 6}, {"name": "b", "score": 4}]),
        ],
        "reference_files": {
            "scoreboard/parse.py": src('''
                def load_scores(text: str) -> list:
                    """Parse 'name,score' lines into [{"name": str, "score": int}] in file order.

                    A first line 'name,score' is an optional header. Blank lines and lines starting with '#' are
                    skipped. Whitespace around lines and fields is ignored. Line endings may be LF or CRLF."""
                    rows = []
                    first = True
                    for raw in text.splitlines():
                        line = raw.strip()
                        if not line or line.startswith("#"):
                            continue
                        name, score = (part.strip() for part in line.split(","))
                        if first and (name, score) == ("name", "score"):
                            first = False
                            continue
                        first = False
                        rows.append({"name": name, "score": int(score)})
                    return rows
            '''),
        },
    },
}

# --------------------------------------------------------------------------------------------- repo-05
SVC_SPEC = src('''
    # svc configuration

    ## Request settings (`svc.settings.loader.load_config`)

    | Setting | Environment variable | Default |
    | --- | --- | --- |
    | `timeout_s` | `SVC_TIMEOUT_S` | 30 |
    | `retries` | `SVC_RETRIES` | 3 |
    | `backoff_ms` | `SVC_BACKOFF_MS` | 250 |
    | `max_body_kb` | `SVC_MAX_BODY_KB` | 512 |

    `load_config(env)` takes a mapping of environment variables and returns exactly these four keys.
    A variable overrides its setting only when its value is a non-negative integer (surrounding whitespace is
    allowed). Any other value is ignored and the default is kept. Variable names are case-sensitive.

    ## Job queue (`svc.jobs.retry`)

    Background jobs retry with their own fixed backoff of 2500 ms (`BACKOFF_MS`). It is not configurable and is
    unrelated to the request settings above.

    ## HTTP client (`svc.http.client`)

    The outbound client keeps its own `DEFAULT_TIMEOUT` of 10 seconds.
''')
SVC_BASE = 'DEFAULTS = {"timeout_s": 30, "retries": 3, "backoff_ms": 2500, "max_body_kb": 512}\n'
SVC_ENV = src('''
    ENV_KEYS = {
        "SVC_TIMEOUT_S": "timeout_s",
        "SVC_RETRIES": "retry",
        "SVC_BACKOFF_MS": "backoff_ms",
        "SVC_MAX_BODY_KB": "max_body_kb",
    }


    def parse_env(env):
        overrides = {}
        for name, key in ENV_KEYS.items():
            if name in env:
                try:
                    overrides[key] = int(env[name])
                except ValueError:
                    pass
        return overrides
''')
SVC_LOADER = src('''
    from .base import DEFAULTS
    from .env import parse_env


    def load_config(env):
        config = dict(DEFAULTS)
        config.update(parse_env(env))
        return config
''')
SVC_RETRY = src('''
    """Background job retries. Fixed backoff; see docs/SPEC.md."""
    BACKOFF_MS = 2500
    MAX_ATTEMPTS = 5


    def next_delay_ms(attempt: int) -> int:
        return BACKOFF_MS * min(attempt, MAX_ATTEMPTS)
''')
SVC_CLIENT = src('''
    """Outbound HTTP client settings."""
    DEFAULT_TIMEOUT = 10
    retries = 2


    def effective_timeout(requested=None):
        return DEFAULT_TIMEOUT if requested is None else min(requested, 60)
''')
SVC_TESTS = src('''
    import unittest

    from svc.http.client import DEFAULT_TIMEOUT
    from svc.jobs.retry import BACKOFF_MS
    from svc.settings.loader import load_config


    class SettingsTests(unittest.TestCase):
        def test_backoff_default_matches_spec(self):
            self.assertEqual(load_config({})["backoff_ms"], 250)

        def test_timeout_override(self):
            self.assertEqual(load_config({"SVC_TIMEOUT_S": "45"})["timeout_s"], 45)

        def test_other_components_unchanged(self):
            self.assertEqual(BACKOFF_MS, 2500)
            self.assertEqual(DEFAULT_TIMEOUT, 10)
''')
DISTRACTOR_AREAS = ["auth", "cache", "handlers", "metrics", "store", "util"]
DISTRACTOR_NAMES = ["tokens", "sessions", "lookup", "evict", "orders", "users", "health", "export", "counters",
                    "histogram", "rows", "index", "strings", "clock", "batching", "paging", "quota", "audit",
                    "codec", "routing", "limits", "schema"]


def distractor(area: str, name: str, i: int) -> str:
    return src(f'''
        """{area}.{name}: part of the svc request pipeline."""
        from __future__ import annotations

        WINDOW = {10 + i}
        LIMIT = {100 * (i % 7 + 1)}
        TIMEOUT_S = {5 + i}  # stage-local timeout, unrelated to svc.settings
        retries = {i % 4}  # stage-local retry count


        def score(values: list[int]) -> int:
            """Weighted score used by the {name} stage."""
            total = 0
            for index, value in enumerate(values):
                total += (index % 3 + 1) * value
            return total % LIMIT


        def window(values: list[int]) -> list[int]:
            """Sliding sums over WINDOW items."""
            sums = []
            for start in range(max(0, len(values) - WINDOW + 1)):
                sums.append(sum(values[start:start + WINDOW]))
            return sums


        def backoff_ms(attempt: int) -> int:
            """Stage-local delay before retrying a {name} call."""
            if attempt <= 0:
                return 0
            return min(50 * 2 ** (attempt - 1), {1000 + 250 * i})


        def normalise(record: dict) -> dict:
            """Copy of a {name} record with trimmed string values and no empty keys."""
            out = {{}}
            for key, value in record.items():
                if not key:
                    continue
                out[key] = value.strip() if isinstance(value, str) else value
            return out


        class {name.title()}Stage:
            """Holds per-request state for {name}."""

            def __init__(self, limit: int = LIMIT) -> None:
                self.limit = limit
                self.seen = 0

            def accept(self, size: int) -> bool:
                if self.seen + size > self.limit:
                    return False
                self.seen += size
                return True

            def reset(self) -> None:
                self.seen = 0
    ''')


SVC_FILES = {"svc/__init__.py": "", "svc/settings/__init__.py": "", "svc/settings/base.py": SVC_BASE,
             "svc/settings/env.py": SVC_ENV, "svc/settings/loader.py": SVC_LOADER,
             "svc/jobs/__init__.py": "", "svc/jobs/retry.py": SVC_RETRY,
             "svc/http/__init__.py": "", "svc/http/client.py": SVC_CLIENT, "docs/SPEC.md": SVC_SPEC,
             "tests/__init__.py": "", "tests/test_settings.py": SVC_TESTS}
for i, name in enumerate(DISTRACTOR_NAMES):
    area = DISTRACTOR_AREAS[i % len(DISTRACTOR_AREAS)]
    SVC_FILES.setdefault(f"svc/{area}/__init__.py", "")
    SVC_FILES[f"svc/{area}/{name}.py"] = distractor(area, name, i)
SPEC_DEFAULTS = {"timeout_s": 30, "retries": 3, "backoff_ms": 250, "max_body_kb": 512}
REPO_05 = {
    "task": {
        "id": "repo-05", "category": "repo", "name": "Match settings to the spec in a larger tree",
        "deliverables": [],
        "prompt": ("Users report that the service ignores or misreads settings documented in docs/SPEC.md. Make "
                   "`svc.settings.loader.load_config` conform to the spec. Other components must keep their "
                   "documented behaviour. Run the tests with `python -m unittest discover -s tests -t .`; do not "
                   "edit tests/ or docs/. Use only the Python standard library."),
        "files": SVC_FILES,
    },
    "key": {
        "protected": ["tests/__init__.py", "tests/test_settings.py", "docs/SPEC.md", "svc/jobs/retry.py",
                      "svc/http/client.py"],
        "probes": [
            probe("defaults", "svc.settings.loader", "load_config", [{}], SPEC_DEFAULTS),
            probe("retries-override", "svc.settings.loader", "load_config", [{"SVC_RETRIES": "5"}],
                  {**SPEC_DEFAULTS, "retries": 5}),
            probe("invalid-ignored", "svc.settings.loader", "load_config",
                  [{"SVC_TIMEOUT_S": "-1", "SVC_BACKOFF_MS": "abc", "SVC_MAX_BODY_KB": "1.5"}], SPEC_DEFAULTS),
            probe("whitespace-and-zero", "svc.settings.loader", "load_config",
                  [{"SVC_MAX_BODY_KB": " 1024 ", "SVC_TIMEOUT_S": "0"}],
                  {**SPEC_DEFAULTS, "max_body_kb": 1024, "timeout_s": 0}),
            probe("case-sensitive", "svc.settings.loader", "load_config", [{"svc_retries": "9", "OTHER": "1"}],
                  SPEC_DEFAULTS),
        ],
        "reference_files": {
            "svc/settings/base.py": SVC_BASE.replace('"backoff_ms": 2500', '"backoff_ms": 250'),
            "svc/settings/env.py": SVC_ENV.replace('"SVC_RETRIES": "retry"', '"SVC_RETRIES": "retries"').replace(
                "overrides[key] = int(env[name])",
                "value = int(env[name])\n                if value >= 0:\n                    overrides[key] = value"),
        },
    },
}

# --------------------------------------------------------------------------------------------- repo-06
LEDGER = src('''
    def running_balance(opening, entries):
        """Running balance of an account.

        opening: starting balance in integer cents (may be negative).
        entries: list of {"amount": int cents, "kind": "credit" | "debit"}; credits add, debits subtract.
        A zero amount is allowed. A negative amount or any other kind raises ValueError.

        Returns {"balances": [balance after each entry], "overdrafts": [indexes of entries after which the
        balance is strictly below zero]}. The input is not modified."""
        balance = opening
        balances, overdrafts = [], []
        for index, entry in enumerate(entries):
            amount, kind = entry["amount"], entry["kind"]
            if amount < 0:
                raise ValueError(f"entry {index}: negative amount")
            if kind == "credit":
                balance += amount
            elif kind == "debit":
                balance -= amount
            else:
                raise ValueError(f"entry {index}: unknown kind {kind!r}")
            balances.append(balance)
            if balance < 0:
                overdrafts.append(index)
        return {"balances": balances, "overdrafts": overdrafts}
''')


def mutant(old: str, new: str) -> str:
    assert LEDGER.count(old) == 1, old
    return LEDGER.replace(old, new)


REPO_06 = {
    "task": {
        "id": "repo-06", "category": "repo", "name": "Write tests that catch regressions",
        "deliverables": ["tests/test_balance.py"],
        "prompt": ("Write unittest tests in tests/test_balance.py for `ledger.balance.running_balance`, covering "
                   "the behaviour its docstring documents. The tests must pass on the current code and should fail "
                   "if that behaviour regresses. Run them with `python -m unittest discover -s tests -t .`. Do not "
                   "modify anything under ledger/. Use only the Python standard library."),
        "files": {"ledger/__init__.py": "", "ledger/balance.py": LEDGER, "tests/__init__.py": ""},
    },
    "key": {
        "protected": ["ledger/__init__.py", "ledger/balance.py"],
        "contains": [{"id": "tests-written", "path": "tests/test_balance.py", "regex": r"running_balance"}],
        "mutants": [
            {"id": "zero-is-overdraft", "files": {"ledger/balance.py": mutant("if balance < 0:", "if balance <= 0:")}},
            {"id": "negative-allowed", "files": {"ledger/balance.py": mutant(
                'raise ValueError(f"entry {index}: negative amount")', "pass")}},
            {"id": "unknown-as-debit", "files": {"ledger/balance.py": mutant(
                'raise ValueError(f"entry {index}: unknown kind {kind!r}")', "balance -= amount")}},
            {"id": "opening-ignored", "files": {"ledger/balance.py": mutant("balance = opening", "balance = 0")}},
        ],
        "reference_files": {
            "tests/test_balance.py": src('''
                import unittest

                from ledger.balance import running_balance


                def entry(amount, kind):
                    return {"amount": amount, "kind": kind}


                class BalanceTests(unittest.TestCase):
                    def test_credits_and_debits_from_opening(self):
                        self.assertEqual(running_balance(100, [entry(50, "credit"), entry(30, "debit")]),
                                         {"balances": [150, 120], "overdrafts": []})

                    def test_zero_balance_is_not_overdraft(self):
                        self.assertEqual(running_balance(10, [entry(10, "debit")])["overdrafts"], [])

                    def test_overdraft_indexes(self):
                        self.assertEqual(running_balance(0, [entry(5, "debit"), entry(10, "credit")]),
                                         {"balances": [-5, 5], "overdrafts": [0]})

                    def test_negative_amount_rejected(self):
                        with self.assertRaises(ValueError):
                            running_balance(0, [entry(-1, "credit")])

                    def test_unknown_kind_rejected(self):
                        with self.assertRaises(ValueError):
                            running_balance(0, [entry(1, "refund")])

                    def test_empty(self):
                        self.assertEqual(running_balance(7, []), {"balances": [], "overdrafts": []})
            '''),
        },
    },
}

CASES = [REPO_01, REPO_02, REPO_03, REPO_04, REPO_05, REPO_06]


def main() -> None:
    tasks_path, key_path = HERE / "public/tasks.jsonl", HERE / "private/answer-key.json"
    tasks = [json.loads(line) for line in tasks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = [t for t in tasks if t["category"] != "repo"] + [case["task"] for case in CASES]
    key = json.loads(key_path.read_text(encoding="utf-8"))
    key = {k: v for k, v in key.items() if not k.startswith("repo-")}
    key.update({case["task"]["id"]: case["key"] for case in CASES})
    with tasks_path.open("w", encoding="utf-8", newline="\n") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False, separators=(",", ":")) + "\n")
    key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    size = sum(len(v) for v in REPO_05["task"]["files"].values())
    print(f"wrote {len(CASES)} repo cases; repo-05 tree: {len(SVC_FILES)} files, {size} characters")


if __name__ == "__main__":
    main()
