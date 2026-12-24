"""Static HTML dashboard over the audit log.

Everything from the log is HTML-escaped and the page carries a CSP that forbids
scripts and remote loads, because sources and previews are attacker-controlled.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

from jev_pi_detect.audit import AuditLog

_STYLE = """
body{font:14px system-ui,sans-serif;margin:0;padding:16px;background:#fff;color:#1a1a1a}
.tiles{display:flex;flex-wrap:wrap;gap:12px}.tile{border:1px solid #ccc;border-radius:8px;padding:12px 16px;min-width:110px}
.tile b{display:block;font-size:24px}table{border-collapse:collapse;margin:8px 0 24px}td,th{border-bottom:1px solid #ddd;padding:4px 10px;text-align:left}
.bar{height:10px;background:#4a6fdc}.scroll{overflow-x:auto}
@media (prefers-color-scheme:dark){body{background:#161616;color:#eee}.tile{border-color:#444}td,th{border-color:#333}}
"""


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><tr>{head}</tr>{body}</table></div>'


def _events(entries: list[dict[str, Any]]) -> str:
    return _table(
        ["time (UTC)", "source", "verdict", "risk", "technique", "hash", "preview"],
        [
            [time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(e["ts"])), e["source"], e["verdict"], e["risk"],
             e["technique"] or "-", e["sha256"][:12], e.get("preview", "")]
            for e in entries
        ],
    )


def render(log: AuditLog, *, refresh: int | None = None, latest: int = 50) -> str:
    entries = log.entries()
    summary = log.summary()
    verdicts = Counter(e["verdict"] for e in entries)
    tiles = [("screened", len(entries)), ("allowed", verdicts["allow"]), ("review", verdicts["review"]),
             ("blocked", verdicts["block"]), ("errors", summary["errors"]), ("pending review", summary["pending_review"])]
    bins = Counter(min(9, int(e["risk"] * 10)) for e in entries)
    peak = max(bins.values(), default=1)
    histogram = "".join(
        f'<tr><td>{i / 10:.1f}-{(i + 1) / 10:.1f}</td><td><div class="bar" style="width:{220 * bins[i] / peak:.0f}px"></div></td><td>{bins[i]}</td></tr>'
        for i in range(10)
    )
    sources = sorted({e["source"] for e in entries})
    by_source = [[s] + [sum(e["source"] == s and e["verdict"] == v for e in entries) for v in ("allow", "review", "block")] for s in sources]
    meta = f'<meta http-equiv="refresh" content="{int(refresh)}">' if refresh else ""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
        f"{meta}<title>Injection monitor</title><style>{_STYLE}</style></head><body><h1>Injection monitor</h1>"
        + '<div class="tiles">' + "".join(f'<div class="tile">{escape(n)}<b>{v}</b></div>' for n, v in tiles) + "</div>"
        + f"<h2>Risk distribution</h2><table>{histogram}</table>"
        + "<h2>By source</h2>" + _table(["source", "allow", "review", "block"], by_source)
        + "<h2>Techniques flagged</h2>" + _table(["technique", "count"], [list(i) for i in summary["by_technique"].items()])
        + "<h2>Review queue</h2>" + _events(log.review_queue()[:latest])
        + "<h2>Latest events</h2>" + _events(sorted(entries, key=lambda e: e["ts"], reverse=True)[:latest])
        + "</body></html>"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jev-pi-detect dashboard")
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("dashboard.html"))
    parser.add_argument("--watch", type=int, metavar="SECONDS", help="keep regenerating; the page reloads itself")
    args = parser.parse_args(argv)
    log = AuditLog(args.log)
    while True:
        args.output.write_text(render(log, refresh=args.watch), encoding="utf-8")
        if not args.watch:
            print(f"wrote {args.output}")
            return 0
        time.sleep(args.watch)
