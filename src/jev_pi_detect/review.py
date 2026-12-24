"""Work the review queue from the command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from jev_pi_detect.audit import AuditLog


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="jev-pi-detect")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("review", "summary", "label"):
        p = sub.add_parser(name)
        p.add_argument("log", type=Path)
        if name == "label":
            p.add_argument("sha256", help="full hash or unique prefix")
            p.add_argument("verdict", choices=["injection", "benign"])
    args = parser.parse_args(argv)
    log = AuditLog(args.log)
    if args.command == "summary":
        print(json.dumps(log.summary(), indent=2))
    elif args.command == "review":
        for entry in log.review_queue():
            print(json.dumps(entry, ensure_ascii=False))
    else:
        matches = {e["sha256"] for e in log.entries() if e["sha256"].startswith(args.sha256)}
        if len(matches) != 1:
            print(f"error: {len(matches)} entries match {args.sha256}")
            return 3
        print(f"labelled {log.label(matches.pop(), args.verdict == 'injection')} record(s)")
    return 0
