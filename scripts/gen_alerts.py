"""Generate Prometheus alert rules from judge profiles.

The only supported path that writes ``config/alerts/*.yaml`` — guarantees
SLOs (config/profiles) and alerts cannot drift apart. CI runs this with
``--check`` on every PR.

Usage:
    python -m scripts.gen_alerts --profiles config/profiles --out config/alerts
    python -m scripts.gen_alerts --profiles config/profiles --out config/alerts --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from judge.observability.slo import SLOEngine


def _load_yaml(path: Path) -> object:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Prometheus alert rules from profiles.")
    parser.add_argument("--profiles", type=Path, default=Path("config/profiles"))
    parser.add_argument("--out", type=Path, default=Path("config/alerts"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the generated rules differ from what's on disk.",
    )
    args = parser.parse_args(argv)

    engine = SLOEngine.from_profile_dir(args.profiles)

    if args.check:
        rule_files = engine.rule_files()
        diffs: list[str] = []
        for name, doc in rule_files.items():
            disk_path = args.out / f"{name}.yaml"
            if not disk_path.exists():
                diffs.append(f"missing: {disk_path}")
                continue
            disk_doc = _load_yaml(disk_path)
            if disk_doc != doc:
                diffs.append(f"drift: {disk_path}")
        if diffs:
            print("Alert rules drift detected:", file=sys.stderr)
            for d in diffs:
                print(f"  {d}", file=sys.stderr)
            print(
                "Re-run `python -m scripts.gen_alerts --profiles config/profiles "
                "--out config/alerts` and commit the result.",
                file=sys.stderr,
            )
            return 1
        print("Alert rules in sync with profiles.")
        return 0

    written = engine.write_alerts(args.out)
    for p in written:
        print(f"wrote {p}")
    alerts = list(engine.alert_names())
    print(f"{len(alerts)} alert rules generated across {len(written)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
