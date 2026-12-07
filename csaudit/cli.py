"""Command-line interface for panel diagnostics."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from . import __version__
from ._demo import demo_report
from .audit import audit_panel
from .gate1_effort import unpack_effort_ratio_stress_test
from .gate2_aasbc import aasbc_calibrate
from .gate3_sparsity import density_safe_operating_space
from .scorecard import _json


def _columns(arg):
    cols = [item.strip() for item in arg.split(",")]
    if not all(cols):
        raise argparse.ArgumentTypeError("Expected comma-separated column names")
    return cols


def _parser():
    parser = argparse.ArgumentParser(prog="csaudit", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run three synthetic audit scenarios")
    audit = sub.add_parser("audit", help="Audit a panel with a JSON configuration")
    for cmd in (demo, audit):
        cmd.add_argument("--format", choices=["markdown", "json", "csv"], default="markdown")
        cmd.add_argument("--out", type=Path)
    audit.add_argument("--csv", required=True)
    audit.add_argument("--config", type=Path, required=True)
    g1 = sub.add_parser("gate1", help="Compare effort specifications")
    g2 = sub.add_parser("gate2", help="Calibrate attention bias in grouped folds")
    g3 = sub.add_parser("gate3", help="Evaluate count and density thresholds")
    for cmd in (g1, g2, g3):
        cmd.add_argument("--csv", required=True)
        cmd.add_argument("--out-json", dest="out", type=Path)
    for name in ("outcome", "treatment", "effort-num", "effort-den", "entity", "time"):
        g1.add_argument("--" + name, required=True)
    g1.add_argument("--controls", type=_columns, default=[])
    g1.add_argument("--ratio", help="Already transformed baseline ratio column")
    g1.add_argument("--iv")
    for name in ("outcome", "group"):
        g2.add_argument("--" + name, required=True)
    for name in ("base-covs", "attention-covs"):
        g2.add_argument("--" + name, required=True, type=_columns)
    g2.add_argument("--attention-probe")
    g2.add_argument("--truth")
    g3.add_argument("--count-col", required=True)
    g3.add_argument("--area-col")
    g3.add_argument("--min-count", type=int, default=100)
    g3.add_argument("--min-density", type=float, default=10.0)
    return parser


def _run(args):
    if args.command == "demo":
        report = demo_report()
    else:
        d = pd.read_csv(args.csv)
        if args.command == "gate1":
            result = unpack_effort_ratio_stress_test(
                d, args.outcome, args.treatment, args.effort_num, args.effort_den,
                args.controls, args.entity, args.time, ratio_col=args.ratio, iv=args.iv)
            return _json(dict(summary=result.summary, table=result.table.to_dict("records")))
        if args.command == "gate2":
            result = aasbc_calibrate(d, args.outcome, args.base_covs, args.attention_covs,
                                     args.group, attention_probe_col=args.attention_probe,
                                     truth_col=args.truth)
            residuals = result.residuals.assign(row=result.residuals.index, fold=result.folds)
            return _json(dict(table=result.table.to_dict("records"), residuals=residuals.to_dict("records")))
        if args.command == "gate3":
            return _json(density_safe_operating_space(
                d[args.count_col], None if args.area_col is None else d[args.area_col],
                args.min_count, args.min_density))
        report = audit_panel(d, json.loads(args.config.read_text(encoding="utf-8-sig")))
    return {"markdown": report.to_markdown, "json": report.to_json, "csv": report.to_csv}[args.format]()


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        output = _run(args).rstrip("\n") + "\n"
        if args.out is None:
            sys.stdout.write(output)
        else:
            args.out.write_text(output, encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"csaudit: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
