"""Summarize matched runs from benchmarks.interleave, with the first binary as the baseline."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from .interleave import CASES, case_count


KEY = ("compiler", "backend", "fma", "bits", "op", "mode", "n", "repeats")


def paired(folders, mode, *, allow_backend_change=False, ops=()):
    count = case_count(mode, ops)
    groups = defaultdict(list)
    versions = None
    backends = {}
    for folder in folders:
        baseline = sorted(folder.glob(f"0-{mode}-*.csv"))
        if not baseline or len(baseline) != len(list(folder.glob(f"1-{mode}-*.csv"))):
            raise ValueError(f"missing or unmatched runs in {folder}")
        for before in baseline:
            after = before.with_name("1" + before.name[1:])
            with before.open(encoding="utf-8-sig") as a, after.open(encoding="utf-8-sig") as b:
                seen = set()
                for old, new in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                    if any(old[k] != new[k] for k in KEY if k != "backend" or not allow_backend_change):
                        raise ValueError(f"incompatible pair in {before} and {after}")
                    if backends.setdefault(old["backend"], new["backend"]) != new["backend"]:
                        raise ValueError("mixed backend pairs")
                    pair = old["version"], new["version"]
                    if versions is not None and versions != pair:
                        raise ValueError("mixed version pairs")
                    versions = pair
                    fields = tuple(old[k] for k in KEY)
                    if ops and old["op"] not in ops:
                        raise ValueError(f"unexpected operation in {before}")
                    if fields in seen:
                        raise ValueError(f"duplicate measurement in {before}: {fields}")
                    seen.add(fields)
                    groups[fields].append((
                        float(old["radix_ns"]), float(new["radix_ns"]), float(new["std_ns"]),
                        float(new["radix_min"]) / float(old["radix_min"]),
                        float(new["std_ns"]) / float(old["std_ns"])))
                if len(seen) != count:
                    raise ValueError(f"incomplete comparison in {before}")
    for fields, values in groups.items():
        ratios = [new / old for old, new, *_ in values]
        columns = list(zip(*values))
        metadata = dict(zip(KEY, fields))
        yield dict(metadata, baseline=versions[0], candidate=versions[1], rounds=len(values),
                   candidate_backend=backends[metadata["backend"]],
                   before_ns=median(columns[0]), after_ns=median(columns[1]), std_ns=median(columns[2]),
                   vs_before=median(ratios), vs_min=median(columns[3]), std_control=median(columns[4]),
                   vs_std=median(new / std for _, new, std, *_ in values),
                   wins=sum(x < 1 for x in ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--mode", choices=CASES, default="full")
    parser.add_argument("--ops", nargs="+", default=(), help="expected operation filter")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-backend-change", action="store_true",
                        help="report different baseline and candidate backend names, retaining other checks")
    args = parser.parse_args()
    rows = list(paired(args.folders, args.mode, allow_backend_change=args.allow_backend_change, ops=args.ops))
    if not rows or len({r["rounds"] for r in rows}) != 1:
        raise ValueError("empty or incomplete comparison")
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for mode in sorted({r["mode"] for r in rows}):
        for bits in sorted({r["bits"] for r in rows}):
            subset = [r for r in rows if r["bits"] == bits and r["mode"] == mode]
            if subset:
                print(bits, mode, len(subset), *(
                    f"{k}={geometric_mean(r[k] for r in subset)-1:+.2%}"
                    for k in ("vs_before", "vs_min", "vs_std", "std_control")))


if __name__ == "__main__":
    main()
