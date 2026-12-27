"""Alternate native builds between batches of the same benchmark case."""

import argparse
import csv
from pathlib import Path
import subprocess


CASES = {"full": 104, "random": 104, "quick": 104, "extended": 60, "elementary": 32, "entry": 9, "chain": 16, "near": 12,
         "large": 3, "midpoint": 7, "loops": 52, "reuse": 52, "small32": 9, "complex": 108}


def case_count(mode, ops):
    if not ops:
        return CASES[mode]
    if mode not in ("full", "quick", "random", "extended"):
        raise ValueError("operation filters require full, quick, random or extended mode")
    if len(set(ops)) != len(ops):
        raise ValueError("repeated operation")
    return 4 * len(ops)  # scalar and array, binary32 and binary64


def measure(executables, mode, reverse, ops=()):
    """Return one CSV per build. At most one child times a batch at once."""
    options = ["--interleave"] + ([] if mode == "full" else ["--" + mode])
    cases = case_count(mode, ops)
    if ops:
        options.extend(["--ops", *ops])
    repeats = 3 if mode == "quick" else 9
    children = []
    try:
        for path in executables:
            children.append(subprocess.Popen([path, *options], text=True, stdin=subprocess.PIPE,
                                             stdout=subprocess.PIPE))
        reports = [[p.stdout.readline()] for p in children]
        if any(not r[0].startswith("version,compiler,") or r[0] != reports[0][0] for r in reports):
            raise RuntimeError("incompatible benchmark headers")
        order = list(range(len(children)))
        if reverse:
            order.reverse()
        for _ in range(cases):
            for batch in range(repeats):
                for i in order:
                    p = children[i]
                    p.stdin.write(".")
                    p.stdin.flush()
                    line = p.stdout.readline()
                    if not line or (line.strip() == ".") != (batch < repeats - 1):
                        raise RuntimeError(f"unexpected reply from {executables[i]}: {line!r}")
                    if batch == repeats - 1:
                        reports[i].append(line)
                order.reverse()
        for p in children:
            p.stdin.close()
            if p.stdout.read() or p.wait():
                raise RuntimeError(f"unexpected end of benchmark {p.args}")
        keys = [[tuple(r[k] for k in ("bits", "op", "mode", "n", "repeats"))
                 for r in csv.DictReader(report)] for report in reports]
        if any(key != keys[0] for key in keys):
            raise RuntimeError("different cases or input sizes across builds")
        return ["".join(r) for r in reports]
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdin.close()
            p.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executables", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=CASES, default="full")
    parser.add_argument("--ops", nargs="+", default=(), help="only the named operations")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.rounds < 1 or len(args.executables) < 2:
        parser.error("provide at least two builds and one round")
    args.out.mkdir(parents=True, exist_ok=True)
    for index in range(args.rounds):
        reports = measure(args.executables, args.mode, index % 2, args.ops)
        for build, report in enumerate(reports):
            path = args.out / f"{build}-{args.mode}-{index}.csv"
            path.write_text(report, encoding="utf-8", newline="\n")
        print(f"{args.mode} {index + 1}/{args.rounds}", flush=True)


if __name__ == "__main__":
    main()
