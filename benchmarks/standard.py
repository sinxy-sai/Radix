"""Repeat paired C++ measurements and summarize standard-library time / Radix time."""

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess

from .interleave import CASES


def measure(native, profile, rounds, out):
    samples = defaultdict(list)
    expected = None
    for index in range(rounds):
        command = [native] if profile == "full" else [native, "--" + profile]
        raw = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
        (out / f"{profile}-{index}.csv").write_text(raw, encoding="utf-8", newline="\n")
        keys = set()
        for record in csv.DictReader(raw.splitlines()):
            key = tuple(record[k] for k in ("version", "compiler", "backend", "fma", "bits",
                                             "mode", "op", "n", "repeats"))
            if key in keys:
                raise ValueError(f"duplicate result for {key}")
            keys.add(key)
            radix = float(record["radix_ns"])
            standard = float(record["std_ns"])
            if not all(math.isfinite(v) and v > 0 for v in (radix, standard)):
                raise ValueError(f"invalid timing for {key}")
            samples[key].append((radix, standard))
        if len(keys) != CASES[profile] or (expected is not None and expected != keys):
            raise ValueError(f"incomplete or inconsistent {profile} run {index}")
        expected = keys
    groups = defaultdict(list)
    for key, pairs in samples.items():
        ratios = [standard / radix for radix, standard in pairs]
        groups[key[4:6]].append(median(ratios))
        yield (profile, *key, rounds, *map(median, zip(*pairs)), median(ratios), min(ratios), max(ratios))
    for (bits, mode), scores in groups.items():
        print(profile, bits, mode, f"{sum(v > 1 for v in scores)}/{len(scores)}",
              f"geometric mean {geometric_mean(scores):.3f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profiles", nargs="+", choices=CASES, default=["full", "random", "extended"])
    options = parser.parse_args()
    if options.rounds < 1 or len(set(options.profiles)) != len(options.profiles):
        parser.error("use a positive round count and distinct profiles")
    options.out.mkdir(parents=True, exist_ok=True)
    with (options.out / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("profile", "version", "compiler", "backend", "fma", "bits", "mode", "op",
                         "n", "batches", "rounds", "radix_ns", "std_ns", "std_over_radix",
                         "min_ratio", "max_ratio"))
        for profile in options.profiles:
            writer.writerows(measure(options.native.resolve(), profile, options.rounds, options.out))
            file.flush()


if __name__ == "__main__":
    main()
