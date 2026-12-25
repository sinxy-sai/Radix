"""Aggregate matched linalg_compare JSON files without pooling unequal workloads."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths):
    groups = defaultdict(list)
    deviations = defaultdict(list)
    configs, cases, seeds = {}, None, defaultdict(set)
    versions = distribution = None
    for path in paths:
        data = json.loads(path.read_text(encoding="utf8"))
        threads = data["threads"]
        inputs = data.get("inputs", "uniform")
        if distribution is not None and inputs != distribution:
            raise ValueError(f"mixed input distributions in {path}")
        distribution = inputs
        pair = (data.get("baseline", "dev1"), data.get("candidate", "dev2"),
                data.get("older"), data.get("prior"))
        if versions and pair != versions:
            raise ValueError(f"mixed baselines in {path}")
        versions = pair
        config = {k: data[k] for k in ("radix", "numpy", "platform", "backend", "fma", "repeats", "blas")}
        config["previous_python"] = data.get("previous_python")
        config["gemm"] = data.get("gemm")
        config["batch_ms"] = data.get("batch_ms")
        if configs.setdefault(threads, config) != config or data["seed"] in seeds[threads]:
            raise ValueError(f"unmatched environment or repeated seed in {path}")
        seeds[threads].add(data["seed"])
        seen = set()
        for row in data["results"]:
            key = (row["bits"], row["op"], row["n"])
            if key in seen or not row["median_ns"]:
                raise ValueError(f"duplicate or missing case in {path}")
            seen.add(key)
            dispersion = {}
            for name, value in row["median_ns"].items():
                batches = row["samples_ns"][name]
                if value <= 0 or len(batches) != data["repeats"] or value != median(batches):
                    raise ValueError(f"invalid sample in {path}")
                dispersion[name] = median(abs(t - value) for t in batches)
            deviations[(threads, *key)].append(dispersion)
            groups[(threads, *key)].append(row["median_ns"])
        if not seen or (cases is not None and seen != cases):
            raise ValueError(f"inconsistent set of cases in {path}")
        cases = seen
    if len({frozenset(v) for v in seeds.values()}) != 1:
        raise ValueError("each thread limit must use the same seeds")
    baseline_name, candidate_name, older_name, prior_name = versions
    previous_python = baseline_name + '_python'
    pairs = ((baseline_name, candidate_name), ("numpy", "python"), (previous_python, "python"),
             ("openblas", candidate_name), ("mkl", candidate_name))
    if prior_name:
        pairs += ((prior_name, candidate_name),)
    if older_name:
        pairs += ((older_name, candidate_name),)
    for (threads, bits, op, n), runs in groups.items():
        record = dict(threads=threads, bits=bits, op=op, n=n, seeds=len(runs), inputs=distribution)
        for name in (baseline_name, candidate_name, prior_name, older_name, previous_python,
                     "python", "numpy", "openblas", "mkl"):
            if name in runs[0]:
                record[name + "_us"] = median(r[name] for r in runs) / 1000
        for baseline, candidate in pairs:
            if baseline in runs[0]:
                record["vs_" + baseline] = median(r[baseline] / r[candidate] for r in runs)
        # Keep each seed's dispersion paired with its own median. Pooling
        # batches would mix input-dependent costs with scheduling noise.
        spreads = deviations[(threads, bits, op, n)]
        for name in runs[0]:
            record[name + "_mad_us"] = median(d[name] for d in spreads) / 1000
            record[name + "_mad_percent"] = median(
                100 * d[name] / run[name] for d, run in zip(spreads, runs, strict=True)
            )
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(summarize(args.reports))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "matched cases")


if __name__ == "__main__":
    main()
