"""Balance the order of two native GEMM builds in ABBA and BAAB blocks."""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median

from .linalg_compare import bridge, inputs, native_time


def paired(runners, count, blocks, rng):
    for fn in runners:
        fn(2 * count)
    order = [0, 1] * (blocks // 2)
    rng.shuffle(order)
    samples = [[], []]
    ratios = []
    for first in order:
        for j in (first, 1 - first, 1 - first, first):
            samples[j].append(runners[j](count))
        ratios.append(sum(samples[0][-2:]) / sum(samples[1][-2:]))
    times = [median(s) for s in samples]
    spread = [100 * median(abs(t - mid) for t in s) / mid for s, mid in zip(samples, times)]
    return dict(iterations=count, order=order, samples_ns=samples, median_ns=times,
                mad_percent=spread, speedup=median(ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "current", "json"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 731, 419])
    sizes = parser.add_mutually_exclusive_group(required=True)
    sizes.add_argument("--gemm", nargs="+", type=int)
    sizes.add_argument("--depth", nargs="+", type=int)
    args = parser.parse_args()
    if not 1 <= args.threads <= 32 or args.blocks < 2 or args.blocks % 2:
        parser.error("invalid thread limit or odd/nonpositive block count")
    if min(args.gemm or args.depth) < 1:
        parser.error("dimensions must be positive")
    os.environ.update(RADIX_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1")
    import numpy as np
    op = "depth" if args.depth else "matmul"
    libs = [bridge(path, args.depth) for path in (args.baseline, args.current)]
    args.json.parent.mkdir(parents=True, exist_ok=True)
    report = dict(threads=args.threads, blocks=args.blocks, op=op, results=[])
    for seed in args.seeds:
        for n in args.gemm or args.depth:
            for kind in (["normal"] if args.depth else ["uniform", "normal"]):
                a, b, out = inputs(np, op, n, np.float64, seed, kind)
                runners = [native_time(lib, op, n, a, b, out) for lib in libs]
                if runners[0](0).tobytes() != runners[1](0).tobytes():
                    raise ArithmeticError((seed, n, kind))
                # A common repeat count keeps both builds equally exposed
                # to worker wake-up, allocation and frequency changes.
                count = max(1, round(8e6 / min(fn(1) for fn in runners)))
                data = paired(runners, count, args.blocks, random.Random(seed + n))
                report["results"].append(dict(seed=seed, n=n, distribution=kind, **data))
                print(seed, n, kind, round(data["speedup"], 3), flush=True)
                args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
