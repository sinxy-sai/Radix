"""Compare call costs on contiguous arrays in two isolated Python installations.

Pass Python executables with the two Radix versions installed. The baseline may
instead be a directory containing an unpacked wheel, using the current NumPy.
The controller interleaves batches. Setup and IPC are outside the timer.
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns


def worker():
    import numpy as np
    import radix

    print(json.dumps([radix.__version__, np.__version__, radix.linalg.gemm_backend(),
                      radix.linalg.thread_limit()]), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if isinstance(request, list):
            op, bits, n, seed = request
            rng = np.random.default_rng(seed + n if op == "depth" else seed)
            dtype = np.float32 if bits == 32 else np.float64
            if op == "depth":
                a, b = rng.standard_normal((128, n)), rng.standard_normal((n, 128))
                op = "matmul"
            else:
                matrix = op in ("matvec", "matmul")
                a = rng.uniform(-1, 1, (n, n) if matrix else n).astype(dtype)
                b = rng.uniform(-1, 1, (n, n) if op == "matmul" else n).astype(dtype)
            data = (a,) if op in ("sum", "norm") else (a, b)
            fn = getattr(radix.linalg, op)
            result = np.asarray(fn(*data))
            answer = [result.shape, result.dtype.str, result.tobytes().hex()]
        else:
            count = request or 2048
            begin = perf_counter_ns()
            for _ in range(count):
                fn(*data)
            answer = (perf_counter_ns() - begin) / count
        print(json.dumps(answer), flush=True)


def start(stack, executable, threads=1):
    script = str(Path(__file__).resolve())
    if executable.is_dir():
        import numpy as np
        code = "import sys,runpy;sys.path[:0]=sys.argv[1:3];sys.argv=sys.argv[3:];runpy.run_path(sys.argv[0],run_name='__main__')"
        cmd = [sys.executable, "-I", "-S", "-B", "-c", code, str(executable.resolve()),
               str(Path(np.__file__).resolve().parents[1])]
    else:
        cmd = [str(executable.resolve()), "-B"]
    proc = stack.enter_context(subprocess.Popen(
        [*cmd, script, "--worker"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "RADIX_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}))
    stack.callback(proc.stdin.close)
    return proc, json.loads(proc.stdout.readline())


def ask(proc, msg):
    print(json.dumps(msg), file=proc.stdin, flush=True)
    return json.loads(proc.stdout.readline())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--current", type=Path, default=Path(sys.executable))
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rows = []
    order = random.Random(args.seed)
    with ExitStack() as stack:
        old, before = start(stack, args.baseline)
        new, after = start(stack, args.current)
        if before[1:] != after[1:] or before[3] != 1:
            raise ValueError((before, after))
        for bits in (32, 64):
            for op in ("sum", "dot", "norm", "matvec", "matmul"):
                for n in (4, 8, 16):
                    case = [op, bits, n, args.seed]
                    if ask(old, case) != ask(new, case):
                        raise ArithmeticError(case)
                    ask(old, None)
                    ask(new, None)
                    samples = {old: [], new: []}
                    for _ in range(13):
                        for proc in order.sample([old, new], 2):
                            samples[proc].append(ask(proc, None))
                    rows.append(dict(op=op, bits=bits, n=n, baseline_ns=samples[old],
                                     current_ns=samples[new],
                                     speedup=median(samples[old]) / median(samples[new])))
    args.json.parent.mkdir(exist_ok=True, parents=True)
    args.json.write_text(json.dumps(dict(baseline=before, candidate=after, seed=args.seed,
                                         calls=2048, results=rows), indent=2) + "\n")
    print(before, after, len(rows), "cases, median speedup", median(r["speedup"] for r in rows))


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        main()
