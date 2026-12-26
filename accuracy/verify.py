"""Run quick checks, a kernel-specific suite or full release validation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def driver(build):
    name = "radix_compare.exe" if os.name == "nt" else "radix_compare"
    for directory in (build / "benchmarks/Release", build / "benchmarks"):
        if (directory / name).is_file():
            return directory / name
    raise FileNotFoundError(f"build {name} in {build} with RADIX_BUILD_BENCHMARKS=ON")


def run(*args, **env):
    print("+", *args, *env, flush=True)
    subprocess.run(args, check=True, env={**os.environ, **env})


def verify(tier, build, out, group):
    python = sys.executable
    if tier == "focus" and group == "linalg":
        run("ctest", "--test-dir", build, "-C", "Release", "-L", "linalg",
            "--no-tests=error", "--output-on-failure")
        run(python, "-m", "pytest", "-q", "tests/python/test_linalg.py")
        run(python, "-m", "accuracy.linalg", "--backend", "--json", out / "linalg.json")
        print(f"linalg passed ({out})", flush=True)
        return
    native = driver(build)
    no_fma = {"RADIX_DISABLE_FMA": "1"}
    groups = (group,) if tier == "focus" else ("power", "trig")
    if tier != "focus":
        run("ctest", "--test-dir", build, "-C", "Release", "--no-tests=error", "--output-on-failure")
        tests = ["tests/python"]
        if tier == "full":
            tests.extend(["accuracy/test_check.py", "accuracy/test_extended.py"])
        run(python, "-m", "pytest", "-q", *tests)
        if tier == "full":
            run(python, "-m", "accuracy.installed", "--build", build)
            run(python, "-m", "accuracy.linalg", "--samples", "1024", "--backend",
                "--json", out / "linalg.json")
    else:
        selected = ("power or log_cell or short_log or exp_centers" if group == "power" else
                    "trig or rotation or angle or inverse or reduction")
        run(python, "-m", "pytest", "-q", "accuracy/test_check.py", "-k",
            f"analytic_bounds or fast_paths or {selected}")

    def rounding(name, *options, **env):
        run(python, "-m", "accuracy.rounding", "--native", native, *options,
            "--json", out / f"{name}.json", **env)

    for name in groups:
        edges = "--power-edges" if name == "power" else "--edges"
        rounding(f"{name}-edges", edges)
        if tier != "quick":
            samples, keep = (8192, 32) if tier == "focus" else (131072, 128)
            rounding(name, f"--{name}", "--samples", str(samples), "--keep", str(keep), "--seed", "1747")
        if tier == "full":
            rounding(f"{name}-edges-portable", edges, **no_fma)

    if tier == "full":
        run(python, "-m", "pytest", "-q", "tests/python", RADIX_DISABLE_SIMD="1")
        for label, samples, seed, env in (("normal", 4096, 2026, {}), ("stress", 32000, 728, {}),
                                           ("stress-portable", 8192, 830, no_fma)):
            report = out / f"{label}.json"
            stress = ["--stress"] if label != "normal" else []
            run(python, "-m", "benchmarks.compare", "--native", native, "--quick", *stress,
                "--samples", str(samples), "--seed", str(seed), "--json", report, **env)
            # Also reject stale binaries and a silently disabled fallback test.
            import radix
            data = json.loads(report.read_text(encoding="utf-8"))
            if data["version"] != radix.__version__:
                raise RuntimeError(f"{native} and Python package versions differ")
            if env and data["fma"]:
                raise RuntimeError("FMA still active in the portable test")
            if not data["results"]:
                raise RuntimeError("empty accuracy report")
            for row in data["results"]:
                if row["batch_differences"]:
                    raise ArithmeticError(f"{label} {row['op']}: scalar/array mismatch")
                for path in ("radix", "batch"):
                    if row[path]["inexact"] or row[path]["special_errors"]:
                        raise ArithmeticError(f"{label} {row['bits']} {row['op']} {path}: {row[path]}")
    print(f"{tier} passed ({out})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("quick", "focus", "full"), nargs="?", default="quick")
    parser.add_argument("--group", choices=("power", "trig", "linalg"), help="kernel group for focus (default power)")
    parser.add_argument("--build", type=Path, default=Path("build/native"))
    parser.add_argument("--out", type=Path, default=Path("build/reports"))
    args = parser.parse_args()
    if args.group and args.tier != "focus":
        parser.error("--group is only available for focus")
    group = args.group or "power"
    folder = f"focus-{group}" if args.tier == "focus" else args.tier
    verify(args.tier, args.build, args.out / folder, group)


if __name__ == "__main__":
    main()
