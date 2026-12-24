"""Build external clients against a clean installation of the selected CMake build."""

import argparse
from pathlib import Path
import subprocess
import tempfile


def verify_install(build):
    build = build.resolve()
    cache = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        cache[key.split(":")[0]] = value
    options = ["-G", cache["CMAKE_GENERATOR"]]
    for key, flag in [("CMAKE_GENERATOR_PLATFORM", "-A"), ("CMAKE_GENERATOR_TOOLSET", "-T")]:
        if cache.get(key):
            options.extend([flag, cache[key]])
    if not cache["CMAKE_GENERATOR"].startswith("Visual Studio"):
        options.append(f"-DCMAKE_CXX_COMPILER={cache['CMAKE_CXX_COMPILER']}")

    # A previous install may still have headers that the current package omitted.
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        prefix = Path(tmp) / "install"
        client = Path(tmp) / "client"
        source = Path(__file__).resolve().parents[1] / "tests/consumer"
        subprocess.run(["cmake", "--install", build, "--config", "Release", "--prefix", prefix],
                       check=True)
        subprocess.run(["cmake", "-S", source, "-B", client, *options, "-DCMAKE_BUILD_TYPE=Release",
                        f"-DRadix_DIR={prefix / 'lib/cmake/Radix'}"], check=True)
        subprocess.run(["cmake", "--build", client, "--config", "Release", "--parallel", "1"],
                       check=True)
        subprocess.run(["ctest", "--test-dir", client, "-C", "Release", "--no-tests=error",
                        "--output-on-failure"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/native"))
    verify_install(parser.parse_args().build)
