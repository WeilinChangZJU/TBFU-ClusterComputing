import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("TBFU_WORK", ROOT / "work")).resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True


def setup():
    os.environ.update(
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ["TBFU_WORK"] = str(WORK)
    for key, folder in (("TBFU_RAW_DIR", "raw"), ("TBFU_DATA_CACHE", "cache")):
        os.environ[key] = str(Path(os.environ.get(key, WORK / folder)).resolve())
    if not __debug__:
        raise RuntimeError("Run without optimization flags")


def execute(script, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)], check=True, cwd=ROOT)


def build(summary, output):
    source = ROOT / "results"
    if summary is not None:
        summary = summary.resolve()
        if (summary / "summary" / "coverage.json").is_file():
            summary = summary / "summary"
        stats = WORK / "statistics" / summary.parent.name / summary.name
        source = output / "results"
        execute("analysis/aggregate.py", summary, stats)
        execute("analysis/compact.py", summary, stats, "--output", source)
    for script in ["tables", "plots"]:
        execute("analysis/" + script + ".py", "--results", source, "--output", output)


def main():
    setup()
    parser = argparse.ArgumentParser(
        description="Rebuild the published tables and plots from the included statistics by default."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", action="store_true", help="Generate the smoke and formal job grids.")
    group.add_argument(
        "--smoke",
        action="store_true",
        help="Validate all experiment stages with held-out training examples on CUDA.",
    )
    group.add_argument(
        "--train",
        action="store_true",
        help="Run verified smoke tests, the full CUDA experiment and analysis.",
    )
    group.add_argument(
        "--aggregate",
        type=Path,
        metavar="SUMMARY",
        help="Analyze a completed formal run and redraw its results.",
    )
    parser.add_argument(
        "--download", action="store_true", help="Prepare verified inputs before --smoke or --train."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    if args.download and not (args.smoke or args.train):
        parser.error("--download requires --smoke or --train")
    if args.plan:
        from fv4.run import printplan

        printplan()
        return
    if args.smoke or args.train:
        if args.download:
            execute("prepare.py", "--download")
        from fv4.run import main as run

        folder = run(["--smoke" if args.smoke else "--confirm-formal"])
        if args.smoke:
            return
        if folder is None:
            raise RuntimeError("No verified formal run")
        build(folder, args.output.resolve())
    else:
        build(args.aggregate, args.output.resolve())


if __name__ == "__main__":
    main()
