"""Command line: ``uv run aspective-bench {list,fetch,run,verify,standards,report,check}``."""

import argparse
import sys

from . import datasets, report, runner
from .specs import BENCHMARKS, BY_NAME, STANDARDS
from .suites import SUITES


def _select(names):
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        sys.exit(f"unknown benchmark(s) {unknown}; see `uv run aspective-bench list`")
    return [BY_NAME[n] for n in names] if names else BENCHMARKS


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aspective-bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list benchmarks and suites")
    p = sub.add_parser("fetch", help="download every dataset into the cache")
    p.add_argument("suites", nargs="*")
    p = sub.add_parser("run", help="run benchmarks and save their results")
    p.add_argument("names", nargs="*", help="benchmarks to run (default: all)")
    p.add_argument("-j", "--n-jobs", type=int, default=-1)
    p.add_argument("--quick", action="store_true",
                   help="4 datasets, 3 folds, print only: checks that a new spec works")
    p = sub.add_parser("verify", help="replay candidates and re-stamp results that reproduce exactly")
    p.add_argument("names", nargs="*", help="benchmarks to verify (default: all stale ones)")
    p.add_argument("--fraction", type=float, default=0.5,
                   help="share of each suite to replay, fastest datasets first (default: 0.5)")
    p.add_argument("-j", "--n-jobs", type=int, default=-1)
    p = sub.add_parser("standards", help="run the standard methods shown in the leaderboards")
    p.add_argument("suites", nargs="*", help="suites to run them on (default: all)")
    p.add_argument("-j", "--n-jobs", type=int, default=-1)
    sub.add_parser("report", help="write bench/RESULTS.md from the saved results")
    sub.add_parser("check", help="exit 1 unless every benchmark is fresh and passes the gate")
    args = parser.parse_args(argv)

    if args.command == "list":
        for b in BENCHMARKS:
            print(f"{b.name:22} {b.candidate_label} vs {', '.join(b.predecessors)} on {b.suite} ({b.metric})")
        print()
        for s in SUITES.values():
            print(f"{s.name:22} {s.description}")
    elif args.command == "fetch":
        for name in args.suites or list(SUITES):
            suite = SUITES[name]
            for d in suite.datasets:
                print(name, d, datasets.describe(suite.source, d, suite.task, suite.max_samples))
    elif args.command == "run":
        summaries = runner.run(_select(args.names), n_jobs=args.n_jobs, quick=args.quick)
        for s in summaries:
            if args.quick:
                print(report.section(s))
            else:
                print(f"saved {runner.save(s)}")
        if not args.quick:
            main(["report"])
    elif args.command == "verify":
        results = runner.load_results()
        chosen = _select(args.names) if args.names else [
            b for b in BENCHMARKS if b.name in results and results[b.name]["fingerprint"] != b.fingerprint()]
        mismatched = runner.verify(chosen, fraction=args.fraction, n_jobs=args.n_jobs)
        main(["report"])
        return 1 if mismatched else 0
    elif args.command == "standards":
        chosen = [b for b in STANDARDS if not args.suites or b.suite in args.suites]
        for s in runner.run(chosen, n_jobs=args.n_jobs):
            print(f"saved {runner.save(s, standards=True)}")
        main(["report"])
    elif args.command == "report":
        path = runner.BENCH_DIR / "RESULTS.md"
        results = list(runner.load_results().values())
        path.write_text(report.render(results, runner.load_standards()))
        print(f"wrote {path}")
        docs = runner.BENCH_DIR.parent / "docs" / "models.md"
        docs.write_text(report.render_catalog(results))
        print(f"wrote {docs}")
    elif args.command == "check":
        return runner.main_check(BENCHMARKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
