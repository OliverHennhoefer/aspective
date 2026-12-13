"""The benchmark gate: every public estimator must be benchmarked and pass.

This reads the committed results in ``bench/results`` and runs no model,
so it is fast and offline. Running the benchmarks themselves is a separate,
local step (``uv run aspective-bench run``).
"""

import inspect

import pytest
from sklearn.base import BaseEstimator

import aspective.anomaly
import aspective.discriminant_analysis
import aspective.ensemble
import aspective.linear_model
import aspective.naive_bayes
import aspective.neighbors
import aspective.svm
import aspective.tree
from aspective_bench import runner
from aspective_bench.protocol import _estimator_classes
from aspective_bench.specs import BENCHMARKS, COVERED_BY

MODULES = [aspective.anomaly, aspective.discriminant_analysis, aspective.ensemble,
           aspective.linear_model, aspective.naive_bayes, aspective.neighbors, aspective.svm,
           aspective.tree]

PUBLIC_ESTIMATORS = sorted(
    {obj for m in MODULES for obj in vars(m).values()
     if inspect.isclass(obj) and issubclass(obj, BaseEstimator) and obj.__name__ in m.__all__},
    key=lambda c: c.__name__,
)


@pytest.mark.parametrize("cls", PUBLIC_ESTIMATORS, ids=lambda c: c.__name__)
def test_every_estimator_has_a_benchmark(cls):
    covered = set().union(*(_estimator_classes(b.candidate[1]()) for b in BENCHMARKS))
    assert cls in covered or cls.__name__ in COVERED_BY, (
        f"{cls.__name__} has no benchmark: add one to bench/src/aspective_bench/specs.py"
    )


@pytest.mark.parametrize("bench", BENCHMARKS, ids=lambda b: b.name)
def test_benchmark_passes_gate(bench):
    problems = runner.check([bench])
    assert not problems, problems[0]


def test_catalog_lists_every_benchmark_and_is_rendered():
    from pathlib import Path

    from aspective_bench import report
    from aspective_bench.catalog import ENTRIES

    included = {e.benchmark for e in ENTRIES if e.status == "included"}
    assert included == {b.name for b in BENCHMARKS}, "update bench/src/aspective_bench/catalog.py"
    page = Path(runner.BENCH_DIR).parent / "docs" / "models.md"
    expected = report.render_catalog(list(runner.load_results().values()))
    assert page.read_text() == expected, "docs/models.md is stale; run `uv run aspective-bench report`"
