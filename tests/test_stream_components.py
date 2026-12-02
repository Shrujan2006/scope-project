import numpy as np
import pytest

from common.synthetic import make_synthetic_tasks
from stream1.graph import affected_by, build_dependency_graph, provenance_counts
from stream1.methods import all_tests_affected, random_baseline
from stream2.methods import curve_area, token_likelihood_risk
from stream3.rankers import coverage_k, full_suite, info_gain_k, random_k, recent_failed_k
from stream4.memory import ErrorMemory, classify_error, corrected_probability

FILES = {
    "pkg/a.py": "def f():\n    return g()\n\ndef g():\n    return 1\n",
    "pkg/b.py": "from pkg.a import f\n\ndef h():\n    return f()\n\ndef k(x):\n    return x.g()\n",
}


# ----------------------------------------------------------------------------- stream 1
def test_graph_tags_observed_and_inferred_edges():
    graph = build_dependency_graph(FILES)
    assert graph.edges["pkg.a.f", "pkg.a.g"]["provenance"] == "observed"  # same-module call
    assert graph.edges["pkg.b", "pkg.a"]["provenance"] == "observed"  # import statement
    assert graph.edges["pkg.b.h", "pkg.a.f"]["provenance"] == "observed"  # explicit from-import
    assert graph.edges["pkg.b.k", "pkg.a.g"]["provenance"] == "inferred"  # attribute call by name
    assert provenance_counts(graph) == {"observed": 3, "inferred": 1}


def test_affected_by_degrades_provenance_along_inferred_paths():
    graph = build_dependency_graph(FILES)
    result = affected_by(graph, ["pkg.a.g"])
    assert result["pkg.a.f"] == "observed"
    assert result["pkg.b.h"] == "observed"  # h -> f -> g, all observed
    assert result["pkg.b.k"] == "inferred"  # k -> g only through a name-matched edge


def test_graph_skips_unparseable_files():
    graph = build_dependency_graph({"bad.py": "def (:\n", "ok.py": "def f():\n    pass\n"})
    assert "ok.f" in graph and "bad" not in graph


def test_stream1_trivial_baselines():
    task = make_synthetic_tasks(1, 6, seed=0)[0]
    assert set(all_tests_affected(task).values()) == {1.0}
    probs = random_baseline(task, np.random.default_rng(0))
    assert set(probs) == set(task.tests) and all(0 <= v <= 1 for v in probs.values())


# ----------------------------------------------------------------------------- stream 2
def test_token_likelihood_risk_is_higher_for_lower_likelihood():
    tasks = make_synthetic_tasks(2, 5, seed=0)
    low, high = sorted(tasks, key=lambda t: t.token_logprob)
    assert token_likelihood_risk(low) > token_likelihood_risk(high)


def test_curve_area_of_perfect_and_inverted_ranking():
    dangerous = np.array([1, 1, 0, 0])
    assert curve_area(dangerous, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(1.0)
    assert curve_area(dangerous, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(0.0)


# ----------------------------------------------------------------------------- stream 3
def test_rankers_return_a_permutation_of_the_tests():
    task = make_synthetic_tasks(1, 12, seed=1)[0]
    rankings = [
        full_suite(task),
        random_k(task, np.random.default_rng(0)),
        coverage_k(task),
        recent_failed_k(task),
    ]
    for ranking in rankings:
        assert sorted(ranking) == sorted(task.tests)


def test_coverage_ranking_puts_covering_tests_first():
    task = make_synthetic_tasks(1, 15, seed=2)[0]
    changed = {s.symbol for s in task.changed_symbols}
    ranking = coverage_k(task)
    scores = [len(changed & set(task.coverage[t])) for t in ranking]
    assert scores == sorted(scores, reverse=True)


def test_info_gain_is_an_explicit_todo():
    with pytest.raises(NotImplementedError):
        info_gain_k(make_synthetic_tasks(1, 5)[0])


# ----------------------------------------------------------------------------- stream 4
def test_error_classes():
    assert classify_error(0.9, 1) == "true_positive"
    assert classify_error(0.2, 1) == "false_negative"
    assert classify_error(0.8, 0) == "false_positive"
    assert classify_error(0.1, 0) == "true_negative"


def test_memory_modes_filter_episodes():
    memory = ErrorMemory()
    memory.add("t1", "r1", "null guard none", 0.1, 1)  # false_negative (an error)
    memory.add("t2", "r1", "null guard optional", 0.9, 1)  # true_positive (a success)
    assert len(memory) == 2
    assert {e.task_id for e in memory.search("null guard", mode="full")} == {"t1", "t2"}
    assert {e.task_id for e in memory.search("null guard", mode="errors_only")} == {"t1"}
    assert {e.task_id for e in memory.search("null guard", mode="successes_only")} == {"t2"}
    assert memory.search("null guard", mode="none") == []
    assert {e.task_id for e in memory.search("null guard", mode="full", exclude_repo="r1")} == set()


def test_retrieval_returns_the_most_similar_episode_first():
    memory = ErrorMemory()
    memory.add("a", "r", "rename docstring typo comment", 0.5, 0)
    memory.add("b", "r", "null guard none optional", 0.5, 1)
    top = memory.search("guard none null", k=1)[0]
    assert top.task_id == "b"


def test_shuffled_mode_keeps_episodes_but_permutes_outcomes():
    memory = ErrorMemory()
    for i in range(10):
        memory.add(f"t{i}", "r", f"word{i} common", 0.5, int(i < 5))
    original = sorted(e.outcome for e in memory.search("common", k=10, mode="full"))
    shuffled = sorted(e.outcome for e in memory.search("common", k=10, mode="shuffled"))
    assert original == shuffled  # same multiset of outcomes, just reassigned


def test_corrected_probability_shifts_by_mean_residual():
    memory = ErrorMemory()
    memory.add("t", "r", "x", 0.2, 1)  # residual +0.8
    neighbours = memory.search("x", k=1)
    assert corrected_probability(0.5, neighbours, alpha=0.5) == pytest.approx(0.9)
    assert corrected_probability(0.5, [], alpha=0.5) == 0.5
    assert corrected_probability(0.9, neighbours, alpha=1.0) == 1.0  # clipped
