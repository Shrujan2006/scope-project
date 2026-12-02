import json

import pytest

from common.cache import Checkpoint, LLMCache, cache_key
from common.llm import BudgetExceeded, CachedLLM, MockBackend
from common.models import ModelSpec, UnpinnedModelError

SHA = "a" * 40


def test_cache_key_depends_on_every_part():
    base = cache_key("m", SHA, "prompt", {"temperature": 0.0})
    assert base == cache_key("m", SHA, "prompt", {"temperature": 0.0})
    assert base == cache_key("m", SHA, "prompt", {"temperature": 0.0})
    assert base != cache_key("m2", SHA, "prompt", {"temperature": 0.0})
    assert base != cache_key("m", "b" * 40, "prompt", {"temperature": 0.0})
    assert base != cache_key("m", SHA, "prompt2", {"temperature": 0.0})
    assert base != cache_key("m", SHA, "prompt", {"temperature": 0.7})


def test_cache_key_ignores_param_order():
    assert cache_key("m", SHA, "p", {"a": 1, "b": 2}) == cache_key("m", SHA, "p", {"b": 2, "a": 1})


def test_cache_survives_restart(tmp_path):
    first = LLMCache(tmp_path, "m", SHA)
    assert first.get("p", {"t": 0}) is None
    first.put("p", {"t": 0}, {"text": "hello"})

    restarted = LLMCache(tmp_path, "m", SHA)  # a new process / session
    assert restarted.get("p", {"t": 0}) == {"text": "hello"}
    assert len(restarted) == 1


def test_cache_repairs_a_half_written_last_line(tmp_path):
    cache = LLMCache(tmp_path, "m", SHA)
    cache.put("one", None, {"text": "1"})
    path = cache.store.path
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "broken", "respon')  # session killed mid-write

    restarted = LLMCache(tmp_path, "m", SHA)
    assert restarted.get("one", None) == {"text": "1"}
    restarted.put("two", None, {"text": "2"})  # must start on a fresh line

    final = LLMCache(tmp_path, "m", SHA)
    assert final.get("two", None) == {"text": "2"}
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    assert sum(1 for ln in lines if _is_json(ln)) == 2


def _is_json(line):
    try:
        json.loads(line)
        return True
    except json.JSONDecodeError:
        return False


def test_cached_llm_only_calls_backend_once_per_prompt(tmp_path):
    spec = ModelSpec("m", "org/m", SHA, 7.0, "main")
    backend = MockBackend()
    llm = CachedLLM(spec, backend, tmp_path)
    first = llm.generate("hi", temperature=0.0)
    second = llm.generate("hi", temperature=0.0)
    assert first.text == second.text
    assert backend.calls == 1
    assert llm.stats["cache_hits"] == 1 and llm.stats["fresh_calls"] == 1

    # a new session reads the same cache and never touches its backend
    backend2 = MockBackend()
    again = CachedLLM(spec, backend2, tmp_path).generate("hi", temperature=0.0)
    assert again.text == first.text and backend2.calls == 0


def test_budget_counts_fresh_calls_only(tmp_path):
    spec = ModelSpec("m", "org/m", SHA, 7.0, "main")
    llm = CachedLLM(spec, MockBackend(), tmp_path, max_calls=2)
    llm.generate("a")
    llm.generate("b")
    llm.generate("a")  # cache hit, free
    with pytest.raises(BudgetExceeded):
        llm.generate("c")


def test_unpinned_model_is_refused_unless_synthetic(tmp_path):
    spec = ModelSpec("m", "org/m", "TODO_PIN_ON_DAY_1", 7.0, "main")
    with pytest.raises(UnpinnedModelError):
        CachedLLM(spec, MockBackend(), tmp_path)
    CachedLLM(spec, MockBackend(), tmp_path, synthetic=True)  # dry run is allowed


def test_checkpoint_resumes_where_it_stopped(tmp_path):
    path = tmp_path / "loop.jsonl"
    seen = []

    def work(item):
        seen.append(item)
        if item == 3:
            raise RuntimeError("session died")
        return {"value": item * 10}

    ckpt = Checkpoint(path)
    with pytest.raises(RuntimeError):
        ckpt.process([1, 2, 3, 4], work, id_fn=str)
    assert seen == [1, 2, 3]

    seen.clear()
    resumed = Checkpoint(path)  # restarted notebook
    rows = resumed.process(
        [1, 2, 3, 4], lambda i: (seen.append(i), {"value": i * 10})[1], id_fn=str
    )
    assert seen == [3, 4]  # items 1 and 2 were not recomputed
    assert [r["value"] for r in rows] == [10, 20, 30, 40]
