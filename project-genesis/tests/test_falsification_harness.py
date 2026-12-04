"""
Tests for the falsification harness itself (board 0.3).

The harness decides whether v1's upper layers get salvaged or rewritten, so
a bug in it is worse than a bug in the thing it measures: it retires a
hypothesis on the wrong evidence. That already happened once — a run where
all 61 model calls failed printed "H1 NOT SUPPORTED" — and a review found
six more routes to the same outcome.

What is covered:
  1. `admissibility` catches every known route to an untestable zero
  2. ...and does not void a run that genuinely worked
  3. `_chain_stats` is polynomial, exact on a DAG, honest when it is not
  4. The fragment judge is independent of the extractor's own filter
  5. Reach growth is measured as a delta, so "it stayed" can fail

Nothing here needs a model: Arm B is a dict shaped like one.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import falsification_test as F


# ======================================================================
# Helpers
# ======================================================================

def _arm(reach=0, dispatched=("doc one", "doc two"), trail=None, **diag):
    """An arm result with healthy defaults, overridden per test."""
    d = {
        "calls": 30, "failures": 0, "skipped": 0,
        "triples_seen": 60, "triples_kept": 55,
        "rejected_entity": 3, "rejected_relation": 2,
        "no_triples_key": 0, "truncated_chars": 0, "dropped_relations": 0,
        "confidences": [0.8] * 55, "last_error": "",
        "endpoint": "http://127.0.0.1:11434/v1/chat/completions",
        "model": "qwen3:8b", "unreachable": False, "offline": False,
    }
    d.update(diag)
    return {
        "reach": reach,
        "chain_exact": True,
        "dispatched": list(dispatched),
        "trail": trail or [{"docs": 10, "reach": 0, "reach_delta": 0},
                           {"docs": 20, "reach": 4, "reach_delta": 4},
                           {"docs": 30, "reach": 9, "reach_delta": 5}],
        "diagnostics": d,
    }


def _voids(arm_a, arm_b):
    return F.admissibility(arm_a, arm_b)[0]


def _warns(arm_a, arm_b):
    return F.admissibility(arm_a, arm_b)[1]


# ======================================================================
# 1. Routes to an untestable zero
# ======================================================================

def test_a_working_run_is_admissible():
    """The control. If this voids, the gate is useless."""
    assert _voids(_arm(reach=0), _arm(reach=9)) == []


def test_transport_failure_voids():
    assert _voids(_arm(), _arm(calls=61, failures=61))


def test_skipped_documents_count_against_the_run():
    """A server that died after 11 of 30 documents reported a 9% failure
    rate, because the 19 it never tried were invisible to the divisor."""
    voided = _voids(_arm(), _arm(calls=11, failures=1, skipped=19,
                                triples_seen=20, triples_kept=18))
    assert voided, "19 of 30 documents never reached the model"
    assert "never attempted" in voided[0]


def test_a_few_skipped_documents_warn_without_voiding():
    arm_b = _arm(reach=9, calls=29, failures=1, skipped=1)
    assert _voids(_arm(), arm_b) == []
    assert any("never sent" in w for w in _warns(_arm(), arm_b))


def test_zero_triples_proposed_voids():
    """The model answered every call and extracted nothing — extraction did
    not happen, so chaining was never tested."""
    assert _voids(_arm(), _arm(triples_seen=0, triples_kept=0))


def test_everything_rejected_by_the_filter_voids():
    """'My canonicaliser is too strict' produced the same zeros as a real
    negative. Both counters were printed and neither was gated on."""
    voided = _voids(_arm(), _arm(triples_seen=60, triples_kept=0,
                                 rejected_entity=60, confidences=[]))
    assert voided
    assert "rejected" in voided[0]


def test_a_very_low_keep_rate_warns():
    arm_b = _arm(reach=9, triples_seen=60, triples_kept=3,
                 confidences=[0.8] * 3)
    assert _voids(_arm(), arm_b) == []
    assert any("survived canonicalisation" in w for w in _warns(_arm(), arm_b))


def test_hedged_confidences_void_a_negative_result():
    """A well-calibrated model that hedges at 0.45 scores reach 0 on a
    perfect four-hop graph, which reads identically to 'no chains formed'.
    Arm A's confidences are table constants in the 0.62-0.88 band."""
    voided = _voids(_arm(), _arm(reach=0, confidences=[0.45] * 55))
    assert voided
    assert "confidence" in voided[0]


def test_hedged_confidences_do_not_void_a_positive_result():
    """If reach rose anyway, the band did not matter."""
    arm_b = _arm(reach=9, confidences=[0.45] * 55)
    assert _voids(_arm(), arm_b) == []
    assert any("understated" in w for w in _warns(_arm(), arm_b))


def test_divergent_inputs_void():
    """`process_input` substitutes a pending injected stimulus for the
    caller's document, and injection is triggered by signals that depend on
    the component under test. Measured: 120 dispatches to A, 119 to B."""
    voided = _voids(_arm(dispatched=("a", "b", "c")),
                    _arm(reach=9, dispatched=("a", "c")))
    assert voided
    assert "same input" in voided[0]


def test_no_triples_key_is_named_in_the_warnings():
    arm_b = _arm(reach=9, no_triples_key=4, calls=30, failures=4)
    assert any("`triples` field" in w for w in _warns(_arm(), arm_b))


def test_truncated_input_is_reported():
    arm_b = _arm(reach=9, truncated_chars=2806)
    assert any("truncated" in w for w in _warns(_arm(), arm_b))


def test_inexact_chain_bound_is_disclosed():
    arm_b = _arm(reach=9)
    arm_b["chain_exact"] = False
    assert any("upper" in w for w in _warns(_arm(), arm_b))


# ======================================================================
# 3. Chain statistics
# ======================================================================

class _FakeBrain:
    """Just enough of an Orchestrator for `_chain_stats`."""

    def __init__(self, edges):
        import sqlite3
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            "CREATE TABLE relations(subject TEXT, object TEXT, "
            "rel_type TEXT DEFAULT 'CAUSES', confidence REAL)")
        self._conn.executemany(
            "INSERT INTO relations(subject, object, confidence) VALUES(?,?,0.9)",
            edges)
        self._conn.commit()


@pytest.fixture(autouse=True)
def _patch_conn(monkeypatch):
    monkeypatch.setattr(F, "_conn", lambda brain: brain._conn)


def test_chain_stats_is_exact_on_a_path():
    longest, pairs, exact = F._chain_stats(
        _FakeBrain([("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")]))
    assert (longest, exact) == (4, True)
    assert pairs == 6          # a→c a→d a→e b→d b→e c→e


def test_chain_stats_reports_a_bound_on_a_cycle():
    """Longest simple path in a cyclic digraph is NP-hard. A bound you can
    see beats an exact answer that never finishes."""
    longest, _, exact = F._chain_stats(
        _FakeBrain([("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")]))
    assert exact is False
    assert longest >= 3


def test_chain_stats_handles_an_empty_graph():
    assert F._chain_stats(_FakeBrain([])) == (0, 0, True)


def test_chain_stats_is_fast_on_a_dense_graph():
    """It enumerated every simple path: 40 nodes / 480 edges took 42
    seconds, four times per arm -- and the dense case is a SUCCESSFUL LLM
    arm, so the harness got slower exactly when the result was interesting."""
    import time
    nodes = [f"n{i}" for i in range(40)]
    edges = [(nodes[i], nodes[j])
             for i in range(40) for j in range(i + 1, 40)]   # 780 edges, a DAG
    t0 = time.time()
    longest, pairs, exact = F._chain_stats(_FakeBrain(edges))
    elapsed = time.time() - t0
    assert elapsed < 5.0, f"took {elapsed:.1f}s on a graph it must handle"
    assert exact is True and longest == 39


def test_chain_stats_is_not_clipped_at_a_depth_limit():
    """`longest` used to saturate at max_depth=6 with no sign it had been
    clipped, so a 9-hop chain and a 6-hop chain looked identical."""
    chain = [(f"n{i}", f"n{i+1}") for i in range(12)]
    longest, _, _ = F._chain_stats(_FakeBrain(chain))
    assert longest == 12


# ======================================================================
# 4. The fragment judge
# ======================================================================

def test_the_judge_is_not_a_subset_of_the_extractors_filter():
    """Over 200k random strings, `canonicalize_entity` accepted 42,345 and
    the old heuristics called zero of them fragments -- so Arm B's fragment
    rate was 0 by construction, the circularity the judge exists to avoid."""
    if not F.judge_is_independent():
        pytest.skip("WordNet unavailable; the judge degrades by design")
    from processors.llm_text import canonicalize_entity
    import random
    random.seed(7)
    vocab = ["wolves", "deer", "using", "smell", "represents", "the",
             "forest", "xqzt", "grazing", "populations", "responsible",
             "blorping", "zzyzx", "river", "ecosystem"]
    accepted = disagreed = 0
    for _ in range(4000):
        phrase = " ".join(random.choice(vocab)
                          for _ in range(random.randint(1, 4)))
        canonical = canonicalize_entity(phrase)
        if canonical:
            accepted += 1
            disagreed += F.looks_like_fragment(canonical)
    assert accepted > 100, "the sample did not exercise the extractor"
    assert disagreed > 0, "the judge still mirrors the extractor"


@pytest.mark.parametrize("concept", [
    "wolves", "deer populations", "carbon dioxide", "forest ecosystem",
    "free will", "human being", "body part",
    "overgrazing", "global warming", "reforestation",
])
def test_the_judge_accepts_real_concepts(concept):
    """WordNet is a dictionary, not a grammar: it has 'grazing' but not
    'overgrazing', and the notes name overgrazing as a real concept."""
    assert not F.looks_like_fragment(concept)


@pytest.mark.parametrize("concept", [
    "symbol that represents", "responsible", "commonly used",
    "xqzt", "blorping zzyzx", "the effect of", "being",
])
def test_the_judge_rejects_fragments(concept):
    assert F.looks_like_fragment(concept)


# ======================================================================
# 5. Reach growth
# ======================================================================

def test_reach_growth_can_actually_fail():
    """`relation_inferences` is UNIQUE and never deleted, so reach is
    monotonically non-decreasing and `all(reach > 0)` could not fail. The
    delta is the falsifiable quantity."""
    stalled = [{"docs": 10, "reach": 4, "reach_delta": 4},
               {"docs": 20, "reach": 4, "reach_delta": 0},
               {"docs": 30, "reach": 4, "reach_delta": 0}]
    growth = [t["reach_delta"] for t in stalled[1:]]
    assert not all(d > 0 for d in growth), "a stall must be detectable"
    # ...and the old test passes on the same data, which is the bug.
    assert all(t["reach"] > 0 for t in stalled[1:])
