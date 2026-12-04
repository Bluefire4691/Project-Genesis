"""
Contract tests for the backend abstraction — no model required.

These are layer 1 of the testing strategy: fast, deterministic, covering the
orchestration logic and the portability invariants. They must stay runnable
on a machine with no GPU and no llama-server.

One test below deliberately constructs the trust-namespace join that
`tools/lint_vendor_strings.py` forbids, as a fixture proving the linter
detects it. Its escape marker is line-scoped and sits on that line: a
marker here in the docstring used to disable the check for this entire
file, so a genuine violation added anywhere in it was invisible.
"""

from __future__ import annotations

import os
import subprocess
import sys
from unittest import mock
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from genesis.backends.base import (          # noqa: E402
    BackendRegistry, BackendUnavailable, Capabilities, ContextOverflow,
    Message, ModelNotFound, SamplingParams,
)
from genesis.backends.fake import (          # noqa: E402
    FakeEmbedding, FakeLLM, FakeReranker, FakeTrainer, UnavailableLLM,
)
from genesis.backends import probe as probe_mod   # noqa: E402


# ── SamplingParams validation ────────────────────────────────────────────────

def test_sampling_params_rejects_bad_values():
    with pytest.raises(ValueError):
        SamplingParams(max_tokens=0)
    with pytest.raises(ValueError):
        SamplingParams(temperature=-1)
    with pytest.raises(ValueError):
        SamplingParams(top_p=0.0)


def test_sampling_params_is_frozen():
    p = SamplingParams()
    with pytest.raises(Exception):
        p.temperature = 1.5          # type: ignore[misc]


# ── LLM contract ─────────────────────────────────────────────────────────────

def test_fake_llm_is_deterministic():
    a, b = FakeLLM(), FakeLLM()
    msgs = [Message(role="user", content="wolves hunt deer in packs")]
    assert a.generate(msgs) == b.generate(msgs)


def test_scripted_response():
    llm = FakeLLM(responses={"capital of France": "Paris"})
    out = llm.generate([Message(role="user", content="the capital of France?")])
    assert out == "Paris"


def test_context_overflow_is_typed_not_generic():
    llm = FakeLLM(context_length=10)
    with pytest.raises(ContextOverflow) as exc:
        llm.generate([Message(role="user", content=" ".join(["word"] * 500))])
    assert exc.value.limit == 10
    assert exc.value.requested > 10


def test_health_returns_false_rather_than_raising():
    assert FakeLLM().health() is True
    assert UnavailableLLM().health() is False       # must not raise


def test_token_counting_is_available_without_importing_a_tokenizer():
    llm = FakeLLM()
    assert llm.count_tokens("one two three") == 3
    # Empty text is ZERO tokens. The `or [0]` fallback made this 1, and this
    # assertion used to enshrine that as "never zero-length" -- so
    # count_tokens("") and count_tokens("!!! ???") both reported 1 and every
    # budget built on them was off by one.
    assert llm.count_tokens("") == 0
    assert llm.count_tokens("!!! ???") == 0


def test_the_fake_seed_distinguishes_zero_from_unset():
    """`params.seed or 0` made seed=0 and seed=None identical, so a test
    pinning seed=0 could not detect that the seed was being ignored."""
    llm = FakeLLM()
    prompt = [Message(role="user", content="generate something varied please")]
    a = llm.generate(prompt, SamplingParams(seed=0, max_tokens=12))
    b = llm.generate(prompt, SamplingParams(seed=7, max_tokens=12))
    assert a != b, "different seeds must produce different output"
    again = llm.generate(prompt, SamplingParams(seed=0, max_tokens=12))
    assert a == again, "the same seed must be reproducible"


def test_stream_defaults_to_single_yield():
    llm = FakeLLM(responses={"x": "hello world"})
    assert list(llm.generate_stream([Message(role="user", content="x")])) == ["hello world"]


# ── Embedding contract ───────────────────────────────────────────────────────

def test_embeddings_are_normalized_and_shaped():
    emb = FakeEmbedding(dim=32)
    vecs = emb.embed(["alpha beta", "gamma"], kind="doc")
    assert vecs.shape == (2, 32)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_embeddings_have_real_geometry():
    """Similar texts must be closer — otherwise retrieval tests are vacuous."""
    emb = FakeEmbedding(dim=128)
    v = emb.embed(["wolves hunt deer",
                   "wolves hunt elk",
                   "quantum chromodynamics lattice"])
    assert float(v[0] @ v[1]) > float(v[0] @ v[2])


def test_query_and_doc_encodings_differ():
    emb = FakeEmbedding(dim=32)
    q = emb.embed(["rivers"], kind="query")
    d = emb.embed(["rivers"], kind="doc")
    assert not np.allclose(q, d)


def test_empty_embed_returns_empty_array():
    emb = FakeEmbedding(dim=16)
    assert emb.embed([]).shape[0] == 0


def test_embedder_exposes_stable_model_id():
    """Stored with every vector so a future migration knows what made it."""
    assert FakeEmbedding().model_id == "fake-embed-v1"


# ── Rerank + trainer contracts ───────────────────────────────────────────────

def test_reranker_scores_align_with_docs_and_rank_correctly():
    rr = FakeReranker()
    docs = ["paris is the capital of france", "mitochondria are organelles"]
    scores = rr.rerank("what is the capital of france", docs)
    assert len(scores) == len(docs)
    assert scores[0] > scores[1]


def test_reranker_handles_empty_docs():
    assert FakeReranker().rerank("q", []) == []


def test_trainer_loss_decreases_and_roundtrips(tmp_path):
    tr = FakeTrainer(in_dim=4, out_dim=2)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 4)).astype(np.float32)
    y = (x @ np.array([[1, 0], [0, 1], [1, 1], [0, 0]], np.float32))
    first = tr.fit_step({"x": x, "y": y})
    for _ in range(60):
        last = tr.fit_step({"x": x, "y": y})
    assert last < first

    path = str(tmp_path / "w.npy")
    tr.save(path)
    before = tr.predict(x[:2])
    tr2 = FakeTrainer(in_dim=4, out_dim=2)
    tr2.load(path)
    assert np.allclose(before, tr2.predict(x[:2]))


def test_trainer_returns_numpy_not_tensors():
    tr = FakeTrainer(in_dim=3, out_dim=1)
    assert isinstance(tr.predict(np.zeros((2, 3), np.float32)), np.ndarray)


# ── Registry: aliases are the caller's whole vocabulary ──────────────────────

def test_registry_resolves_aliases():
    reg = BackendRegistry()
    llm, emb = FakeLLM(), FakeEmbedding()
    reg.register("llm.main", llm)
    reg.register("embed.default", emb)
    assert reg.llm() is llm
    assert reg.embedder() is emb
    assert "llm.main" in reg
    assert reg.aliases() == ["embed.default", "llm.main"]


def test_unknown_alias_raises_typed_error_listing_options():
    reg = BackendRegistry()
    reg.register("llm.main", FakeLLM())
    with pytest.raises(ModelNotFound) as exc:
        reg.get("llm.nope")
    assert "llm.main" in str(exc.value)


def test_registry_rejects_malformed_alias():
    with pytest.raises(ValueError):
        BackendRegistry().register("noDotHere", FakeLLM())


# ── Capability probe ─────────────────────────────────────────────────────────

def test_detect_hardware_always_reports_cpu_last():
    hw = probe_mod.detect_hardware()
    assert hw.runtimes[-1] == "cpu"
    assert hw.cpu_count >= 1
    assert hw.fingerprint
    assert hw.banner()


def test_preference_order_is_declarative_and_env_overridable(monkeypatch):
    detected = ["vulkan", "rocm", "cpu"]
    assert probe_mod.preference_order(detected)[0] == "rocm"      # default table
    monkeypatch.setenv("GENESIS_BACKEND_PREFERENCE", "vulkan,cpu")
    assert probe_mod.preference_order(detected)[0] == "vulkan"


def test_probe_without_candidates_is_detection_only(tmp_path):
    res = probe_mod.probe(cache_dir=tmp_path, force=True)
    assert res.measured is False
    assert res.prefill_backend and res.decode_backend
    assert res.banner()


def test_probe_measures_and_splits_backends_per_workload(tmp_path):
    """The RDNA4 finding: one backend can win prefill while another wins
    decode. The probe must be able to express that, not pick one winner."""
    fast_prefill = FakeLLM()
    fast_decode = FakeLLM()

    def fake_bench(llm, label, decode_tokens=32):
        return probe_mod.BenchResult(
            label=label,
            prefill_tps=5000.0 if label == "rocm" else 1900.0,
            decode_tps=97.0 if label == "rocm" else 124.0,
            ok=True,
        )

    orig = probe_mod.micro_benchmark
    probe_mod.micro_benchmark = fake_bench
    try:
        res = probe_mod.probe({"rocm": fast_prefill, "vulkan": fast_decode},
                              cache_dir=tmp_path, force=True)
    finally:
        probe_mod.micro_benchmark = orig

    assert res.measured is True
    assert res.prefill_backend == "rocm"
    assert res.decode_backend == "vulkan"


def test_failed_candidate_is_never_selected(tmp_path):
    res = probe_mod.probe({"broken": UnavailableLLM()}, cache_dir=tmp_path,
                          force=True)
    assert res.measured is False          # no usable candidate -> fall back
    assert res.benchmarks and res.benchmarks[0]["ok"] is False


def test_probe_result_is_cached_and_reused(tmp_path):
    first = probe_mod.probe(cache_dir=tmp_path, force=True)
    second = probe_mod.probe(cache_dir=tmp_path)
    assert second.fingerprint == first.fingerprint
    assert (tmp_path / "backend_probe.json").exists()


def test_cache_invalidated_by_fingerprint_change(tmp_path):
    probe_mod.probe(cache_dir=tmp_path, force=True)
    assert probe_mod.load_cached("different-hardware", cache_dir=tmp_path) is None


# ── Portability invariant, enforced ──────────────────────────────────────────

def test_no_vendor_strings_outside_backends():
    """The lint rule is itself under test — it is the only thing that
    reliably holds this invariant in a solo codebase."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "lint_vendor_strings.py"), str(ROOT)],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_lint_catches_a_planted_vendor_string(tmp_path):
    pkg = tmp_path / "genesis" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "leak.py").write_text("import torch\nx = torch.Tensor([1]).cuda()\n")
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    problems = check(tmp_path)
    assert any("cuda" in p or "torch.Tensor" in p for p in problems)


def test_lint_catches_cross_namespace_trust_join(tmp_path):
    pkg = tmp_path / "genesis" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "q.py").write_text(
        # lint:allow-trust-join — the fixture IS the forbidden pattern; this
        # test exists to prove the linter catches it.
        'SQL = "SELECT * FROM source_trust JOIN holder_authority USING(id)"\n')
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    assert any("holder_authority" in p for p in check(tmp_path))


def test_lint_allows_vendor_strings_inside_backends(tmp_path):
    pkg = tmp_path / "genesis" / "backends"
    pkg.mkdir(parents=True)
    (pkg / "rocm_thing.py").write_text('RUNTIME = "rocm"\n')
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    assert check(tmp_path) == []


# ======================================================================
# Backend review findings
#
# Each test below pins a defect a review confirmed. Several assert the
# BROKEN behaviour would have been caught, which is the point: these are
# failure modes that produced plausible-looking wrong answers rather than
# errors.
# ======================================================================

class _CachingServer:
    """A server with a prompt cache: the first call pays prefill, later
    calls do not. This is llama-server's actual behaviour, and it is what
    made the decode benchmark reward the slower backend."""

    def __init__(self, prefill_s: float, per_token_s: float):
        self.prefill_s = prefill_s
        self.per_token_s = per_token_s
        self.warm = False

    def count_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def generate(self, messages, params):
        import time as _t
        _t.sleep((0.0 if self.warm else self.prefill_s)
                 + params.max_tokens * self.per_token_s)
        self.warm = True
        return " ".join("tok" for _ in range(params.max_tokens))


def test_decode_benchmark_ranks_the_faster_backend_first():
    """`t_decode = max(t_total - t_prefill, 1e-6)` subtracted a cold call
    from a warm one, so the clamp fired routinely and yielded n/1e-6: a
    0.40s/0.35s backend scored 12,000,000 t/s against a real 60."""
    from genesis.backends.probe import micro_benchmark
    slow = micro_benchmark(_CachingServer(0.30, 0.004), "slow", decode_tokens=32)
    fast = micro_benchmark(_CachingServer(0.02, 0.001), "fast", decode_tokens=32)
    assert slow.ok and fast.ok
    assert fast.decode_tps > slow.decode_tps
    # And the figures are real, not clamp artifacts: ~250 and ~1000 t/s.
    assert 150 < slow.decode_tps < 400
    assert 600 < fast.decode_tps < 1600


def test_an_unmeasurable_decode_is_refused_not_credited():
    class StopsEarly(_CachingServer):
        def generate(self, messages, params):
            import time as _t
            _t.sleep(0.01)
            self.warm = True
            return "done"            # ignores max_tokens entirely

    from genesis.backends.probe import micro_benchmark
    res = micro_benchmark(StopsEarly(0.1, 0.001), "early", decode_tokens=32)
    assert res.ok is False
    assert res.decode_tps == 0.0
    assert "not measurable" in res.error


@pytest.mark.parametrize("blob", [
    "null", "[1, 2]", '"hello"', "123",
    '{"version": 1, "fingerprint": "x", "hardware": {},'
    ' "prefill_backend": 123, "benchmarks": "nope"}',
])
def test_a_corrupt_cache_degrades_to_no_cache(tmp_path, blob):
    """`data.get(...)` on valid-but-non-object JSON raised AttributeError
    straight out of probe(), taking startup down over a cache file."""
    from genesis.backends.probe import load_cached, _CACHE_NAME
    (tmp_path / _CACHE_NAME).write_text(blob)
    assert load_cached("any-fingerprint", tmp_path) is None


def test_a_transient_outage_does_not_poison_the_cache(tmp_path):
    """An unmeasured result was cached and then served forever, so one
    probe before the server was up pinned measured=False until force=True."""
    from genesis.backends.base import BackendUnavailable
    from genesis.backends.probe import probe, _CACHE_NAME

    class Dead(_CachingServer):
        def generate(self, messages, params):
            raise BackendUnavailable("server not up yet")

    first = probe({"rocm": Dead(0, 0)}, cache_dir=tmp_path)
    assert first.measured is False
    assert not (tmp_path / _CACHE_NAME).exists(), \
        "a failed measurement must not be written down as if it succeeded"

    second = probe({"rocm": _CachingServer(0.02, 0.001)}, cache_dir=tmp_path)
    assert second.measured is True


def test_a_nonzero_exit_is_a_failed_probe(monkeypatch):
    """`_run` returned stdout+stderr whatever the exit code, so nvidia-smi
    printing 'Failed to initialize NVML: Driver/library version mismatch'
    read as a working CUDA runtime -- and preference_order put it first."""
    import subprocess
    from genesis.backends import probe as probe_mod

    monkeypatch.setattr(probe_mod.shutil, "which", lambda name: "/usr/bin/" + name)

    class Result:
        returncode = 9
        stdout = "Failed to initialize NVML: Driver/library version mismatch\n"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Result())
    assert probe_mod._run(["nvidia-smi"]) == ""


def test_nvml_failure_text_does_not_register_a_cuda_runtime(monkeypatch):
    import subprocess
    from genesis.backends import probe as probe_mod

    monkeypatch.setattr(probe_mod.shutil, "which",
                        lambda name: "/usr/bin/nvidia-smi"
                        if name == "nvidia-smi" else None)

    class Result:
        returncode = 0           # some drivers report the error and exit 0
        stdout = "Failed to initialize NVML: Driver/library version mismatch\n"
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Result())
    assert "cuda" not in probe_mod.detect_hardware().runtimes


# ── Error classification ────────────────────────────────────────────────

@pytest.mark.parametrize("status,body,expected", [
    # The two misclassifications: substring "oom" and "alloc".
    (404, "no handler for /v1/rerank in this room", "BackendUnavailable"),
    (503, "model is loading, dealloc pending", "BackendUnavailable"),
    # Genuine OOM must still classify.
    (500, "ggml_backend_alloc_buffer: failed to allocate", "OutOfMemory"),
    (500, "CUDA error: out of memory", "OutOfMemory"),
    (500, "std::bad_alloc", "OutOfMemory"),
    (500, "OOM while loading weights", "OutOfMemory"),
    # Context overflow.
    (400, "the request exceeds the available context size", "ContextOverflow"),
    (400, "n_ctx is too small for this prompt", "ContextOverflow"),
])
def test_error_bodies_classify_by_phrase_not_substring(status, body, expected):
    from genesis.backends.llamacpp import _classify
    assert type(_classify("http://x", status, body)).__name__ == expected


def test_health_returns_false_rather_than_raising():
    """A server or proxy returning a JSON array made capabilities() raise
    AttributeError, which passed straight through `except BackendError`."""
    from genesis.backends.base import LLMBackend

    class Broken(LLMBackend):
        def generate(self, messages, params=None): return ""
        def generate_stream(self, messages, params=None): yield ""
        def tokenize(self, text): return []
        def capabilities(self):
            raise AttributeError("'list' object has no attribute 'get'")

    assert Broken().health() is False


# ── Silent data corruption ──────────────────────────────────────────────

def test_a_zero_embedding_is_refused_not_returned_unnormalized():
    """Clamping the divisor left a zero row all-zero while the docstring
    promised a unit vector: it scores 0.0 against every query and corrupts
    an ANN index that assumes unit norm, with no error anywhere."""
    from genesis.backends.base import BackendUnavailable
    from genesis.backends.llamacpp import LlamaCppEmbedding

    emb = LlamaCppEmbedding()
    payload = {"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]},
                        {"index": 1, "embedding": [1.0, 0.0, 0.0]}]}
    with mock.patch("genesis.backends.llamacpp._post", return_value=payload):
        with pytest.raises(BackendUnavailable, match="zero vector"):
            emb.embed(["empty", "fine"])


def test_a_negative_rerank_index_is_rejected():
    """Python reads -1 as 'from the end', so index=-1 wrote its score onto
    the LAST document: index=-1/0.99 plus index=0/0.1 gave [0.1, 0.99],
    inverting the ranking silently."""
    from genesis.backends.base import BackendUnavailable
    from genesis.backends.llamacpp import LlamaCppReranker

    rr = LlamaCppReranker()
    payload = {"results": [{"index": -1, "relevance_score": 0.99},
                           {"index": 0, "relevance_score": 0.1}]}
    with mock.patch("genesis.backends.llamacpp._post", return_value=payload):
        with pytest.raises(BackendUnavailable, match="misaligned"):
            rr.rerank("q", ["first", "second"])


def test_non_object_json_does_not_escape_the_boundary():
    """base.py promises nothing vendor-specific escapes; `data.get(...)` on
    a JSON array raised AttributeError, which is neither translated nor
    expected by any caller."""
    from genesis.backends.base import BackendUnavailable
    from genesis.backends import llamacpp

    class Resp:
        status_code = 200
        text = "[1, 2]"
        def json(self): return [1, 2]

    with mock.patch.object(llamacpp, "requests", create=True):
        import sys
        fake = mock.MagicMock()
        fake.post.return_value = Resp()
        fake.get.return_value = Resp()
        with mock.patch.dict(sys.modules, {"requests": fake}):
            with pytest.raises(BackendUnavailable, match="expected an object"):
                llamacpp._post("http://x", {})
            with pytest.raises(BackendUnavailable, match="expected an object"):
                llamacpp._get("http://x")


# ── The linter guards itself ────────────────────────────────────────────

def test_the_linter_is_clean_from_the_repository_root(tmp_path):
    """`_vendor_allowed` matched a path prefix, so running the linter as
    `python genesis-v2/tools/lint_vendor_strings.py .` prefixed every path
    with `genesis-v2/`, matched nothing, and reported 44 false violations
    including every backend file and the linter itself."""
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    pkg_root = Path(__file__).resolve().parents[1]
    assert check(pkg_root) == []
    assert check(pkg_root.parent) == [], \
        "the linter must give the same answer from the repository root"


def test_the_trust_join_marker_is_line_scoped(tmp_path):
    """One marker anywhere in a file used to disable the check for that
    whole file forever, including violations added later."""
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    pkg = tmp_path / "genesis" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "q.py").write_text(
        '"""lint:allow-trust-join in the docstring."""\n'
        + "\n" * 40
        # lint:allow-trust-join -- the fixture IS the pattern under test
        + 'SQL = "SELECT * FROM source_trust JOIN holder_authority USING(id)"\n')
    problems = check(tmp_path)
    assert any("holder_authority" in p for p in problems), \
        "a far-away marker must not excuse this line"


def test_the_trust_join_marker_works_on_the_line_itself(tmp_path):
    from tools.lint_vendor_strings import check          # noqa: PLC0415
    pkg = tmp_path / "genesis" / "memory"
    pkg.mkdir(parents=True)
    (pkg / "q.py").write_text(
        # lint:allow-trust-join -- the fixture IS the pattern under test
        'SQL = "SELECT * FROM source_trust JOIN holder_authority USING(id)"'
        '  # lint:allow-trust-join\n')
    assert check(tmp_path) == []
