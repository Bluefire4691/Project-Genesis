#!/usr/bin/env python3
"""
Genesis Falsification Test — board item 0.3
============================================

THE QUESTION
------------
v1's relation extractor is 30 hand-written regexes (`src/processors/text.py`).
After eight months the live graph holds 89 relations over 162 concepts, a
maximum reasoning chain of 2 hops, and only 5 concepts that appear on BOTH
sides of a relation. Every faculty above the extractor — BFS inference,
curiosity, salience, contradiction, belief revision — is an algorithm
computing over that.

    Hypothesis H1: the extractor ALONE is the bottleneck.
    Prediction:    swap it for an LLM extractor emitting canonical entities
                   and inference reach rises above zero and stays there.

    If reach rises   → v1 is salvageable; the layers above it were never tested.
    If reach stays 0 → the bottleneck is architectural; the rewrite is proven.

WHAT THIS SCRIPT DOES
---------------------
Builds TWO brains on separate temp databases and feeds them the IDENTICAL
corpus, one document at a time, through the ordinary `brain.process_input`
path. Nothing else differs between the arms:

    Arm A — stock TextProcessor          (regex, or spaCy if installed)
    Arm B — LLMTextProcessor             (local llama-server)

then measures what actually decides the question:

    total relations          how much was extracted at all
    distinct concepts        graph width
    BRIDGE NODES             concepts that are both a subject and an object.
                             v1 had 5. This is the metric that matters: a
                             concept that never appears on both sides can
                             never be the middle of a chain.
    max chain length         longest directed path in the OBSERVED graph
    2+ hop chains            how many multi-hop routes exist at all
    INFERENCE REACH          rows the existing InferenceEngine derives.
                             v1: zero.
    novel derived            derived edges that were NOT already observed —
                             the honest version of "it concluded something"
    fragment rate            % of concept strings that are non-referential
    singleton rate           % of concepts appearing in exactly one edge
                             (bias-free garbage proxy — fragments are
                             unique per sentence and never recur)

Reach is measured at three checkpoints (⅓, ⅔, full corpus) because the board
asks whether it rises above zero AND STAYS THERE.

TWO CORPORA — because one hardcoded corpus cannot settle this
-------------------------------------------------------------
    designed  30 hardcoded encyclopedia-style documents (below). Dense in
              chainable relations. Measures the CEILING of each extractor
              on favourable prose. Written by hand, therefore biased by
              hand — the script reports how much of it the v1 regex table
              can even fire on.
    live      the ACTUAL 8-month input distribution, replayed read-only out
              of `data/genesis_memory.db` (the raw text of each stored text
              memory, before the processor's JSON blob). This is the corpus
              that produced 89 relations and 5 bridge nodes. It is the one
              that decides the question; the designed corpus only shows what
              is possible at best.

RUNNING
-------
    # no model needed — Arm B is reported N/A, everything else still runs
    python falsification_test.py

    # the real experiment, with llama-server up:
    #   llama-server -m Qwen3-8B-Q4_K_M.gguf -c 8192 --port 8080
    python falsification_test.py --corpus both

    python falsification_test.py --corpus live --limit 100
    python falsification_test.py --corpus live --glossary   # + entity linking
    python falsification_test.py --url http://localhost:8080/v1/chat/completions
    python falsification_test.py --offline        # force Arm B N/A
    python falsification_test.py --repeat 2       # feed the corpus twice

To re-run the existing eval against the LLM extractor, the same one-line swap
applies (`knowledge_eval.py` builds brains via `_new_brain`):

    brain.processors["text"] = LLMTextProcessor()

WHAT THE NO-MODEL RUN ALREADY SHOWS (Arm A only, no llama-server needed)
------------------------------------------------------------------------
    designed corpus:  26 relations,  4 bridge nodes, reach 5, 6.5% fragments
    live corpus:      44 relations,  1 bridge node,  reach 0, 12% fragments,
                      94% singleton concepts, and fragments straight out of
                      the live database: "symbol that represents",
                      "dna which controls", "mammal warmblooded"

The regex extractor CAN chain on prose written to suit it, and does not on
the text Genesis actually ate. That is why both corpora are here, and why
the script prints a CONSTRUCT WARNING whenever Arm A's reach is above zero:
a corpus on which the regexes already chain cannot distinguish the two
hypotheses, however favourable the LLM's numbers look next to it.

READ THE CORPUS CAVEAT AT THE BOTTOM OF THE OUTPUT BEFORE QUOTING A VERDICT.
"""

import argparse
import os
import re
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from orchestrator.orchestrator import Orchestrator
from processors.text import TextProcessor
from processors.llm_text import LLMTextProcessor, MAX_RELATIONS as MAX_RELATIONS_CAP
from utils.types import Stage


# ======================================================================
# CORPUS — 30 encyclopedia-style documents.
#
# Design constraints, stated so the bias is auditable:
#   1. RICH IN CHAINABLE RELATIONS. Concepts deliberately recur across
#      documents so that a working extractor produces bridge nodes:
#      wolves → elk → willow → riverbank → erosion → river channel, and
#      combustion → carbon dioxide → greenhouse effect → warming → ice loss.
#   2. MIXED SYNTAX. Roughly half the relational sentences use a verb the
#      v1 regexes recognise ("causes", "controls", "requires", "prevents");
#      the rest use passives, relative clauses, appositives and
#      nominalisations, which is what real encyclopedic prose looks like.
#      The script reports the regex-trigger coverage so the reader can see
#      how much of the corpus Arm A even had a chance at.
#   3. No sentence is written in the regexes' exact template form. Doing so
#      would rig the test toward Arm A; writing every sentence in
#      deliberately hostile syntax would rig it toward Arm B.
# ======================================================================

CORPUS: list[str] = [
    # ── Trophic cascade: wolves → elk → willow → riverbank → erosion → river
    "Wolves are apex predators of the northern Rockies. Wolves hunt elk, and "
    "their presence controls elk populations across a wide range of valleys.",

    "Elk browse heavily on willow and aspen. Where elk density is high, "
    "sustained browsing prevents willow regeneration along stream margins.",

    "Willow stabilises riverbanks. The dense root mass of mature willow "
    "protects riverbank soil from being carried away by spring flooding.",

    "Loss of riverbank vegetation causes soil erosion. Bare banks collapse "
    "during high flows, and erosion widens the channel year after year.",

    "Erosion causes river channel change. Rivers that lose their banks "
    "abandon meanders, straighten, and cut deeper into the valley floor.",

    "Beavers require willow for both food and dam construction. A beaver "
    "colony cannot persist where the willow stand has been browsed out.",

    "Beaver dams create wetlands. Ponded water behind a dam raises the local "
    "water table and enables wetland plants to establish.",

    "Wetlands support amphibians and songbirds. The shallow margins of a "
    "beaver pond provide breeding habitat that a straightened river does not.",

    "The reintroduction of wolves to Yellowstone in 1995 is the best-studied "
    "case. Elk numbers fell, willow recovered in several drainages, and "
    "beaver colonies returned to streams they had abandoned.",

    "Coyotes were suppressed by returning wolves. Reduced coyote pressure "
    "allowed pronghorn fawns to survive at higher rates.",

    # ── Carbon: combustion → CO2 → greenhouse effect → warming → ice, coral
    "Combustion of fossil fuels releases carbon dioxide into the atmosphere. "
    "Coal, oil and natural gas are the three principal fossil fuels.",

    "Atmospheric carbon dioxide is a greenhouse gas. Carbon dioxide absorbs "
    "outgoing infrared radiation, which strengthens the greenhouse effect.",

    "The greenhouse effect causes global warming. Energy retained near the "
    "surface raises mean global temperature over decades.",

    "Global warming causes ice sheet melting. Greenland and West Antarctica "
    "are both losing mass, and that melting causes sea level rise.",

    "Sea level rise threatens coastal wetlands, which require sediment supply "
    "to keep pace with rising water. Where sediment is trapped behind dams, "
    "the marsh drowns.",

    "Ocean warming causes coral bleaching. Corals expel the symbiotic algae "
    "that provide most of their energy, and a bleached reef requires years "
    "of cool water to recover.",

    "Coral reefs contain enormous biodiversity. A reef shelters fish "
    "populations that support coastal fisheries throughout the tropics.",

    "Photosynthesis removes carbon dioxide from the air. Forests are "
    "therefore carbon sinks, and deforestation reduces that removal.",

    "Photosynthesis requires sunlight, water and chlorophyll. Chlorophyll, "
    "the pigment held in chloroplasts, enables plants to capture light energy.",

    "Photosynthesis produces oxygen as a by-product. Atmospheric oxygen "
    "enables aerobic respiration in animals.",

    # ── Cell physiology: respiration → ATP → contraction → calcium
    "Aerobic respiration produces ATP. Mitochondria, the organelles where "
    "respiration takes place, contain their own circular DNA.",

    "ATP enables muscle contraction. A muscle fibre without ATP remains "
    "locked, which is why rigor mortis sets in after death.",

    "Muscle contraction requires calcium ions. Calcium release from the "
    "sarcoplasmic reticulum triggers the sliding of the filaments.",

    "Insulin controls blood glucose. The hormone, secreted by the pancreas, "
    "enables glucose uptake into muscle and fat cells.",

    "Insulin deficiency causes diabetes. Persistently elevated blood glucose "
    "damages small blood vessels in the retina and the kidney.",

    # ── History / technology chains
    "The printing press enabled mass literacy in Europe. Cheap books caused "
    "a rapid spread of vernacular texts outside the monasteries.",

    "Mass literacy enabled the Reformation. Printed pamphlets carried "
    "arguments that manuscripts could never have distributed so widely.",

    "The steam engine enabled factory production. Coal-fired power freed "
    "factories from the rivers that had constrained earlier mills.",

    "Factory production caused rapid urbanisation. Crowded cities without "
    "sewers caused cholera outbreaks throughout the nineteenth century.",

    "Sanitation reform prevents cholera. Filtered water supply and separated "
    "sewage broke the transmission route that crowding had created.",
]

DEFAULT_LIVE_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "data", "genesis_memory.db")


def load_live_corpus(db_path: str, limit: int) -> list[str]:
    """
    Replay the real input distribution, read-only.

    Every text memory in the live database stores the raw input followed by
    " | {json}". We recover the raw half, drop non-prose (numeric/pattern
    payloads that were routed to the text processor), dedupe, and keep
    chronological order so the replay matches what Genesis actually saw.

    Opened with mode=ro — this script never writes to the live database.
    Returns [] if the database is missing or unreadable; the caller then
    skips the live corpus instead of failing.
    """
    import sqlite3

    if not os.path.exists(db_path):
        return []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT content FROM memories WHERE source_type = 'text' "
            "ORDER BY created_at"
        ).fetchall()
        conn.close()
    except Exception as exc:                     # missing table, locked, corrupt
        _p(f"    (could not read live corpus: {type(exc).__name__}: {exc})")
        return []

    docs: list[str] = []
    seen: set[str] = set()
    for (content,) in rows:
        raw = (content or "").split(" | {")[0].strip()
        if len(raw) < 40:
            continue
        if raw.startswith(("{", "[")) or "'label':" in raw:
            continue                              # a numeric/pattern payload
        if raw in seen:
            continue
        seen.add(raw)
        docs.append(raw)
        if limit and len(docs) >= limit:
            break
    return docs


# The relation-bearing verbs the v1 regex table can fire on. Used only to
# report how much of the corpus Arm A had a template for — not to score it.
_REGEX_TRIGGERS = re.compile(
    r"\b(is an?|are an?|refers to|means|defined as|is part of|contains?|"
    r"consists? of|comprises?|made of|requires?|needs?|depends? on|relies? on|"
    r"causes?|caused|led to|leads to|results? in|resulted in|triggers?|"
    r"triggered|produces?|produced|responsible for|destroys?|kills?|"
    r"controls?|regulates?|manages?|governs?|shapes?|keeps?|kept|prevents?|"
    r"stops?|blocks?|blocked|suppresses?|protects?|defends?|enables?|allows?|"
    r"permits?|supports?|supported|facilitated|is used (?:for|to|in|as)|"
    r"provides?|supplies|eats?|feeds? on|preys? on|hunts?|increased?|"
    r"decreased?|reduced?|elevated?|affects?|affected|influences?|influenced|"
    r"is involved in|plays? an? \w* ?role in|is associated with|is related to)\b",
    re.I,
)


# ======================================================================
# Output helpers
# ======================================================================

_lines: list[str] = []

# The report uses ━ ⚠ ╔ → ≤ ⅓, none of which exist in cp1252. On Windows
# `python falsification_test.py > out.txt` therefore raised
# UnicodeEncodeError AFTER both arms had run and BEFORE the report file was
# written — losing a run that had already done all the work. Reconfigure the
# stream where the interpreter supports it, and fall back to replacing the
# offending characters rather than dying.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:                                   # pragma: no cover
    pass

_ASCII_FALLBACK = str.maketrans({
    "━": "-", "─": "-", "⚠": "!", "╔": "+", "╗": "+", "╚": "+", "╝": "+",
    "║": "|", "═": "=", "→": "->", "≤": "<=", "≥": ">=", "⅓": "1/3",
    "✓": "ok", "✗": "x", "⏸": "||", "💉": "*", "—": "--", "–": "-",
    "’": "'", "“": '"', "”": '"', "·": "-",
})


def _p(*args):
    line = " ".join(str(a) for a in args)
    try:
        print(line)
    except UnicodeEncodeError:
        print(line.translate(_ASCII_FALLBACK).encode(
            sys.stdout.encoding or "ascii", "replace").decode(
            sys.stdout.encoding or "ascii", "replace"))
    _lines.append(line)


def _banner(title: str, subtitle: str = ""):
    _p()
    _p("━" * 76)
    _p(f"  {title}")
    if subtitle:
        _p(f"  {subtitle}")
    _p("━" * 76)


# ======================================================================
# Fragment judge
#
# Deliberately INDEPENDENT of llm_text.canonicalize_entity. Arm B filters
# on that predicate, so scoring with it would make Arm B's fragment rate
# zero by construction and prove nothing. This judge asks a simpler,
# arm-neutral question: is this string a name, or a piece of a sentence?
# ======================================================================

_PREPOSITIONS = {
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "into",
    "about", "over", "under", "through", "during", "between", "among",
    "as", "without", "within", "across", "upon", "near", "per", "than",
}
_COPULAS = {
    "is", "are", "was", "were", "be", "been", "being", "that", "which",
    "who", "and", "or", "but", "has", "have", "had", "will", "would",
}


def _wordnet_nouns():
    """WordNet, or None. Imported lazily; absence is reported, not fatal."""
    global _WN
    if _WN is _UNSET:
        try:
            from nltk.corpus import wordnet
            wordnet.synsets("lake")          # force the data load
            _WN = wordnet
        except Exception:
            _WN = None
    return _WN


_UNSET = object()
_WN = _UNSET


def judge_is_independent() -> bool:
    """Whether the fragment metric is arm-neutral this run.

    The heuristic judge below is a STRICT SUBSET of the extractor's own
    filter: over 200k random strings, `canonicalize_entity` accepted 42,345
    and the heuristics called none of them fragments. Arm B's fragment rate
    was therefore 0 by construction -- exactly the circularity this judge
    was introduced to avoid. WordNet is the independent signal; without it
    the metric is reported but not treated as evidence.
    """
    return _wordnet_nouns() is not None


def looks_like_fragment(concept: str) -> bool:
    """True when a stored concept string is not a referential noun phrase.

    The head test is the independent one: a referential noun phrase is
    head-final in English, so if WordNet does not know the last word as a
    noun, the string is not naming a thing. This asks a question the
    extractor's rule set never asks, which is what makes it a judge rather
    than a mirror.
    """
    words = concept.split()
    if not words:
        return True
    if len(words) > 4:
        return True
    if words[-1] in _PREPOSITIONS:
        return True
    # Positional, so "free will" and "human being" are names while "will
    # hunt" and "being eaten" are not. English noun phrases are head-final.
    if any(w in _COPULAS for w in words[:-1]):
        return True
    if len(words) == 1 and words[0] in _COPULAS:
        return True

    wn = _wordnet_nouns()
    if wn is None:
        # Fall back to the old suffix heuristic, and `judge_is_independent`
        # reports that this run's fragment rate is not arm-neutral.
        return words[-1].endswith("ed") and len(words[-1]) >= 5

    head = words[-1].strip("-")
    if not head or not any(c.isalpha() for c in head):
        return True
    # Deliberately NOT special-cased: "using smell" has a noun head and the
    # judge passes it. That is v1's canonical fragment, so the temptation is
    # to add a rule for it -- but tuning the judge against known Arm A
    # garbage biases it toward the hypothesis under test. The error is
    # conservative: it flatters the incumbent arm, which is the only
    # direction a judge may be wrong in.
    if wn.synsets(head, pos="n"):
        return False
    # WordNet is a dictionary, not a grammar: it has "grazing" but not
    # "overgrazing", "flooding" but not "reflooding". Without these
    # fallbacks the judge calls legitimate prefixed and inflected concepts
    # fragments -- and "overgrazing" is one the architecture notes name
    # explicitly as a real concept.
    candidates = [head.rstrip("s"), head.split("-")[-1]]
    for prefix in ("over", "under", "re", "mis", "non", "pre", "post",
                   "sub", "super", "anti", "co", "de", "inter", "multi"):
        if head.startswith(prefix) and len(head) > len(prefix) + 2:
            candidates.append(head[len(prefix):])
    for candidate in candidates:
        if candidate and wn.synsets(candidate, pos="n"):
            return False
    return True


# ======================================================================
# Measurement
# ======================================================================

def _conn(brain: Orchestrator):
    return brain.memory._long_term.conn


def _concepts(brain: Orchestrator) -> list[str]:
    rows = _conn(brain).execute(
        "SELECT subject AS c FROM relations UNION SELECT object AS c FROM relations"
    ).fetchall()
    return [r[0] for r in rows]


def _bridge_nodes(brain: Orchestrator) -> list[str]:
    """Concepts appearing as BOTH a subject and an object. Chains need these."""
    rows = _conn(brain).execute(
        "SELECT subject FROM relations INTERSECT SELECT object FROM relations"
    ).fetchall()
    return [r[0] for r in rows]


def _edges(brain: Orchestrator, min_conf: float = 0.5) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {}
    for subj, obj in _conn(brain).execute(
        "SELECT subject, object FROM relations WHERE confidence >= ?", (min_conf,)
    ).fetchall():
        adj.setdefault(subj, set()).add(obj)
    return adj


def _chain_stats(brain: Orchestrator) -> tuple[int, int, bool]:
    """
    (longest directed path in hops, distinct start→end pairs ≥2 hops apart,
    whether the hop figure is exact) over the OBSERVED graph.

    This used to enumerate every simple path with a depth cap of 6, which is
    exponential in a dense graph: 40 nodes / 480 edges took 42 seconds, and
    it is called four times per arm. The dense case is a SUCCESSFUL LLM arm
    (60 documents × 8 relations), so the harness got slower exactly when the
    result was interesting. It also reported `longest == max_depth` with no
    sign it had been clipped, so a 9-hop chain and a 6-hop chain looked the
    same.

    Both figures are now computed in polynomial time:

      pairs   — exact, one BFS per node. Counts distinct (start, end) pairs
                whose SHORTEST path is ≥ 2 hops.
      longest — DP over the condensation of strongly connected components.
                Exact when the graph is acyclic (every SCC a single node),
                which is the normal case here; an upper bound otherwise,
                flagged by the third return value. Longest-path in a cyclic
                digraph is NP-hard, and a bound you can see is worth more
                than an exact answer that never finishes.
    """
    adj = _edges(brain)
    nodes = set(adj) | {d for ds in adj.values() for d in ds}
    if not nodes:
        return 0, 0, True

    # ── pairs: exact, via BFS layers ────────────────────────────────────
    pairs = 0
    for start in nodes:
        seen = {start}
        frontier = [start]
        depth = 0
        while frontier:
            depth += 1
            nxt = []
            for node in frontier:
                for dest in adj.get(node, ()):
                    if dest not in seen:
                        seen.add(dest)
                        nxt.append(dest)
            if depth >= 2:
                pairs += len(nxt)
            frontier = nxt

    # ── longest: DP over the SCC condensation ───────────────────────────
    comp = _strongly_connected_components(adj, nodes)
    cid = {n: i for i, c in enumerate(comp) for n in c}
    acyclic = all(len(c) == 1 for c in comp)
    # Self-loops make a single-node component cyclic too.
    if acyclic and any(n in adj.get(n, ()) for n in nodes):
        acyclic = False

    succ: dict[int, set[int]] = {i: set() for i in range(len(comp))}
    for node, dests in adj.items():
        for dest in dests:
            if cid[node] != cid[dest]:
                succ[cid[node]].add(cid[dest])

    # comp comes out of Tarjan in reverse topological order, so a single
    # forward pass suffices -- no recursion, no revisiting.
    best = [0] * len(comp)
    for i in range(len(comp)):
        best[i] = len(comp[i]) + max((best[j] for j in succ[i]), default=0)
    longest = max(best) - 1 if best else 0
    return longest, pairs, acyclic


def _strongly_connected_components(adj: dict, nodes: set) -> list[list]:
    """Tarjan, iterative. Returns components in reverse topological order."""
    index: dict = {}
    low: dict = {}
    on_stack: set = set()
    stack: list = []
    out: list[list] = []
    counter = 0

    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(adj.get(root, ()))))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for dest in it:
                if dest not in index:
                    index[dest] = low[dest] = counter
                    counter += 1
                    stack.append(dest)
                    on_stack.add(dest)
                    work.append((dest, iter(sorted(adj.get(dest, ())))))
                    advanced = True
                    break
                if dest in on_stack:
                    low[node] = min(low[node], index[dest])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                out.append(component)
    return out


def _inference_metrics(brain: Orchestrator) -> dict:
    """Run the existing InferenceEngine over the whole graph and score it."""
    try:
        brain.inference.run(session_id="falsification")
    except Exception as exc:
        brain.survival.resilience.error_log.log("falsification.inference", exc)

    c = _conn(brain)
    total = c.execute("SELECT COUNT(*) FROM relation_inferences").fetchone()[0]
    novel = c.execute("""
        SELECT COUNT(*) FROM relation_inferences i
        WHERE NOT EXISTS (
            SELECT 1 FROM relations r
            WHERE r.subject = i.subject AND r.rel_type = i.rel_type
              AND r.object = i.object
        )
    """).fetchone()[0]
    max_chain = c.execute(
        "SELECT COALESCE(MAX(chain_len), 0) FROM relation_inferences"
    ).fetchone()[0]
    return {"reach": total, "novel": novel, "inferred_max_chain": max_chain}


def measure(brain: Orchestrator) -> dict:
    concepts = _concepts(brain)
    bridges = _bridge_nodes(brain)
    total_rel = brain.relations.stats().get("total_relations", 0)
    longest, multi_hop, chain_exact = _chain_stats(brain)

    # singleton concepts: appear in exactly one edge anywhere
    singletons = _conn(brain).execute("""
        SELECT COUNT(*) FROM (
            SELECT concept FROM (
                SELECT subject AS concept FROM relations
                UNION ALL SELECT object AS concept FROM relations
            ) GROUP BY concept HAVING COUNT(*) = 1
        )
    """).fetchone()[0]

    fragments = [c for c in concepts if looks_like_fragment(c)]
    inf = _inference_metrics(brain)

    return {
        "relations":      total_rel,
        "concepts":       len(concepts),
        "bridges":        len(bridges),
        "bridge_names":   sorted(bridges)[:12],
        "max_chain":      longest,
        "chain_exact":    chain_exact,
        "multi_hop":      multi_hop,
        "reach":          inf["reach"],
        "novel":          inf["novel"],
        "inf_max_chain":  inf["inferred_max_chain"],
        "fragment_rate":  (100.0 * len(fragments) / len(concepts)) if concepts else 0.0,
        "fragments":      sorted(fragments)[:8],
        "singleton_rate": (100.0 * singletons / len(concepts)) if concepts else 0.0,
        "by_type":        brain.relations.stats().get("by_type", {}),
    }


# ======================================================================
# Arms
# ======================================================================

def _new_brain() -> tuple[Orchestrator, str]:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    brain = Orchestrator(verbose=False, db_path=tmp.name)
    brain.curriculum.current_stage = Stage.OPEN
    return brain, tmp.name


def _feed(brain: Orchestrator, docs: list[str], dispatched: list[str]) -> int:
    """
    Feed documents through the ordinary orchestrator path.

    The interaction layer can pause a run (attention fixation / diversity
    collapse). We resume and retry once so both arms are guaranteed to see
    the same number of documents — otherwise the comparison is meaningless.

    It can also SUBSTITUTE. `process_input` drains any pending injected
    stimulus and processes that INSTEAD of the caller's document, so a
    document can be counted as delivered while the extractor never saw it.
    Injection is triggered by stagnation and diversity signals, which depend
    on importance and confidence — i.e. on the component under test — so the
    two arms can silently diverge. Measured: 120 documents to Arm A, 119 to
    Arm B. Every dispatch is recorded here and checked against the corpus by
    `run_arm`, which aborts rather than reporting a comparison of two
    different inputs.
    """
    delivered = 0
    for doc in docs:
        before = len(dispatched)
        result = brain.process_input("text", doc)
        if isinstance(result, dict) and result.get("status") == "paused":
            try:
                brain.interaction.resume()
            except Exception as exc:
                brain.survival.resilience.error_log.log("falsification.resume", exc)
            result = brain.process_input("text", doc)
        # A document the orchestrator never dispatched is not delivered, no
        # matter what it returned. Counting it was how a paused document
        # inflated the delivered total.
        if len(dispatched) > before:
            delivered += 1
    return delivered


class _DispatchSpy:
    """Wraps the text processor to record exactly what reached it.

    Not a mock: it delegates every attribute, so the processor under test is
    the real one. This exists only so the harness can prove the two arms saw
    the same bytes.
    """

    def __init__(self, inner, log: list[str]):
        self._inner = inner
        self._log = log

    def process(self, data, *args, **kwargs):
        self._log.append(str(data))
        return self._inner.process(data, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def run_arm(label: str, processor, docs: list[str], checkpoints: int = 3) -> dict:
    """Build a brain, install `processor` as the text processor, feed, measure."""
    brain, db_path = _new_brain()
    dispatched: list[str] = []
    brain.processors["text"] = _DispatchSpy(processor, dispatched)
    if hasattr(processor, "_brain"):
        processor._brain = brain          # route failures to the error log

    t0 = time.time()
    step = max(1, len(docs) // checkpoints)
    trail: list[dict] = []
    fed = 0
    prev_reach = 0
    for i in range(0, len(docs), step):
        chunk = docs[i:i + step]
        fed += _feed(brain, chunk, dispatched)
        snap = measure(brain)
        # `reach` counts rows in relation_inferences, which is UNIQUE on the
        # triple and never deleted -- so it is monotonically non-decreasing
        # and "did it stay above zero" could not fail. The DELTA is the
        # falsifiable quantity: is the graph still yielding new chains as
        # documents arrive, or did it find two early and stop?
        trail.append({"docs": fed, "relations": snap["relations"],
                      "bridges": snap["bridges"], "reach": snap["reach"],
                      "reach_delta": snap["reach"] - prev_reach,
                      "novel": snap["novel"]})
        prev_reach = snap["reach"]

    final = measure(brain)
    final.update({
        "label":    label,
        "seconds":  round(time.time() - t0, 1),
        "docs":     fed,
        "trail":    trail,
        "db_path":  db_path,
        "errors":   len(getattr(brain.survival.resilience.error_log, "entries", []) or []),
        "dispatched": list(dispatched),
    })
    if hasattr(processor, "diagnostics"):
        final["diagnostics"] = processor.diagnostics()
    return final


# ======================================================================
# Reporting
# ======================================================================

_ROWS = [
    ("Total relations",              "relations",      "{:d}"),
    ("Distinct concepts",            "concepts",       "{:d}"),
    ("BRIDGE NODES (subj AND obj)",  "bridges",        "{:d}"),
    ("Max chain length (observed)",  "max_chain",      "{:d}"),
    # Named for what it counts. It was labelled "2+ hop chains", but a pair
    # reachable by five distinct routes counts once -- these are start→end
    # PAIRS at least two hops apart, not chains.
    ("Concept pairs 2+ hops apart",  "multi_hop",      "{:d}"),
    ("INFERENCE REACH (derived)",    "reach",          "{:d}"),
    ("  of which novel",             "novel",          "{:d}"),
    ("Max inferred chain length",    "inf_max_chain",  "{:d}"),
    ("Fragment rate %",              "fragment_rate",  "{:.1f}"),
    ("Singleton concept rate %",     "singleton_rate", "{:.1f}"),
]

# The live v1 database after eight months, for scale.
_V1_LIVE = {
    "relations": 89, "concepts": 162, "bridges": 5,
    "max_chain": 2, "reach": 0,
}


# ======================================================================
# Admissibility
#
# A broken run and a genuine negative result produce the SAME column of
# zeros. Every way the first can happen has to be enumerated here, or the
# experiment is unfalsifiable: a bug retires the hypothesis.
#
# This function is the single place that decides. It previously lived inline
# in two copies that both computed `failures / calls`, which missed every
# route to zero that is not a transport error.
# ======================================================================

# Reach requires c1 * c2 * _HOP_DECAY >= _MIN_CONFIDENCE, so a two-hop chain
# needs roughly this much confidence on each edge. Arm A's confidences are
# table constants in the 0.62–0.88 band; Arm B's come from the model. A
# well-calibrated model that hedges at 0.45 scores reach 0 on a perfect
# four-hop graph — which reads identically to "no chains formed".
try:
    from cognition.inference import (_HOP_DECAY, _MIN_CONFIDENCE,
                                     _MIN_EDGE_CONF)
except Exception:                                   # pragma: no cover
    _HOP_DECAY, _MIN_CONFIDENCE, _MIN_EDGE_CONF = 0.85, 0.20, 0.30

_CHAIN_EDGE_CONF = max(_MIN_EDGE_CONF, (_MIN_CONFIDENCE / _HOP_DECAY) ** 0.5)


def _median(values) -> float:
    vals = sorted(values)
    if not vals:
        return 0.0
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def admissibility(arm_a: dict, arm_b: dict) -> tuple[list[str], list[str]]:
    """(reasons the run is VOID, warnings worth printing anyway).

    A reason is listed only when it can produce zeros that are not evidence.
    """
    void: list[str] = []
    warn: list[str] = []
    d = arm_b.get("diagnostics") or {}

    calls = d.get("calls") or 0
    fails = d.get("failures") or 0
    skipped = d.get("skipped") or 0
    attempted = calls + skipped

    # 1. Transport. Skipped documents count against the run: a server that
    #    dies mid-run latches, and every later document is never attempted.
    #    Dividing by `calls` alone measured the rate over the survivors.
    if attempted and (fails + skipped) / attempted >= 0.5:
        void.append(
            f"{fails} of {calls} calls failed and {skipped} document(s) were "
            f"never attempted — {100.0 * (fails + skipped) / attempted:.0f}% "
            f"of the corpus did not reach the model")
    elif skipped:
        warn.append(
            f"{skipped} document(s) were never sent: the server became "
            f"unreachable mid-run. Arm B saw less of the corpus than Arm A.")

    # 2. The model never proposed anything. Not a negative result about
    #    chaining — the extraction step itself did not happen.
    if calls and not (d.get("triples_seen") or 0):
        void.append(
            f"the model answered {calls} call(s) and proposed zero triples; "
            f"extraction never happened, so chaining was never tested")

    # 3. The filter rejected everything. This is the "my canonicaliser is
    #    too strict" case: both counters were already printed and neither
    #    was ever gated on.
    seen, kept = (d.get("triples_seen") or 0), (d.get("triples_kept") or 0)
    if seen and not kept:
        void.append(
            f"all {seen} proposed triples were rejected "
            f"({d.get('rejected_entity', 0)} on entity form, "
            f"{d.get('rejected_relation', 0)} on relation type); the graph "
            f"was never populated")
    elif seen and kept / seen < 0.1:
        warn.append(
            f"only {kept} of {seen} proposed triples survived "
            f"canonicalisation ({100.0 * kept / seen:.0f}%) — the filter, "
            f"not the model, may be the limiting factor")

    # 4. Responses that parsed but carried no `triples` field. Counted as
    #    failures above, so this only names the cause.
    if d.get("no_triples_key"):
        warn.append(
            f"{d['no_triples_key']} response(s) parsed as JSON but had no "
            f"`triples` field — the model is not following the schema")

    # 5. Confidence band. Only disqualifying for a NEGATIVE result: if reach
    #    rose anyway, the hedging did not matter.
    confs = d.get("confidences") or []
    median = _median(confs)
    if confs and median < _CHAIN_EDGE_CONF and not arm_b.get("reach"):
        void.append(
            f"median model confidence is {median:.2f}, below the "
            f"{_CHAIN_EDGE_CONF:.2f} an edge needs to take part in a chain; "
            f"reach 0 is a property of the confidence band, not the graph. "
            f"Arm A's confidences are table constants in the 0.62–0.88 band, "
            f"so the two arms are not scored on comparable ground")
    elif confs and median < _CHAIN_EDGE_CONF:
        warn.append(
            f"median model confidence {median:.2f} is below the chain "
            f"threshold {_CHAIN_EDGE_CONF:.2f}; reach is understated")

    # 6. Input divergence. The docstring claims an identical corpus.
    da, db = arm_a.get("dispatched"), arm_b.get("dispatched")
    if da is not None and db is not None and da != db:
        only_a = [t[:44] for t in da if t not in set(db)]
        void.append(
            f"the two arms did not see the same input: {len(da)} dispatches "
            f"to A, {len(db)} to B"
            + (f"; A-only: {only_a[:3]}" if only_a else ""))

    # 7. Input the model never saw.
    dropped = d.get("truncated_chars") or 0
    if dropped:
        warn.append(
            f"{dropped:,} input characters were truncated before reaching "
            f"the model (Arm A read all of them)")

    if d.get("dropped_relations"):
        warn.append(
            f"{d['dropped_relations']} proposed relations were discarded by "
            f"the {MAX_RELATIONS_CAP}-relation ingestion cap")

    if not arm_b.get("chain_exact", True):
        warn.append(
            "the observed graph has cycles, so `max chain` is an upper "
            "bound rather than an exact longest path")

    if not judge_is_independent():
        warn.append(
            "WordNet is unavailable, so the fragment rate falls back to a "
            "heuristic that mirrors the extractor's own filter — read it as "
            "'what the extractor emits', not as an independent judgement")

    return void, warn


def report(arm_a: dict, arm_b: dict | None, corpus_name: str = ""):
    _banner(f"COMPARISON — {corpus_name} corpus" if corpus_name else "COMPARISON",
            "identical corpus, identical pipeline, one component swapped")

    b_col = (lambda key, fmt: fmt.format(arm_b[key])) if arm_b else (lambda key, fmt: "N/A")

    _p()
    _p(f"    {'Metric':<32}{'v1 live':>10}{'A: regex':>12}{'B: LLM':>12}")
    _p(f"    {'-'*32}{'-'*10}{'-'*12}{'-'*12}")
    for name, key, fmt in _ROWS:
        live = fmt.format(_V1_LIVE[key]) if key in _V1_LIVE else "—"
        _p(f"    {name:<32}{live:>10}{fmt.format(arm_a[key]):>12}{b_col(key, fmt):>12}")

    _p()
    _p(f"    Relation types A: {arm_a['by_type'] or '(none)'}")
    if arm_b:
        _p(f"    Relation types B: {arm_b['by_type'] or '(none)'}")

    _p()
    _p(f"    Bridge nodes A: {', '.join(arm_a['bridge_names']) or '(none)'}")
    if arm_b:
        _p(f"    Bridge nodes B: {', '.join(arm_b['bridge_names']) or '(none)'}")

    if arm_a["fragments"]:
        _p()
        _p(f"    Sample fragments A: {' | '.join(arm_a['fragments'])}")
    if arm_b and arm_b["fragments"]:
        _p(f"    Sample fragments B: {' | '.join(arm_b['fragments'])}")

    # ── trajectory: did reach rise AND STAY ──────────────────────────
    _p()
    _p("    Trajectory (does reach KEEP growing as documents arrive?)")
    _p("      reach is cumulative and cannot fall, so +new is the figure that")
    _p("      can falsify: zero new chains at a checkpoint means it stalled.")
    _p(f"      {'docs':>6}{'A rel':>8}{'A brid':>8}{'A reach':>9}{'A +new':>8}"
       f"{'B rel':>8}{'B brid':>8}{'B reach':>9}{'B +new':>8}")
    trail_b = arm_b["trail"] if arm_b else []
    for i, ta in enumerate(arm_a["trail"]):
        tb = trail_b[i] if i < len(trail_b) else None
        _p(f"      {ta['docs']:>6}{ta['relations']:>8}{ta['bridges']:>8}"
           f"{ta['reach']:>9}{ta.get('reach_delta', 0):>8}"
           f"{(tb['relations'] if tb else '—'):>8}"
           f"{(tb['bridges'] if tb else '—'):>8}"
           f"{(tb['reach'] if tb else '—'):>9}"
           f"{(tb.get('reach_delta', 0) if tb else '—'):>8}")

    if arm_b and "diagnostics" in arm_b:
        d = arm_b["diagnostics"]
        _p()
        _p(f"    LLM extractor: {d['calls']} calls, {d['failures']} failures, "
           f"{d.get('skipped', 0)} documents never attempted, "
           f"{d['triples_seen']} triples proposed, {d['triples_kept']} kept, "
           f"{d['rejected_entity']} rejected on entity form, "
           f"{d['rejected_relation']} on relation type, "
           f"{d['truncated_outputs']} doc(s) hit the "
           f"{MAX_RELATIONS_CAP}-relation cap")

        confs = d.get("confidences") or []
        if confs:
            _p(f"    Model confidence: median {_median(confs):.2f}, "
               f"min {min(confs):.2f}, max {max(confs):.2f} "
               f"(an edge needs {_CHAIN_EDGE_CONF:.2f} to join a chain; "
               f"Arm A's are fixed constants at 0.62–0.88)")
            buckets = [0] * 10
            for c in confs:
                buckets[min(9, int(c * 10))] += 1
            bars = "  ".join(f"{i/10:.1f}:{n}" for i, n in enumerate(buckets) if n)
            _p(f"    Confidence histogram: {bars}")

        void, warn = admissibility(arm_a, arm_b)
        for line in warn:
            _p()
            _p(f"    ⚠ {line}")
        if void:
            _p()
            _p("    !! ARM B DID NOT PRODUCE A TESTABLE RESULT:")
            for line in void:
                _p(f"       - {line}")
            _p(f"       Model requested: {d.get('model', '(unknown)')}")
            _p(f"       Endpoint:        {d.get('endpoint', '(unknown)')}")
            _p(f"       Last error:      {d.get('last_error') or '(not captured)'}")
            _p()
            _p("       These zeros are not a finding.")
            _p("       Common causes:")
            _p("         HTTP 404 'model not found' -> the server needs an exact")
            _p("           model name. Set GENESIS_LLM_MODEL, or re-run")
            _p("           start_llm.bat which writes .llm_model for you.")
            _p("         Connection refused -> no server on that port.")
            _p("         Timeout -> model still loading; wait and re-run.")
            _p("         Zero triples kept -> the canonicaliser rejected")
            _p("           everything; compare 'proposed' against 'kept'.")

    # ── verdict ──────────────────────────────────────────────────────
    _banner(f"VERDICT — {corpus_name} corpus" if corpus_name else "VERDICT")
    if arm_b is None:
        _p()
        _p("    INCONCLUSIVE — no llama-server reachable, Arm B not run.")
        _p("    The harness itself executed end to end; Arm A numbers above are real.")
        _p()
        _p("    To decide the question, start a local server and re-run:")
        _p("      llama-server -m <model>.gguf -c 8192 --port 8080")
        _p("      python falsification_test.py")
        return

    # A broken run produces the same zeros as a genuine negative. Refuse a
    # verdict on the first: reporting a bug as evidence is worse than
    # reporting nothing, because it retires the hypothesis for the wrong
    # reason. `admissibility` enumerates every route to an untestable zero.
    void, _ = admissibility(arm_a, arm_b)
    if void:
        _p()
        _p("    VOID — Arm B did not produce a testable result.")
        for line in void:
            _p(f"      - {line}")
        _p()
        _p("    No verdict. See the diagnostics above for the exact cause and")
        _p("    its fix, then re-run.")
        _p()
        _p("    Arm A's numbers are real and unaffected.")
        return

    rose = arm_b["reach"] > 0
    # `reach` counts rows in a UNIQUE, never-deleted table, so it cannot
    # fall and "stayed above zero" was true by construction. The honest
    # question is whether the graph KEEPS yielding chains as documents
    # arrive: every checkpoint after the first must add reach.
    growth = [t.get("reach_delta", 0) for t in arm_b["trail"][1:]]
    stayed = all(d > 0 for d in growth) if growth else rose
    beat_a = arm_b["reach"] > arm_a["reach"]

    # Construct-validity check. The experiment asks why the LIVE graph has
    # zero reach. If the regex arm already chains on this corpus, the corpus
    # is not reproducing the condition under investigation, and no verdict
    # drawn from it transfers to the live system.
    if arm_a["reach"] > 0:
        _p()
        _p(f"    ⚠ CONSTRUCT WARNING: Arm A reached {arm_a['reach']} on this corpus, "
           f"but reaches 0 on the live graph.")
        _p("      This corpus does not reproduce v1's failure condition, so what")
        _p("      follows is a ceiling comparison, not a diagnosis. Run --corpus live.")

    _p()
    if rose and stayed and beat_a:
        _p(f"    INFERENCE REACH ROSE ABOVE ZERO AND STAYED: "
           f"{arm_a['reach']} → {arm_b['reach']} derived relations "
           f"({arm_b['novel']} of them novel).")
        _p(f"    Bridge nodes {arm_a['bridges']} → {arm_b['bridges']}; "
           f"max observed chain {arm_a['max_chain']} → {arm_b['max_chain']} hops.")
        _p()
        _p("    H1 SUPPORTED. The extractor was the bottleneck. The inference")
        _p("    engine, unchanged, produced multi-hop conclusions the moment it")
        _p("    was given canonical entities. v1's upper layers were never tested,")
        _p("    not proven broken → salvage is a real option (board item 0.4).")
    elif rose and not stayed:
        _p(f"    REACH ROSE BUT STOPPED GROWING: final reach {arm_b['reach']}, "
           f"trajectory {[t['reach'] for t in arm_b['trail']]}, "
           f"new per checkpoint {growth}.")
        _p("    PARTIAL. Chains form early and then stop. Look at the bridge-node")
        _p("    count:")
        _p("    if it is not growing, canonicalisation is still too loose to make")
        _p("    the same concept recur across documents.")
    elif rose:
        _p(f"    BOTH ARMS CHAIN ON THIS CORPUS: reach A={arm_a['reach']}, "
           f"B={arm_b['reach']}. The swap did not clearly improve reach here.")
        _p("    NO VERDICT from this corpus — when the regex arm already chains,")
        _p("    the corpus is easier than the live input distribution and cannot")
        _p("    tell the two hypotheses apart. Compare bridge nodes and fragment")
        _p("    rate instead, and re-run with --corpus live.")
    else:
        _p(f"    INFERENCE REACH REMAINED ZERO with a clean extractor "
           f"({arm_b['relations']} relations, {arm_b['bridges']} bridge nodes).")
        _p()
        _p("    H1 NOT SUPPORTED. Canonical triples went in and no chain came out.")
        _p("    The bottleneck is above the extractor — the rewrite is justified")
        _p("    on evidence rather than on taste (board item 0.4).")
        _p()
        _p("    Before recording that: check bridge nodes. If Arm B also produced")
        _p("    near-zero bridges, the extractor is still the suspect and the")
        _p("    model or the prompt, not the architecture, is what failed.")


def trigger_coverage(docs: list[str]) -> tuple[int, int]:
    """(sentences containing a v1-regex-triggering verb, total sentences)."""
    sentences = [s.strip() for d in docs for s in re.split(r"[.!?]+", d) if s.strip()]
    hits = [s for s in sentences if _REGEX_TRIGGERS.search(s)]
    return len(hits), len(sentences)


def corpus_notes(designed: list[str], live: list[str]):
    _banner("CORPUS CAVEAT", "read this before quoting any verdict above")

    d_hits, d_total = trigger_coverage(designed)
    _p()
    _p(f"    DESIGNED corpus: {len(designed)} documents, {d_total} sentences.")
    _p(f"      Sentences containing a verb the v1 regex table can fire on: "
       f"{d_hits} ({100.0*d_hits/max(1,d_total):.0f}%)")
    _p("      Hardcoded and written for this test — deliberately dense in")
    _p("      chainable relations, which flatters BOTH arms: the regexes get more")
    _p("      triggers than real prose offers, and the model gets clean, short,")
    _p("      single-topic paragraphs. It measures each extractor's CEILING, not")
    _p("      field performance. What generalises from it is the RATIO between the")
    _p("      arms on bridge nodes and inference reach, not the absolute counts.")

    if live:
        l_hits, l_total = trigger_coverage(live)
        _p()
        _p(f"    LIVE corpus: {len(live)} documents, {l_total} sentences — the real")
        _p("      8-month input distribution, replayed read-only from the live DB.")
        _p(f"      Regex-trigger coverage: {l_hits} ({100.0*l_hits/max(1,l_total):.0f}%)")
        _p("      This is the distribution that produced 89 relations, 162 concepts")
        _p("      and 5 bridge nodes. It, not the designed corpus, is what board")
        _p("      item 0.4 should be decided on. A swap that lifts reach on the")
        _p("      designed corpus but not on this one has not salvaged anything.")
    else:
        _p()
        _p("    LIVE corpus: not run. Re-run with --corpus both (or --corpus live)")
        _p("      to replay the real 8-month input distribution from")
        _p(f"      {DEFAULT_LIVE_DB}. A verdict from the designed corpus alone is")
        _p("      a ceiling measurement, not a decision.")


# ======================================================================
# Main
# ======================================================================

def run_corpus(name: str, docs: list[str], args) -> None:
    """Run both arms over one corpus and report."""
    from processors.spacy_extractor import SPACY_AVAILABLE

    _banner(f"ARM A — stock TextProcessor · {name} corpus",
            f"relation path: {'spaCy dependency parse' if SPACY_AVAILABLE else '30 regexes'}")
    arm_a = run_arm("regex", TextProcessor(), docs)
    _p()
    _p(f"    {arm_a['docs']} documents in {arm_a['seconds']}s → "
       f"{arm_a['relations']} relations, {arm_a['concepts']} concepts, "
       f"{arm_a['bridges']} bridge nodes, reach {arm_a['reach']}")

    arm_b = None
    proc = LLMTextProcessor(url=args.url, model=args.model, offline=args.offline,
                            glossary=args.glossary)
    _banner(f"ARM B — LLMTextProcessor · {name} corpus",
            f"endpoint: {proc._url}"
            + ("  |  cross-document glossary ON" if args.glossary else ""))
    if args.offline:
        _p()
        _p("    SKIPPED — --offline requested.")
    elif not proc.is_available():
        _p()
        _p(f"    SKIPPED — no llama-server answering at {proc._url}.")
        _p("    Start one with:  llama-server -m <model>.gguf -c 8192 --port 8080")
        _p("    (the rest of this harness still ran — that is the point of the")
        _p("     no-model path: the experiment is testable before the model exists)")
    else:
        arm_b = run_arm("llm", proc, docs)
        _p()
        _p(f"    {arm_b['docs']} documents in {arm_b['seconds']}s → "
           f"{arm_b['relations']} relations, {arm_b['concepts']} concepts, "
           f"{arm_b['bridges']} bridge nodes, reach {arm_b['reach']}")

    report(arm_a, arm_b, corpus_name=name)

    # Each arm builds a brain on a NamedTemporaryFile(delete=False), so a
    # run left two database files behind per corpus, forever. Clean them up
    # after the report has read everything it needs. Keep them on request:
    # a surprising result is worth inspecting by hand.
    if not getattr(args, "keep_dbs", False):
        for arm in (arm_a, arm_b):
            for path in _db_files(arm):
                try:
                    os.unlink(path)
                except OSError:
                    pass          # a locked or already-removed file is fine


def _db_files(arm: dict | None) -> list[str]:
    """A SQLite database and the journal/WAL files that shadow it."""
    if not arm or not arm.get("db_path"):
        return []
    base = arm["db_path"]
    return [base] + [base + suffix for suffix in ("-journal", "-wal", "-shm")]


def main() -> int:
    ap = argparse.ArgumentParser(description="Genesis falsification test (board 0.3)")
    ap.add_argument("--url", default=None, help="llama-server chat-completions endpoint")
    ap.add_argument("--model", default=None, help="model name to send")
    ap.add_argument("--offline", action="store_true", help="skip Arm B (report N/A)")
    ap.add_argument("--corpus", choices=("designed", "live", "both"), default="designed",
                    help="designed = 30 hardcoded docs; live = replay the real "
                         "8-month input distribution; both = run each in turn")
    ap.add_argument("--live-db", default=DEFAULT_LIVE_DB,
                    help="live memory DB to replay (opened read-only)")
    ap.add_argument("--limit", type=int, default=60,
                    help="max documents taken from the live corpus")
    ap.add_argument("--glossary", action="store_true",
                    help="Arm B only: show the model the names already extracted, "
                         "so the same concept keeps the same string across "
                         "documents. Run it as a SEPARATE arm — it is entity "
                         "linking, a second variable, not part of the swap.")
    ap.add_argument("--repeat", type=int, default=1, help="feed the corpus N times")
    ap.add_argument("--out", default=None, help="report path (default: alongside this file)")
    ap.add_argument("--keep-dbs", action="store_true",
                    help="keep each arm's temporary database for inspection "
                         "(default: delete them after reporting)")
    args = ap.parse_args()

    designed = CORPUS * max(1, args.repeat)
    live: list[str] = []
    if args.corpus in ("live", "both"):
        live = load_live_corpus(args.live_db, args.limit) * max(1, args.repeat)

    _p()
    _p("╔" + "═" * 74 + "╗")
    _p("║" + "  GENESIS FALSIFICATION TEST — board item 0.3".center(74) + "║")
    _p("║" + f"  {time.strftime('%Y-%m-%d %H:%M')}  |  corpus: {args.corpus}  |  "
              f"identical documents per arm".center(74) + "║")
    _p("╚" + "═" * 74 + "╝")
    _p()
    _p("  Does replacing 30 regexes with an LLM extractor lift inference reach")
    _p("  above zero — and keep it there? Everything else is held constant.")

    if args.corpus in ("designed", "both"):
        run_corpus("designed", designed, args)
    if args.corpus in ("live", "both"):
        if live:
            run_corpus("live", live, args)
        else:
            _banner("LIVE CORPUS UNAVAILABLE")
            _p()
            _p(f"    No replayable text found in {args.live_db}.")
            _p("    Point --live-db at a Genesis memory database to run this arm.")

    corpus_notes(CORPUS, live)

    return 0


def _save_report(out: str) -> None:
    """Write whatever has been printed so far. Always safe to call."""
    try:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(_lines) + "\n")
        print(f"\n  Report saved to: {out}")
    except OSError as exc:
        print(f"\n  (Could not save report: {exc})")


if __name__ == "__main__":
    _out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "falsification_report.txt")
    for _i, _a in enumerate(sys.argv):
        if _a == "--out" and _i + 1 < len(sys.argv):
            _out = sys.argv[_i + 1]
        elif _a.startswith("--out="):
            _out = _a.split("=", 1)[1]
    # A run that gets as far as feeding both arms has spent real minutes of
    # model time. Saving in `finally` means a crash in the reporting code --
    # or a Ctrl-C -- still leaves the transcript on disk.
    try:
        _code = main()
    finally:
        _save_report(_out)
    sys.exit(_code)
