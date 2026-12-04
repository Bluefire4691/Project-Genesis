# Project Genesis

An attempt to build a system that has continuity, chooses what to learn, and
knows what it knows — local-only, on consumer hardware, with provenance on
every belief.

**Start here: [`PROJECT_BOARD.md`](PROJECT_BOARD.md)** — the plan, the current
task, and the ledger of decisions with their reasoning.

---

## Where the project actually is

Two trees live side by side, and the distinction matters before you read
anything else:

| | What it is | State |
|---|---|---|
| **[`project-genesis/`](project-genesis/)** | **v1**, the symbolic architecture. 26k lines of `src/`, 1,416 tests, a GUI, 36 shipped milestones. | **Measurably plateaued.** Retained as reference and comparison baseline. |
| **[`genesis-v2/`](genesis-v2/)** | **v2**, being built now on modern ML. 112 tests, no model required to run them. | Phase 0. Compute abstraction and the trust lattice have landed. |
| **[`docs/v2/`](docs/v2/)** | The v2 design record: research survey, architecture, evaluation criteria, corpus, epistemics, salvage audit. | Current. |

### Why v1 stopped

Not for want of effort or features. For one measurable reason:

- 89 relations over 162 concepts, after eight months of running
- maximum reasoning chain: **2 hops**
- 5 bridge nodes (concepts appearing as both subject and object — what makes a
  chain possible at all)
- ~91% of concepts appear exactly once
- six subsystems — goals, values, inference programs, contradiction detection,
  belief revision, source trust — that never produced a single row outside of
  tests

The root cause sits at the bottom: open-domain relation extraction was
implemented as **30 regexes**, which emit sentence fragments rather than
concepts (`dogs PREDATES "using smell"`). Every faculty above it was a correct
algorithm computing over a graph with no structure in it.

The second cause has no single line of code: **v1 ran for eight months without
an evaluation harness**, so there was no way to tell a stalled system from a
slow one. v2 builds the scoreboard before the player.

### What v2 changes

- a local LLM as a **linguistic organ** (extraction, reflection, phrasing) —
  all accumulated state stays in Genesis's own memory, with provenance
- embeddings and learned retrieval in place of a hand-built graph
- prediction error and learning progress in place of authored constants
- **hardware portability as a requirement, not a preference.** CUDA is an
  optimization, never an assumption; vendor strings outside
  `genesis/backends/` fail CI
- **integrity labels enforced in Python**, because delimiter defenses are
  theater against a frozen model — it infers speaker role from writing style,
  not from tags

What has *not* changed is the goal: continuity, self-direction, accumulated
individuality, calibrated self-knowledge.

---

## Running things

The current task is board item **0.3**, the falsification test — it decides
whether v1's upper layers get salvaged or rewritten.
**[`RUN_FIRST_TEST.md`](RUN_FIRST_TEST.md)** is the runbook: four commands,
Windows, starting with a backup.

```bash
# v2 contract tests — no GPU, no model, no network
cd genesis-v2 && pip install -e ".[dev]" && python -m pytest tests/ -q
python tools/lint_vendor_strings.py .

# v1 regression suite (needs WordNet)
cd project-genesis && python -m pytest -q
```

Both suites and the repo-hygiene checks run in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

The `.bat` files at the root are the Windows entry points:
`start_llm.bat` (installs and starts a local model unattended),
`preflight.bat` (checks everything the test needs, and refuses to pass without
a backup), `backup_genesis_data.bat`, `update_genesis.bat`,
`launch_genesis.bat` (v1 GUI), `fresh_start_genesis.bat` (destructive).

---

## Reading order

1. [`PROJECT_BOARD.md`](PROJECT_BOARD.md) — plan, status, decision ledger
2. [`docs/v2/ARCHITECTURE_V2.md`](docs/v2/ARCHITECTURE_V2.md) — what v2 is
3. [`docs/v2/EVALUATION.md`](docs/v2/EVALUATION.md) — the criteria that decide
   whether any of it worked
4. [`docs/v2/SALVAGE_AUDIT.md`](docs/v2/SALVAGE_AUDIT.md) — what ports from v1,
   and the do-not-relearn list
5. [`project-genesis/CLAUDE.md`](project-genesis/CLAUDE.md) — conventions for
   working in this repository

Documents describing v1 carry a banner saying so. Dated snapshots and session
logs keep the figures that were true when they were written rather than being
quietly updated — a log that gets edited is not a log.

---

## Ground rules

- **Local-only, always.** No cloud AI APIs at runtime. The continuity and
  individuality claims are incoherent if the mind runs in someone else's
  datacenter.
- **Errors are data, not stop conditions.** No bare `except: pass`; everything
  caught goes to the structured error log.
- **Genesis never discards data.** Attention decides what is active, not what
  exists.
- **Don't remove a lower layer to simplify a higher one.**
- **No component that no metric misses.** If disabling it doesn't degrade a
  named measurement, delete it.
- Development happens on `claude/extract-genesis-repo-fn5vW`, never on `main`.
