# Running the falsification test — Windows, RX 9070 XT

Board item **0.3**. The question: v1's extractor is 30 regexes producing
fragments like `dogs PREDATES "using smell"`. Swap in an LLM extractor —
does inference reach leave zero and stay there?

Four commands.

---

## 0. Back up first *(two minutes, the only irreversible step)*

```bat
backup_genesis_data.bat
```

Then copy `backups\` somewhere off this machine. `data\` is gitignored, so
`genesis_memory.db` and `interaction_log.db` (~3,000 logged conversations)
exist in exactly one place, and `fresh_start_genesis.bat` deletes them after
a single `YES`.

`preflight.bat` **fails** without a backup. That is deliberate.

---

## 1. Get the code

```bat
update_genesis.bat
```

---

## 2. Start a local model

```bat
start_llm.bat
```

Fully automatic: probes for a server already running → finds or installs
Ollama (winget, else a direct silent install) → starts the background
service → pulls `qwen3:8b` (~5 GB) → verifies a real generation before
reporting ready. Nothing to download by hand, no window to keep open, and
no environment variable to set — it writes `.llm_endpoint`, which the test
discovers on its own.

<details>
<summary>If it fails, or you'd rather use something else</summary>

Any OpenAI-compatible server works; the test probes ports **11434**, **8080**
and **1234** in that order.

- **LM Studio** — <https://lmstudio.ai>, search `Qwen3 8B`, download a
  Q4_K_M, then Developer → Start Server (port 1234).
- **llama.cpp directly** — `setup_llamacpp.bat`, or
  `setup_llamacpp.bat -Backend rocm` for RDNA4, or `-Backend cpu`.
  Fastest, most setup. Port 8080.
- **Manual** — put any Qwen3-8B Q4_K_M `.gguf` in `models\`, extract
  llama.cpp into `llama\`, then:
  ```bat
  llama\llama-server.exe -m models\Qwen3-8B-Q4_K_M.gguf ^
      --host 127.0.0.1 --port 8080 -c 8192 -ngl 99 --jinja
  ```

Throughput does not matter here — this reads a few dozen documents.
Backend benchmarking is board item 0.2b and comes afterwards.
</details>

---

## 3. Check

```bat
preflight.bat
```

Verifies Python, the backup, the v1 database, that a server answers, and
that it actually generates — discovering the endpoint and the model name the
same way the test does. Each failure names its own fix.

---

## 4. Run it

```bat
cd project-genesis
python falsification_test.py --corpus both
python falsification_test.py --corpus live --glossary
```

---

## Reading the result

**Use the `live` corpus.** The designed corpus is hand-written prose that
happens to suit the old regexes, so it measures a ceiling, not a diagnosis —
the script prints a construct warning saying so.

| Metric | v1 live DB | Meaning |
|---|---|---|
| **Inference reach** | **0** derived over live concepts | *The headline.* Did it leave zero and stay there? |
| **Bridge nodes** | **5** | Concepts appearing as both subject and object — what makes chains possible |
| **Max chain** | **2** | Longest reasoning path |
| **Singleton rate** | **~91%** | Concepts appearing exactly once — the garbage proxy |
| Total relations | **89** over 162 concepts | After eight months |

*(Baselines read from the live DB and from `falsification_test.py`. The
`relation_inferences` table holds 4 rows from earlier runs; reach over the
sampled live concepts is 0, which is the figure the experiment moves.)*

### Before believing any verdict

**Check `LLM extractor: N calls, M failures` first.** A run where the
transport broke produces the same column of zeros as a genuine negative.
The harness now prints `VOID` and refuses a verdict when ≥50% of calls fail
— but a *partial* failure rate still deserves a look.

- **Many failures** → connection problem, not a finding. The diagnostics
  name the model, endpoint and last error.
- **Low `triples kept` vs `proposed`** → the prompt or the canonicalizer is
  rejecting good output. Fixable, not a verdict.
- **Reach rises and stays** → the extractor was the bottleneck; v1 is
  salvageable (board 0.4).
- **Reach stays at zero with healthy call counts** → the problem is above
  the extractor; the rewrite is justified on evidence.

Paste the whole output back, including the diagnostics lines.
