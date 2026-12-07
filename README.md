# OSA — agentic system + own LLM from scratch

**A personal AI/ML portfolio project.** This repository contains two things
that grew together:

1. **OSA** — an agent system. A local LLM (Qwen 8B served by Ollama) is
   wired to real tools (calculator, Python execution, web search, Wikipedia
   lookup, persistent memory) through native tool-calling. Every tool runs
   inside a **WSL2 + bubblewrap sandbox**. The model decides what to call
   and how to answer — there are no canned regex answers in the request path.
   > *Footnote: `inference/osa_bot.py` still contains dead regex code from
   > the old version. It is not part of the request path (the
   > `_try_hardcoded` / `_try_smalltalk` functions were removed and moved
   > to `legacy/`), but the file has not been cleaned up yet. Cleanup is
   > planned.*
2. **A language model trained from scratch** — not fine-tuned, not adapted.
   Own tokenizer, own architecture, own training loop, own evaluation
   harness. Currently a **152.98M-parameter Llama-architecture pilot**
   trained from zero on a 2.96B-token Russian/English/educational corpus.

The long-term goal is a **"hive"**: old, otherwise-idle devices acting as
one distributed model, with OSA as their operating system. That part is
design, not code, and this README does not claim otherwise.

> *The repository name still says `-1b`. That was the original target of
> the Stage 0 framework; the actual next model in the plan is a **500M
> parameter** one (~10B tokens), and this pilot is the 152M precursor to
> it. The `-1b` suffix is historical.*

**Status:** pilot at step **77,920 / 91,000** (85.6% of the run). The
current checkpoint (weights not published — they live in a private
Hugging Face repo) is not a general-purpose model — see
[Measured results](#measured-results) and [Limitations](#limitations).

---

## Measured results

Everything below is reproduced by `train2/eval_suite.py` and comes from
the reports in `train2/`. Numbers are quoted as measured — no rounding
in our favour.

### Perplexity (held-out, f16 GGUF, `n_ctx=512`)

| bucket | PPL | loss | top-1 | tokens scored | segments |
|---|---|---|---|---|---|
| ru | 7.7530 | 2.04808 | 61.3% | 32,768 | 128 |
| en | 4.4682 | 1.49699 | 69.2% | 32,768 | 128 |
| edu | 20.8511 | 3.03741 | 41.7% | 32,768 | 128 |

> **Caveat — the English held-out set is not clean.** Measured by a
> streaming scan of the corpus against the held-out windows
> (`train2/o21_leak_stream.py`, report `train2/O21_MEASUREMENT_CHECK.md`):
> **5.4% of English documents (111 of 2,057) appear verbatim in the
> training corpus**, with continuous matches up to **1,766 tokens**. Russian
> has one real paragraph plus HTML-template matches; edu only boilerplate.
> The English PPL above is therefore an **optimistic** estimate. The
> held-out set was deliberately *not* rebuilt, so all baseline numbers
> across the reports remain comparable — but the absolute value is
> inflated. Deduplication before the **500M-parameter** model stage is
> planned.

### Fact test (66 tasks, 33 ru + 33 en)

Scoring rule: the variant with the **highest sum of log-probability**.
The rule was chosen by calibrating on a control model (Qwen2.5-1.5B), not
by tuning it to our own checkpoint.

| model | score |
|---|---|
| Qwen2.5-1.5B (control) | **80.3%** (53/66) |
| our checkpoint 77,920 | **43.9%** (29/66) |

Our pilot is far from the control model — that gap is the honest result,
not a bug. The test is deterministic: five independent model loads gave
43.9% every time (spread 0.0 pp).

> **Caveat — the test is small.** 66 questions is a small sample. For the
> Russian subset the gap to chance is **not statistically significant**
> (p ≈ 0.10 in an external review), so the Russian half of the score
> should not be read as a real measurement of knowledge. The test will be
> extended to 400–600 items and given a continuous (not just
> multiple-choice) metric. Until then, treat 43.9% as a coarse
> indicator, not a precise score.

### GGUF inference speed (CPU, this machine)

| model | size | prompt eval | generation |
|---|---|---|---|
| `model-f16.gguf` | 291.82 MiB | 1552.39 ± 56.19 tok/s | 199.42 ± 4.10 tok/s |
| `model-q8_0.gguf` | 155.07 MiB | 2159.49 ± 76.75 tok/s | 373.88 ± 1.96 tok/s |

The `.pt` checkpoint and the GGUF are verified equivalent: **36/36
generation texts byte-identical**, PPL equal to 6 significant digits.

---

## Bugs we found

These are the real bugs we hit and how we caught them. Kept because
debugging is the part of the work worth showing.

- **fp16 autocast never actually enabled.** `torch.autocast` was guarded
  by `device == "cuda"`, but by that point `device` had already become
  `torch.device("cuda", local_rank)` — a `torch.device` object, not the
  string `"cuda"`, so the comparison was always `False` and autocast
  silently fell back to `device_type="cpu"`, which does not affect CUDA
  ops. fp16 training ran in fp32. Found by profiling: the run sat at 3.19
  TFLOP/s per rank, exactly 39% of the fp32 T4 peak, and the fp16 tensor
  core peak was 8× higher. Fixed by switching to `device.type == "cuda"`;
  throughput went from 3,477 to 7,863 tok/s per rank.
  (`train2/O9_PROFILE_REPORT.md`)
- **2 GPUs were training 2 independent models.** The forward pass went
  straight to `inner.model`, bypassing the DDP wrapper, so the reducer
  never ran `all-reduce` on gradients — each rank trained on its own
  shard. Measured it: the "wrong" path gave rank0/rank1 gradient sums
  of 63.81 vs 64.27 (different), the DDP path gave 56.49 vs 56.49
  (identical). (`train2/O11_REPO_ID_REPORT.md`)
- **Ranks desynchronised at checkpoint time.** Only rank 0 updated
  `last_ckpt`, so rank 1 triggered `save_checkpoint` + `barrier()` on
  every step while rank 0 called `all_reduce_mean(loss)` — the two ranks
  ended up in different collectives. In the real run this showed up as the
  logged loss **halving abruptly** (5.2315 → 2.6597) right after the
  first timed checkpoint, with the `[rank 1]` lines disappearing from the
  log at the same time (step 800 → 877). The collective counters in
  `train2/O12_RANK_SYNC_REPORT.md` confirmed the desynchronisation.
  Fixed by syncing the checkpoint timer across ranks.
  (`train2/O12_RANK_SYNC_REPORT.md`)
- **RoPE layout mismatch between PyTorch and llama.cpp.** Transformers
  uses split-half `rotate_half`; llama.cpp's `LLM_ARCH_LLAMA` expects
  interleaved Q/K. The GGUF looked broken — 10 of 24 generations came out
  empty. Isolated by loading the original weights both ways: original GGUF
  ↔ original+interleaved PyTorch and permuted GGUF ↔ permuted+split-half
  PyTorch both gave **100% top-1 agreement**, mean |Δ logp| 0.002. The
  converter's `undo_permute=True` is the required bridge.
  (`train2/O17_FIRST_LOOK_REPORT.md`)
- **Held-out leakage into the training corpus.** 5.4% of English
  held-out documents appear verbatim in train, up to 1,766 consecutive
  tokens. Found by a RAM-bounded streaming scan over the packed corpus
  with 64-token held-out windows. (`train2/O21_MEASUREMENT_CHECK.md`)

---

## Architecture

### The agent

```
Telegram / CLI
      │
      ▼
inference/agent_client.py        thin client → osa_agent.Agent
      │
      ▼
osa_agent/agent/loop.py          agent loop, limits, tool-call protocol
      │
      ├─► backends/ollama.py      Qwen 8B via Ollama (native tool_calls)
      └─► tools/registry.py       calculator · run_python · web · wiki · memory
                                        │
                                        └─► sandbox/ (WSL2 + bwrap)
```

- **Model:** Qwen 8B served locally by Ollama (`qwen3-nothink`), native
  tool-calling, `think=False`. That flag matters a lot: before it was set,
  a bot reply took **21.62 s** because Qwen3 emitted a thinking block; with
  `think=False` the same request takes **2.9–3.9 s**. The culprit was the
  system prompt, which switched thinking on (measured `think_len` 615–1759
  with it, 0 without). (`osa_agent/F_REPORT.md`)
- **Sandbox:** `bwrap --unshare-all --die-with-parent --new-session` inside
  WSL2, with a resident sandbox daemon (`sandbox/_wsl/sandboxd.py`).
- **Limits are enforced, not assumed:** max 8 tool steps per request, 3
  identical calls in a row → stop, 120 s total timeout, 8 KB result cap.
- **The request path contains no answer templates.** The old
  regex/keyword routing was moved to `legacy/` as a deliberate
  "tried and dropped" archive — see `legacy/legacy_regex.py`.
- **Memory:** SQLite store with FTS (`osa_agent/memory/store.py`).

### The pilot model

| | |
|---|---|
| parameters | **152,980,224** |
| architecture | Llama-compatible (RMSNorm, RoPE NeoX-style, SwiGLU, GQA) |
| layers / hidden | 12 / 768 |
| attention heads | 12 query / 4 KV (GQA) |
| vocabulary | 32,000 (own SentencePiece BPE, byte_fallback) |
| context | max_position_embeddings **2,048**; trained at seq **512** |
| training precision | fp16, SDPA, chunked cross-entropy, CUDA GradScaler |
| distributed | 2× Kaggle T4, manual DDP all-reduce |

**Corpus** (`train2/packed/meta.json`, uint16 token stream):

| bucket | documents | tokens |
|---|---|---|
| ru | 792,052 | 901,585,588 |
| en | 1,052,116 | 1,652,098,686 |
| edu | 10,855 | 405,718,330 |
| code | 55 | 3,938,865 |
| **total train** | | **2,963,341,469** (2.96B) |

Held-out is carved out of the same streams: ru 3,492 docs, en 2,057, edu 28.

**Training run:** 91,000 steps, 32,768 tokens/step (batch 8 × seq 512 ×
accum 4 × 2 ranks) — a token budget of ≈2.96B tokens. The corpus is
**sampled with random windows and replacement** (`step_rng(seed, step,
rank)` in `train2/train_pilot.py`), so 91,000 steps is a token budget
roughly equal to one epoch, **not** a guaranteed pass over every document.
Measured throughput **≈15,900 tok/s** summed across ranks
(7,950 tok/s per rank, MFU 11.2%, `train2/O12_RANK_SYNC_REPORT.md`).
The run is split across Kaggle sessions because Kaggle caps a session at
~12 h; step 77,920 is the last checkpoint uploaded.

---

## How to run

### The agent

```bash
# needs Ollama with a local model, and WSL2 for the sandbox
ollama pull qwen3-nothink
python -m osa_agent "Посчитай 2+2"
python -m osa_agent --tools      # list registered tools
```

Secrets are read from `.env` in the repository root (never committed;
see `.env.example`).

### The evaluation suite

```bash
# one checkpoint: PPL + generations + fact test
python train2/eval_suite.py --model train2/eval_77920/model-f16.gguf --name 77920

# compare two runs
python train2/eval_suite.py --compare 77920 77920_q8
```

The suite reads fixed token IDs — it never re-tokenizes text — and writes
machine-readable `results.json` plus a human-readable `summary.md` per run.
Fixtures (`train2/evals/facts.jsonl`, `prompts.txt`,
`heldout_segments.json`) are frozen so runs stay comparable.

A `.pt` checkpoint is accepted directly: the suite converts it to GGUF with
the standard converter and evaluates it through the same code path.

---

## Repository layout

| path | contents |
|---|---|
| `osa_agent/` | agent loop, backends, tools, sandbox, memory, tests |
| `inference/` | Telegram bot + thin client to the agent |
| `legacy/` | the discarded regex/keyword routing — archive, do not import |
| `train2/` | corpus packing, training loop, eval suite, measurement reports |
| `kaggle/` | the Kaggle training notebook |
| `model/`, `tokenizer/` | model building blocks, BPE tokenizer |
| `framework/`, `agents/` | earlier multi-agent framework (Stage 0 pipeline) |
| `scripts/`, `docs/` | tooling and notes |

---

## Limitations

- **The pilot is not a usable assistant.** 43.9% on the fact test against
  a 1.5B control model's 80.3%, and an English PPL that is optimistic
  because of the leak. It is a measurement artifact for a training
  pipeline, not a product.
- **The English PPL is inflated** by the held-out leak described above.
- **85.6% of the run is done** (77,920 / 91,000 steps), and the run has
  not been resumed since — the next steps need GPU time.
- **Deduplication is not done.** Internal train duplicates and
  train↔held-out overlap are still present in the corpus.
- **One language pair, one model size.** Everything here is a 152M pilot;
  the next planned model is **500M parameters** (~10B tokens), and the
  "hive" architecture is a plan, not a result.
- **The agent depends on a much stronger model than our own.** The agent
  runs on Qwen 8B; our trained model is not yet in the loop.

## What's next

1. Deduplicate the corpus (exact + near-dup via MinHash over 64-token
   windows; drop train documents overlapping held-out; re-run the leak
   scan; target: zero continuous matches ≥128 tokens outside known
   templates).
2. Resume training to 91,000 steps and measure the final checkpoint against
   the same frozen suite.
3. Scale the pilot toward the planned **500M-parameter** model (~10B
   tokens).
4. Bring our own model into the agent loop and measure whether it can drive
   tools at all.

---

## License

MIT — see [LICENSE](LICENSE).
