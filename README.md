# Archivist

A personal document Q&A assistant built on Retrieval-Augmented Generation (RAG).
Import your own documents (PDF, Markdown, TXT, DOCX, HTML, EPUB) and ask questions — answers are
grounded in your files and cite their sources.

Built with [LangChain](https://python.langchain.com/) and [LangGraph](https://langchain-ai.github.io/langgraph/)
as a learning project.

> **Status:** M3 done — six-format ingestion, incremental indexing, source citations,
> and offline document listing/removal. See [ROADMAP.md](ROADMAP.md).

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.13 (installed automatically by uv)
- A local OpenAI-compatible model server. The default setup uses LM Studio's headless engine
  [llmster](https://lmstudio.ai/docs/developer/core/headless) (no desktop app needed):

  ```bash
  curl -fsSL https://lmstudio.ai/install.sh | bash   # installs llmster + the `lms` CLI
  lms get qwen/qwen3.5-9b --mlx                      # chat model (pick the 8-bit MLX build)
  lms get qwen3-embedding-0.6b                       # embedding model (search; pick GGUF Q8)
  lms daemon up && lms server start                  # serve http://localhost:1234/v1
  ```

  Download models with `lms get <hub-name>`, not by copying files: the hub definition is what
  lets `reasoning_effort="none"` turn off "thinking". Without it the chat model is listed under
  its folder name and every answer takes minutes. The server must be running when
  embedding or answer generation is needed; `list` and `remove` work offline.
  Models load on first use and unload according to their configured idle TTL.

## Getting started

```bash
uv sync                    # create .venv and install dependencies
cp .env.example .env       # adjust settings if needed
uv run archivist --help
```

## Usage

```bash
uv run archivist ingest data/                       # load, split, embed and store documents
uv run archivist ask "How do I make tomato eggs?"   # answer with cited sources
uv run archivist ask "..." --top-k 2                # override how many chunks are retrieved
uv run archivist config                             # show the effective settings
uv run archivist list                               # list indexed file records
```

Supported inputs are PDF, Markdown, TXT, DOCX, UTF-8 HTML/HTM, and EPUB. Directory
ingestion is recursive and skips hidden files/directories. PDF citations include
page numbers; EPUB citations include internal section filenames. DOCX, HTML, and
plain text use file-level locations when no page/section is available.

Re-ingesting an unchanged source skips parsing, splitting, embedding, and writes
only when its saved profile, file hash, and source chunk ID/text manifest agree.
The file is still read for hashing, and stored chunk text is read for comparison.
Changed files replace their chunks and remove obsolete IDs, including when a file
shrinks or becomes empty. Identical contents at different source paths remain
separate document records. Settings can be overridden in `.env` (see `.env.example`).

Index profiles record embedding identifiers/endpoints, chunking, and relevant
software versions. Incompatible configurations and nonempty unprofiled indexes
are rejected; use a separate storage directory or rebuild rather than relabeling
old vectors. Existing compatible records without chunk manifests are reprocessed.
Text manifests do not validate embedding values or every metadata field, and a
model identifier alone cannot establish that the server's weights are unchanged.

`list` reads the persisted document registry without contacting the model server
or opening Chroma. It displays each source path, a shortened content hash, and
the ingestion timestamp. No registry or an empty registry produces an empty-list
message; an unreadable registry is reported as an error. Listing does not scan
the original documents or verify that their files still exist.

To remove one source from the index, run `uv run archivist remove "SOURCE"`,
replacing `SOURCE` with a source path printed by `list`. Relative paths are
resolved from the current directory; the original file need not still exist.
Removal deletes that source's chunks and registry records and preserves the
original file, other documents, and the index profile. It opens the existing
collection without an embedding client, so no model server is needed.

Missing or unreadable storage is an error, not an empty replacement index.
If vector deletion fails, registry records remain available for retry. If SQLite
deletion fails after vectors are gone, rerun the same remove command after
resolving the storage error. SQLite and Chroma do not share an atomic transaction.
Ingestion failures can likewise leave partial vector changes; successful sources
are committed individually. Retry ingestion after fixing the underlying error.
Run ingestion and removal sequentially; there is no cross-process writer lock.

## Evaluation

The baseline contains 12 questions over six fictional Cedar Notes documents in
`evals/`. Run commands from the repository root with the local model server running.

The following example uses this machine's verified single-variant model definition,
`archivist/qwen35-8bit`. It is configured in LM Studio locally and is not installed
by cloning this repository. On another machine, substitute an available API model
identifier and verify its loaded quantization. An unqualified Hub name can select
a different variant; `--chat-variant` and `--judge-variant` are descriptive labels.

```bash
uv run python scripts/validate_eval.py
lms ps --json                 # inspect loaded quantization, context and parallelism
uv run python scripts/eval_all.py \
  --chat-model archivist/qwen35-8bit \
  --chat-variant "MLX 8-bit" \
  --judge-model archivist/qwen35-8bit \
  --judge-variant "MLX 8-bit"
```

The unified command creates a fresh `storage/eval-runs/<run-id>/` directory,
indexes a snapshot of the corpus, generates answers, grades them, and saves a
validated `report.json`. Artifacts include:

- `inputs/`: case and corpus snapshots used for this run.
- `manifest.json`: parameters, fingerprints, software versions, and run status.
- `results.jsonl`: answers, retrieved passages, cited sources, and timings.
- `reference-grades/<batch-id>/`: grades and judge/rubric provenance.
- `report.json`: source recall, reference matches, and mean timings.

`storage/` is Git-ignored. Preserve completed runs; use fresh runs for changed
models or data. The report checks hashes, IDs, snapshots, and completed statuses.
To recompute an existing report without model calls, replace the two placeholders:

```bash
uv run python scripts/report_eval.py \
  storage/eval-runs/<run-id> \
  storage/eval-runs/<run-id>/reference-grades/<batch-id>
```

For memory-constrained comparisons, run preparation, generation, grading, and
reporting separately so you can unload the candidate before loading the judge:

```bash
ARCHIVIST_CHAT_MODEL=archivist/qwen35-4bit \
uv run python scripts/prepare_eval_run.py --chat-variant "MLX 4-bit"
# Use the newly printed run directory below.
uv run python scripts/run_eval.py storage/eval-runs/<run-id>
# Switch to the verified 8-bit judge in the model server before grading.
ARCHIVIST_CHAT_MODEL=archivist/qwen35-8bit \
uv run python scripts/judge_batch.py storage/eval-runs/<run-id> \
  --judge-variant "MLX 8-bit"
```

The local `archivist/qwen35-4bit` definition has the same machine-specific setup
requirement as the 8-bit definition. Record actual loaded settings before each
stage: MLX auto-fit overrode the requested context length in our comparison.
Use the same judge and data when comparing candidates. Source recall measures
retrieval coverage; reference matching is a model verdict and does not score
citation accuracy. Single-run timings without controlled warm-up are descriptive.
The verified comparison and its limitations are recorded in [ROADMAP.md](ROADMAP.md).

The M3 acceptance rerun on 2026-12-23 completed all 12 cases with 100% mean source
recall across the nine answerable cases and 11/12 reference matches (91.7%).
`cross-source-002` retrieved both required sources but contradicted itself about
whether conversation exports contain original files. The judge correctly rejected
that answer. This remains a known answer-quality limitation; the single run does
not establish that ingestion changes caused the difference from the M2 score.
Run `20261223T201021323716Z` and grading batch `20261223T201150686500Z` are preserved
locally under `storage/eval-runs/`; the saved report matches offline recomputation.

For isolated ingestion acceptance, the local sample-based command is:

```bash
uv run python scripts/mixed_formats_smoke.py
```

It copies `data/hash_sample.txt`, `data/lt3-lab1.pdf`, `data/sample.docx`,
`data/sample.html`, and `data/childrens-literature.epub` into a temporary directory,
generates Markdown there, and uses fake embeddings to verify six-format metadata,
unchanged skips, shrink cleanup, removal, and re-import. These local samples are
Git-ignored and must be supplied separately on another machine. The smoke does
not measure semantic retrieval or answer quality; the automated tests below do
not require these samples.

## Development

```bash
uv run pytest              # run tests
uv run ruff check .        # lint
uv run ruff format .       # format
```

## Documentation

- [AGENTS.md](AGENTS.md) — requirements, architecture, and conventions
- [ROADMAP.md](ROADMAP.md) — milestones and progress
