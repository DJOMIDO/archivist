# Roadmap

Living plan for **Archivist**. Requirements and conventions live in [AGENTS.md](AGENTS.md).
Update this file whenever the plan changes, and add an entry to the [Changelog](#changelog).

**Status legend:** ⬜ Not started · 🟡 In progress · ✅ Done · ⏸️ Deferred

| Milestone | Title | Status | Branch |
| --- | --- | --- | --- |
| M0 | Project scaffolding | ✅ | `chore/project-scaffolding` |
| M1 | Minimal RAG pipeline (MD/TXT) | ✅ | `feat/minimal-rag-pipeline` |
| M1.5 | Local model runtime evaluation | ✅ | `refactor/openai-compatible-llm-provider` |
| M2 | Evaluation baseline | ✅ | `feat/eval-baseline` |
| M3 | Multi-format ingestion | ✅ | `feat/multi-format-loaders` |
| M4 | Agentic RAG with LangGraph | 🟡 | `feat/langgraph-agent` |
| M5 | Retrieval quality | ⬜ | `feat/retrieval-improvements` |
| M6 | Web UI (Streamlit) | ⬜ | `feat/streamlit-ui` |

Large milestones may be split into several smaller branches; record them under the milestone.

---

## M0 — Project scaffolding ✅

**Goal:** a clean, reproducible Python project that runs an empty CLI and an empty test suite.
**Learning focus:** `uv` workflow, `src/` layout, config & secrets handling.

- [x] Initialize `uv` project with a pinned Python (3.13)
- [x] `pyproject.toml` with metadata, deps and console-script entry point (`archivist.cli:app`)
- [x] `src/archivist/` package skeleton and `tests/`
- [x] `.gitignore` (venv, caches, `.env`, `data/`, `storage/`)
- [x] `.env.example` (Ollama URL, model, chunking, retrieval settings; optional LangSmith vars)
- [x] README with setup and dev commands
- [x] Config module (`pydantic-settings`, `ARCHIVIST_` prefix, range + cross-field validation)
- [x] Typer CLI skeleton with `config` command
- [x] ruff + pytest configured; config and CLI tests (settings cache cleared per test)
- [x] VS Code workspace settings: format on save with Ruff

**Done when:** `uv run archivist --help` works and `uv run pytest` passes.

---

## M1 — Minimal RAG pipeline (MD/TXT) ✅

**Goal:** end-to-end RAG on plain-text documents from the CLI.
**Learning focus:** Documents, text splitters, embeddings, vector stores, retrievers, prompt + LLM chain (LCEL).

- [x] Load `.md` / `.txt` files (single file and directory; hidden files/dirs skipped)
- [x] Split into chunks (Chinese/English sentence separators); keep `source` + `start_index` metadata
- [x] Install Ollama and pull a chat model and an embedding model
- [x] Embed with Ollama and persist to Chroma (stable chunk IDs → idempotent re-ingest)
- [x] Build a retriever (top-k similarity with distances; optional max-distance cut-off)
- [x] Answer chain: grounded prompt, "not found" fallback (zh/en), citations mapped to sources in code
- [x] CLI: `archivist ingest <path>`, `archivist ask "<question>" [--top-k N]` (via `pipeline.py`)
- [x] Tests for every module plus an offline end-to-end pipeline/CLI test (31 tests, no network)

**Done when:** ingesting a folder of notes and asking a question returns a grounded answer with sources.

**Known limitations (deferred):** with `retrieval_max_distance` unset every question reaches the
LLM; the small model sometimes cites passages while saying it found nothing (seen with a French
question); a stopped Ollama shows a raw traceback; sources print as absolute paths.

---

## M1.5 — Local model runtime evaluation ✅

**Goal:** stop depending on Ollama specifically (openness and lock-in concerns) by talking to any
local OpenAI-compatible server.
**Learning focus:** provider abstraction — only the two model factories should change.

- [x] Switch `get_embeddings` / `get_chat_model` to `langchain-openai` with a configurable base URL
  (only the two factories, config and CLI wiring changed; all 31 existing tests passed unchanged)
- [x] Evaluate candidates: LM Studio (GUI closed source), `mlx-lm` server (MIT), llama.cpp
  `llama-server` (MIT) — chose LM Studio's engine (served by Bionic / `lms`); others not needed
- [x] Go/no-go criteria: thinking can be disabled (`reasoning_effort="none"` → 0 reasoning
  tokens), embedding model loads on demand (JIT, 60 min idle TTL), API runs as a background
  service (`--run-as-service`) without a window. Generation is ~8–11 s with the 8-bit model
  (Ollama's 4-bit build was ~2–8 s); try the 4-bit MLX build in M2's model comparison
- [x] Rebuild the index (different runtime/quantization ⇒ different vectors)
- [x] Friendly CLI error when the model server is unreachable (instead of a traceback)
- [x] Update AGENTS.md tech stack, README, `.env.example`

**Done when:** the full test suite passes and `ingest` / `ask` work against the chosen runtime.

---

## M2 — Evaluation baseline ✅

**Goal:** measure quality before optimizing, so later changes are comparable.
**Learning focus:** LangSmith tracing, datasets, evaluators.

- [x] Enable LangSmith tracing via env vars
- [x] Small golden dataset (12 Q&A pairs over a six-document sample corpus)
  - [x] Seed corpus and 3 cases with validated loading and offline tests
  - [x] Expand to 7 cases over indexing, backup, and privacy documents, including
    a cross-source question and two unanswerable questions
  - [x] Expand to 12 validated cases across six source documents
  - [x] Include three unanswerable questions, French answer and refusal cases,
    and two questions requiring multiple sources
- [x] Retrieval check (is the expected source retrieved?) and answer check (LLM-as-judge or reference match)
  - [x] Verify standalone local reference judge on saved `indexing-001`: valid
    structured output and a matching-reference verdict for the correct SHA-256 answer
  - [x] Check the reference judge rejects a SHA-256 answer with an appended
    contradictory MD5 claim, explaining the contradiction
  - [x] Extract `ReferenceGrade`, reference-judge prompt, and dependency-injected
    `grade_reference`; add six offline cases for payload/verdict handling, request
    failure propagation, and strict output fields (104 tests overall)
  - [x] Verify standalone batch reference grading with judge provenance and coverage:
    12/12 graded, 12/12 reference matches for the recorded run
  - [x] Extract typed `ReferenceGradeRecord` and lazy `iter_reference_grades`;
    six new offline cases cover ordered snapshots, false verdicts, partial failure,
    and invalid case/answer IDs (110 tests overall)
  - [x] Add three offline script cases for persisted true/false grades, provenance,
    unchanged answers, and failures before/after the first grade (113 tests overall)
  - [x] Standalone batch prototype saves all 12 cases as JSONL with retrieved
    sources/distances, answers, citations, and separate retrieval/generation timings
  - [x] Extract dependency-injected `run_eval_case` with typed result records;
    verify single retrieval, reference isolation, citations, timing boundaries,
    and empty-context behavior offline (44 tests passing overall)
  - [x] Standalone source-recall scoring reads saved JSONL, checks result IDs and
    question alignment, and excludes unanswerable cases from the mean
  - [x] Extract and test reusable source-recall calculation: full/partial/zero
    recall, duplicate sources, and N/A for empty expectations (52 tests overall)
  - [x] Define manual answer-review criteria: correctness, completeness, and
    citation support; calibrate on `cross-source-002` and `privacy-002`
  - [x] Persist two manual reviews for the first batch and verify their answer
    and citation snapshots against the original result rows
  - [x] Verify standalone review validation rejects an altered answer snapshot
    and passes again after restoring the original text
  - [x] Add strict review models and reusable `load_reviews` with ten offline
    tests for snapshots, field types, duplicate reviews, and run association
    (62 tests passing overall)
  - [x] Complete all twelve rubric-based reviews and summarize answer-quality scores
    - [x] Verify standalone summary distinguishes review coverage (2/12, 16.7%)
      from reviewed-subset pass rates and withholds the full-dataset pass rate
    - [x] Extract pure `summarize_reviews` and typed `ReviewSummary`; verify
      partial/full coverage and each failed criterion (67 tests overall)
  - [x] Manual smoke check in isolated `storage/eval-smoke`: all four added cases
    (backup recovery, privacy, cross-source answer, unsupported encryption)
    behaved as expected, including citations and refusal behavior
  - [x] Re-ingest six documents (six chunks) and smoke-test `cross-source-002`:
    both expected sources were cited, but the answer contradicted itself
  - [x] Confirm `privacy-002`: complete French refusal without citations;
    the documents do not specify external diagnostic data retention
- [x] Record baseline scores in this file
  - [x] Verify standalone SHA-256 fingerprints for raw case-file bytes and a
    sorted mapping of corpus-relative paths to supported-file content hashes
  - [x] Extract typed `EvalFingerprints` and reusable `fingerprint_eval_data`;
    verify unchanged data, case formatting, document content, renaming, ignored
    files, corpus relocation, and empty-corpus rejection (74 tests overall)
  - [x] Capture run settings and bind fingerprints to index construction
    - [x] Verify offline configuration preview with explicit model-variant label,
      selected non-secret parameters, data fingerprints, and installed versions
    - [x] Add strict `RunParameters` and ten offline cases for JSON round trips,
      invalid parameter values/types, and unexpected secret fields (84 tests overall)
    - [x] Prepare an isolated run with copied input files, matching fingerprints,
      recorded parameters/software, and a fresh six-chunk index; verify indexed status
    - [x] Run all twelve cases from the prepared manifest using its recorded
      parameters; confirm completed status, matching IDs/questions and snapshot hashes
    - [x] Extract `load_indexed_run` and add eleven offline preflight tests:
      eligible state/schema, snapshot matching, index presence, software versions,
      and existing-result protection (95 tests overall)
    - [x] Add three offline workflow tests with real local Chroma and fake models:
      snapshot/recorded-parameter isolation, partial-result preservation on generation
      failure, and no indexed status on preparation failure (98 tests overall)
- [x] Verify standalone report binds completed generation/grading, input hashes,
  answer/reference snapshots, IDs, counts, and finite non-negative timings
- [x] Extract `build_eval_report` and add thirteen offline cases for metric
  denominators/means, mismatched metadata, changed snapshots, missing grades,
  and invalid timings (126 tests overall)
- [x] Provide one command for preparation, execution, grading, and reporting
  - [x] Verify `scripts/eval_all.py` creates a fresh run and saves validated `report.json`
  - [x] Add two offline unified-entry tests for separate candidate/judge models,
    saved reports, stop-on-failure, and restored environment/argv (128 tests overall)
- [x] Measure latency (retrieve / generate) alongside quality
- [x] Compare chat models on the same set: Qwen3.5-9B MLX 8-bit (current) vs 4-bit
  - [x] Verify both local MLX weight directories report 4/8 quantization bits
  - [x] Inspect service: on 2026-11-01 the unqualified hub key resolved to and
    had loaded 4-bit; selecting an already downloaded 8-bit option via `lms get`
    did not change its default on 2026-11-02
  - [x] Add local single-base definitions `archivist/qwen35-4bit` and
    `archivist/qwen35-8bit`; verify service quantization metadata and reasoning controls
  - [x] Load and verify `archivist/qwen35-8bit`: 8-bit weights and parallelism 1;
    requested context 8192 was reported as 50432 (saved local load-profile snapshot)
  - [x] Complete verified 8-bit control `20261102T104331523050Z` with the fixed
    8-bit judge; attach before/after loaded-model observations and validate report
  - [x] Load verified 4-bit/parallel 1 (reported context 92672, requested 8192)
    and prepare `20261102T105018572021Z`; dataset and non-model parameters match
    the 8-bit control, with the preflight model observation attached
  - [x] Generate all twelve 4-bit answers and verify unchanged snapshots and
    post-generation 4-bit/parallel 1/context 92672
  - [x] Rerun both verified aliases with a fixed verified judge, parallelism 1,
    matching requested context and recorded actual load profiles. Treat differences
    as practical runtime observations when MLX auto-fit prevents equal effective context.

- [x] Document evaluation commands, artifacts, model provenance, and comparison limits
- [x] Final checks: 128 tests, Ruff lint/format, and 12-case dataset validation

**Done when:** one command runs the eval and baseline numbers are recorded.

**Verified quantization comparison (2026-11-02):**

| Metric | MLX 8-bit | MLX 4-bit |
| --- | --- | --- |
| Candidate model | `archivist/qwen35-8bit` | `archivist/qwen35-4bit` |
| Run | `20261102T104331523050Z` | `20261102T105018572021Z` |
| Grading batch | `20261102T104456095520Z` | `20261102T105639547639Z` |
| Mean source recall (9 answerable cases) | 100% | 100% |
| Reference matches (same 8-bit judge) | 12/12 | 12/12 |
| Mean retrieval time | 0.228 s | 0.171 s |
| Mean generation time | 5.187 s | 3.788 s |
| Requested context / parallelism | 8192 / 1 | 8192 / 1 |
| Observed candidate context / parallelism | 50432 / 1 | 92672 / 1 |

Both use the same dataset fingerprints, non-model generation/retrieval parameters,
and `reference-v1` rubric. Both saved reports pass offline provenance/snapshot
validation. Loaded-model observations confirm each candidate's quantization;
`judge-models-before.json` in the 4-bit run confirms the fixed 8-bit judge at
context 50432 and parallelism 1. Artifacts remain in local `storage/eval-runs/`.

The 4-bit run's mean generation time was about 27.0% lower in this experiment.
These are single runs without controlled warm-up; MLX auto-fit produced different
effective contexts. Treat timing differences as practical runtime observations,
not a quantization-only causal estimate. Matching judge verdicts on twelve cases
do not establish general quality equivalence or citation accuracy. Earlier
unqualified-model runs below remain historical observations with unverified
quantization.

**Recorded single-run results (quantization not independently verified):**

Answer run: `20261028T214751612403Z`; grading batch: `20261101T204407833512Z`.
Artifacts live under local `storage/eval-runs/`. The offline report validates their
association before calculating metrics.

Chat: `qwen/qwen3.5-9b`, user-labeled MLX 8-bit, temperature 0.2, thinking off.
The unqualified hub key is not a quantization pin: on 2026-11-01 its selected
and currently loaded variant was verified as 4-bit. Historical manifests preserve
the supplied 8-bit label, but do not prove which weights served those earlier
requests. Do not use these runs as a verified 8-bit control or relabel them as
4-bit without historical evidence; rerun both variants with verified selection.
Embeddings: `text-embedding-qwen3-embedding-0.6b`. Chunk size/overlap: 1000/200;
retrieval k=4 with no distance threshold. Judge: the same model/variant at
temperature 0, thinking off, using rubric `reference-v1`.

| Metric | Result |
| --- | --- |
| Corpus / cases | 6 documents / 12 questions |
| Mean source recall | 100% across 9 answerable cases |
| Reference-grade coverage | 12/12 |
| Reference matches | 12/12 (100%) |
| Mean retrieval time | 1.310 s |
| Mean generation time | 13.865 s |

Case-file SHA-256: `121ef4e82882deceb33130cf88cf68f5cfe318a308b6d9f6ab24cd243524580d`.
Corpus SHA-256: `ef021c03839850ce5eec2bbcaf0be714b18d63518895643bff3734f94a588f5f`.

These are single-run measurements without controlled warm-up; timings include
request overhead. Reference matching is a local-model judgment, not independently
verified factual accuracy, and citation accuracy is not automatically scored.
The three unanswerable cases are excluded from source recall but included in
reference grading. Report module/tests and one-command execution are verified;
unified-entry regression tests also pass. The verified 4-bit/8-bit comparison is complete; documentation
closeout is complete. M2 is done with 128 offline tests passing.

**Unified-command confirmation run:** `20261101T223119480432Z`, grading batch
`20261101T223350953139Z`, with the same recorded data fingerprints, 8-bit model
labels, and parameters. Source recall is 100% across nine answerable cases;
reference matches are 12/12. Mean retrieval/generation times are 1.418/9.617 s.
The saved `report.json` matches a fresh offline recomputation. These uncontrolled
single-run timing differences do not establish an SSD or other causal speedup.

**Preliminary batch observations (not the final reproducible baseline):**

Run: `20261028T131020882835Z.jsonl`; full reviews:
`20261028T131020882835Z.complete.reviews.json` under local `storage/eval-results/`.
The original two-review example is retained separately. Review coverage is 12/12;
correctness, completeness, citation behavior, and all-criteria pass counts are each
12/12. Mean source recall over nine answerable cases is 100%; the three unanswerable
cases are excluded from that metric. The assistant inspected the saved answers
against rubric v1 and the corpus, including the ten newly recorded judgments;
these scores are not independent human ratings or a separately calibrated judge.
This single small-corpus run does not erase the earlier contradictory smoke answer.
This earlier batch lacked the run configuration/snapshot capture used by the
recorded baseline above. Its reviews remain separate from the newer run.

---

## M3 — Multi-format ingestion ✅

**Goal:** ingest all target formats with rich metadata and incremental indexing.
**Learning focus:** document loaders, metadata design, idempotent pipelines.

- [x] Loader registry keyed by file extension
  - [x] Verify a standalone MD/TXT dispatch prototype returning `list[Document]`
  - [x] Refactor loaders into a package and preserve existing imports (128 existing tests pass)
  - [x] Add offline tests for dispatch, unsupported extensions, and multi-Document flattening
- [x] PDF loader (page numbers in metadata)
  - [x] Verify a standalone pypdf text-extraction prototype on a multi-page PDF
  - [x] Extract `load_pdf` and verify unchanged real-PDF smoke output
  - [x] Add tests for page text, metadata, empty pages, and missing files
  - [x] Include page identity in chunk IDs to avoid cross-page collisions
  - [x] Register PDF discovery and verify mixed-format recursive loading
- [x] DOCX loader
  - [x] Verify a standalone docx2txt prototype returning one Document per file
  - [x] Extract `load_docx` and verify unchanged smoke output
  - [x] Test text/metadata, empty content, and missing/corrupt files
  - [x] Register DOCX discovery and verify mixed-format loading
  - [x] Smoke-test real DOCX ingestion and grounded answers with source citations
- [x] HTML loader (strip boilerplate)
  - [x] Verify a standalone Beautiful Soup prototype on a controlled UTF-8 HTML file
  - [x] Extract `load_html` and verify unchanged smoke output
  - [x] Test cleanup/metadata, bodyless fragments, empty content, and missing files
  - [x] Register `.html`/`.htm` discovery and verify mixed-format loading
  - [x] Smoke-test HTML ingestion and grounded answers with source citations
- [x] EPUB loader (chapter/section metadata)
  - [x] Inspect EPUB spine order and internal content-file identities in a standalone prototype
  - [x] Verify spine-ordered text extraction with internal file paths as section metadata
  - [x] Extract `load_epub` and verify unchanged smoke output
  - [x] Test reading order/filtering/metadata/errors on generated EPUB input
  - [x] Register EPUB discovery and verify mixed-format loading
  - [x] Smoke-test real EPUB ingestion and grounded answers with section citations
  - [x] Include section identity in chunk IDs
- [x] Metadata: `file_type`, `page`/`section`, `ingested_at`, `content_hash`
  - [x] Verify standalone streaming SHA-256 fingerprints of raw file bytes
  - [x] Extract `hash_file` into `metadata.py` and verify unchanged smoke output
  - [x] Test known digests, content changes, path independence, binary bytes, and errors
  - [x] Verify standalone UTC ISO 8601 ingestion timestamp construction
  - [x] Extract immutable `FileMetadata` and explicit-time `build_file_metadata`
  - [x] Test metadata fields, UTC normalization, timezone rejection, and hash/time independence
  - [x] Verify standalone file-metadata merging and propagation through splitting
  - [x] Extract `attach_file_metadata`, preserving Document fields and validating source identity
  - [x] Test page/section propagation, Document ID preservation, copy isolation, and source rejection
  - [x] Integrate file metadata into ingestion with an explicit timestamp
  - [x] Add pipeline regression coverage for metadata read through a reopened Chroma instance
- [x] Document registry + content-hash dedup; replace chunks of changed files
  - [x] Verify a standalone SQLite registry prototype keyed by canonical source path
  - [x] Extract connection-injected registry initialization/read/upsert functions
  - [x] Test registry persistence and source-keyed updates
  - [x] Integrate registry saves after successful vector writes
  - [x] Test committed success records and preservation of missing/existing records on indexing failure
  - [x] Verify read-only content classification (unchanged smoke and three automated branches)
  - [x] Extract `get_content_status` and test all branches without modifying registry records
  - [x] Verify standalone deterministic index-profile fingerprinting
  - [x] Extract explicit validated `IndexProfile` and deterministic fingerprint function
  - [x] Test profile serialization, deterministic hashing, index-field sensitivity, and rejected inputs
  - [x] Verify standalone profile-table initialization and matching-profile readback
  - [x] Verify profile mismatch rejection preserves the saved baseline
  - [x] Extract profile-table initialization, integrity-checked lookup, and compatibility enforcement
  - [x] Test profile persistence, mismatch/corruption preservation, and legacy registry rejection
  - [x] Verify standalone rejection of unprofiled non-empty Chroma collections
  - [x] Extract `pipeline.ensure_index_compatible` and verify unchanged smoke behavior
  - [x] Test profile compatibility across the registry and Chroma collection
  - [x] Enforce index-profile compatibility before CLI ingestion
  - [x] Test CLI profile persistence and rejection before ingestion with existing data preserved
  - [x] Enforce index-profile compatibility during evaluation preparation
  - [x] Test evaluation profile provenance and stop-before-ingest behavior on compatibility failure
  - [x] Verify a read-only query-profile prototype comparing requested embedding model and endpoint
  - [x] Commit-ready checkpoint: registry persistence and ingestion/evaluation profile guards (227 offline tests)
  - [x] Extract `pipeline.ensure_query_compatible` and verify the read-only smoke
  - [x] Test query configuration match/refusal without registry writes
  - [x] Enforce read-only query-profile checks before CLI model/store setup
  - [x] Test CLI query refusal before model/store setup
  - [x] Check evaluation query configuration before result/manifest writes
  - [x] Test evaluation query refusal preserves the prepared run
  - [x] Validate embedding compatibility before querying existing indexes
  - [x] Query-guard checkpoint: committed CLI/evaluation protection (239 offline tests)
  - [x] Demonstrate unchanged registry content with partially missing vectors
  - [x] Compare expected/actual chunk ID sets, including equal-count mismatches
  - [x] Detect replaced chunk text despite unchanged IDs using per-chunk digests
  - [x] Extract a pure chunk text-manifest builder with duplicate-ID/length checks
  - [x] Test chunk text-manifest construction before adding registry persistence
  - [x] Verify standalone SQLite chunk-manifest persistence across connections
  - [x] Extract source-keyed manifest initialization/read/upsert with strict JSON types
  - [x] Test manifest persistence, replacement, missing/empty distinction, and invalid data
  - [x] Extract read-only source manifest comparison against Chroma IDs/text
  - [x] Test source comparison across missing/empty/matching/damaged indexes
  - [x] Commit manifest persistence/comparison foundation (269 offline tests)
  - [x] Save file metadata and its manifest in one SQLite transaction
  - [x] Test atomic success and rollback before enabling unchanged-file skipping
  - [x] Persist per-source expected manifests after successful vector indexing
  - [x] Test ingestion manifest provenance, empty files, and failure preservation
  - [x] Enable conservative unchanged-file skipping and report skipped-file counts
  - [x] Test no parse/split/embed/write on skipped files and conservative refusal cases
  - [x] Guard skipping with index configuration compatibility and registry/vector consistency checks
  - [x] Commit unchanged-file skipping (292 offline tests)
  - [x] Verify standalone replacement removes obsolete source IDs after upsert
  - [x] Extract source-scoped obsolete-ID cleanup with missing-expected-ID refusal
  - [x] Test cleanup isolation, empty replacements, missing IDs, and delete failures
  - [x] Clean up obsolete IDs after upsert and before saving each source's new manifest
  - [x] Integrate changed-file cleanup and test shrink/empty/failure/retry behavior
  - [x] Commit changed-file replacement and cleanup (303 offline tests)
- [x] CLI: `archivist list`, `archivist remove <source>`
  - [x] Prototype sorted registry listing without model/vector-store calls
  - [x] Extract source-sorted `list_records` returning typed file metadata
  - [x] Test empty and sorted read-only registry listing
  - [x] Wire `archivist list` without initializing missing storage or model clients
  - [x] Test CLI listing and update usage documentation
  - [x] Extract/test registry listing and wire/test the read-only CLI command
  - [x] Commit offline document listing (310 offline tests)
  - [x] Prototype atomic source-scoped registry record/manifest removal
  - [x] Extract `delete_file_records` with atomic deletion and repeat-safe return value
  - [x] Test full/partial/missing record deletion and second-DELETE rollback
  - [x] Add vector-first `remove_document` with post-delete emptiness verification
  - [x] Extract/test registry removal and vector-first pipeline removal with retry behavior
  - [x] Open existing Chroma without an embedding client and wire offline CLI remove
  - [x] Test maintenance factory without embeddings and missing-store/collection refusal
  - [x] Wire/test offline CLI removal and document usage
  - [x] Commit offline source removal (332 offline tests)
- [x] Include page/section in answer context and displayed citations
  - [x] Preserve EPUB section identity in context, Citation records, and CLI display
  - [x] Include PDF page numbers in numbered answer context
  - [x] Map passage references to unique source/page records in citation order
  - [x] Preserve source paths separately from page-aware citation display
  - [x] Smoke-test real PDF ingestion and verify answer citations against PDF pages
- [x] Re-run M2 eval

**M3 final acceptance:**

- [x] Run isolated six-format import/repeat/shrink/remove/re-import smoke
- [x] Run a fresh local-model M2 evaluation and record provenance/results
- [x] Complete README/architecture/roadmap closeout and final checks

**Done when:** a mixed-format folder ingests cleanly, re-ingesting is a no-op, and citations show page/section.

**M3 acceptance — 2026-12-23:** 332 offline tests pass, Ruff lint and formatting
pass for 89 Python files, and all 12 evaluation cases validate. The isolated
six-format smoke passed with five copied local samples and generated Markdown:
6 files, 31 loaded Documents, 477 chunks; repeat ingestion skipped all six with
storage unchanged, Markdown shrink removed obsolete chunks, and HTML removal/
re-import preserved the original file and skipped other sources. Fake embeddings
verify ingestion behavior and metadata, not semantic quality.

The fresh real-model run is `20261223T201021323716Z`, grading batch
`20261223T201150686500Z`. Its saved report matches an offline recomputation;
all six real-index source manifests match Chroma. Case/corpus and prompt hashes
match the historical 8-bit M2 run `20261102T104331523050Z`.

| Metric | M3 rerun |
| --- | --- |
| Cases / answerable source-recall cases | 12 / 9 |
| Mean source recall | 100% |
| Reference-grade coverage | 12/12 |
| Reference matches | 11/12 (91.7%) |
| Mean retrieval time | 0.249 s |
| Mean generation time | 5.482 s |

Candidate/judge: verified `archivist/qwen35-8bit`, safetensors 8-bit; candidate
temperature 0.2, judge temperature 0, reasoning disabled. Requested chat context/
parallelism: 8192/1; observed before and after the run: 50432/1. Post-run inspection
also confirms Qwen3-Embedding-0.6B GGUF Q8_0, loaded context 8192. Single-run
timings include request overhead and have no controlled warm-up.

`cross-source-002` retrieved both exports and backup sources, but the answer first
claimed conversation exports include originals, then said they do not. Manual
inspection confirms the contradiction; reference-v1 correctly rejected it. Keep
the failure as recorded answer-quality evidence rather than rerunning to select
a passing result. This single observation does not attribute the score change
to ingestion. Reference matching is a judge verdict, not an automatic citation-
accuracy score. Contradictory cross-source generation remains for M4/M5 work.

Known storage limits: text manifests check IDs/text, not embedding values or all
metadata. Profiles do not detect changed server weights behind the same model
identifier. SQLite and Chroma are not jointly atomic; operations are retryable
but may leave partial vector changes on failure. Writers are sequential, with
no cross-process locking. These limits are documented in README and AGENTS.

---

## M4 — Agentic RAG with LangGraph 🟡

**Goal:** replace the linear chain with a LangGraph agent and support multi-turn chat.
**Learning focus:** state, nodes, edges, conditional routing, tools, checkpointers / memory.

- [x] Define graph state (messages, retrieved docs, etc.)
  - [x] Add LangGraph dependency (resolved version 1.3.6); verify graph imports
  - [x] Verify a standalone single-node graph with a typed state update
  - [x] Verify an empty node update preserves the input question
  - [x] Verify a partial update adds a query while preserving the original question
  - [x] Extract the initial question/query state into `agent/state.py`
  - [x] Verify standalone message-history merging with `MessagesState`
  - [x] Integrate message merging into `AgentState` and verify the project import
  - [x] Add offline state behavior tests for message append/update and field preservation
    - [x] Verify message append preserves question/query fields (1 targeted test)
    - [x] Verify a same-ID message replaces the existing message in place
  - [x] Verify a standalone retrieved-results field can replace old results with an empty list
  - [x] Add retrieved document/distance pairs to `AgentState` with replacement semantics
  - [x] Test retrieved-result replacement, empty clearing, and metadata/distance preservation
- [x] Retriever as a tool; agent decides whether to retrieve
  - [x] Verify a standalone `@tool` input schema and direct invocation with demo output
  - [x] Verify tool-call content/artifact output preserves document metadata and distances
  - [x] Connect the tool to dependency-injected retrieval and preserve structured results
  - [x] Test retrieval-tool schema, filtering, content/artifacts, empty results, and errors offline
    - [x] Verify query-only schema, filtering, artifacts, and call identity (1 targeted test)
    - [x] Verify empty/all-filtered results and propagation of store failures
  - [x] Execute selected tool calls in the graph and copy retrieval artifacts into state
    - [x] Verify `ToolNode` in a standalone graph using a handcrafted AI tool call
    - [x] Verify a collector copies the single search result artifact into `retrieved`
    - [x] Extract batch-aware `collect_results` into `agent/nodes.py`
    - [x] Test batch ordering/history isolation, empty results, rejected inputs, and graph integration
      - [x] Verify latest-batch order/history isolation and input preservation (1 targeted test)
      - [x] Verify empty results and rejection of missing or invalid tool-result messages
      - [x] Verify tool execution and collection together in an offline compiled graph
  - [x] Let the model select retrieval through tool binding and conditional routing
    - [x] Verify standalone local-model tool selection for a greeting and a document question
    - [x] Extract a dependency-injected decision node that returns an AI message update
    - [x] Test decision-node history/prompt forwarding, partial updates, and failure handling offline
      - [x] Verify prompt/history forwarding and one-message updates for direct replies and tool requests
      - [x] Verify non-AI/invalid-tool-call rejection and model-error propagation
    - [x] Verify conditional routing from model decisions to tools or END in a standalone graph
    - [x] Extract the graph builder into `agent/graph.py` with explicit dependencies
    - [x] Test graph routing, no-search behavior, and retrieval state updates offline
- [x] Document relevance grading node
  - [x] Verify standalone structured relevance judgments for useful and unrelated passages
  - [x] Extract relevance schema/prompt and dependency-injected grading
  - [x] Test relevance payload/verdict handling, strict output validation, and error propagation offline
    - [x] Verify both verdicts, prompt placement, and exact JSON question/passage payloads (2 targeted tests)
    - [x] Verify invalid output rejection and propagation of grader failures
  - [x] Verify standalone relevance filtering preserves original documents/metadata/distances
  - [x] Filter retrieved passages in a node while preserving metadata/distances and explicit empty results
  - [x] Test grading-node verdict combinations, empty inputs, and failure preservation offline
    - [x] Verify all/partial/no relevant results, question payloads, and original document/distance preservation
    - [x] Verify empty-input no-call behavior and input preservation on early/partial grading failure
  - [x] Add offline grading/node tests and integrate grading into the graph
    - [x] Route collection through the required relevance grader and preserve both decision branches
    - [x] Verify mixed/all-rejected/empty search results replace old retrieval state in graph tests
  - [x] Verify the integrated decision/retrieval/grading graph against the local model
- [x] Query rewrite node + loop with a retry limit
  - [x] Verify standalone structured query rewriting from a question and previous search queries
  - [x] Extract the rewrite schema/prompt and dependency-injected rewrite helper
  - [x] Test rewrite payloads, normalization, strict validation, and error propagation offline
    - [x] Verify prompt/payload fidelity, prior-query preservation, typed output, and whitespace normalization
    - [x] Verify nonblank/type/field validation and propagation of rewriter failures
  - [x] Verify a standalone bounded rewrite-counter loop, including a zero limit
  - [x] Add rewrite state/node and configurable per-turn retry limits
    - [x] Add a nonnegative `agent_max_rewrites` setting (default 2) and optional per-turn `rewrite_count` state
    - [x] Test nonnegative limits, negative rejection, and environment overrides
    - [x] Verify a standalone per-turn initializer resetting query/results/count without input mutation
    - [x] Extract the initializer into `agent/nodes.py` and test history/state preservation
      - [x] Extract `prepare_turn` and verify unchanged smoke output
      - [x] Test fresh/stale search-state initialization and history/input preservation
    - [x] Wire initialization before decision and verify graph-level stale-state reset
    - [x] Verify a rewritten query becomes a fresh tool request and increments the rewrite counter
    - [x] Extract `create_rewrite_node` using the latest AI search batch and fresh tool-call IDs
    - [x] Test rewrite-node query extraction, count updates, input preservation, and failures
      - [x] Verify single/batched search payloads, fresh request IDs, count increments, and input preservation
      - [x] Verify invalid latest-message contexts are rejected without calling the rewriter
      - [x] Verify rewrite failures preserve the input state and counter
  - [x] Integrate bounded retry routing and test success/exhaustion/failure paths offline
    - [x] Verify/extract a router that rewrites only empty results while budget remains
    - [x] Test retry-budget boundaries, zero/over-limit counts, and invalid router limits
    - [x] Wire grading through rewrite/finish routing and return rewritten calls directly to tools
    - [x] Give the graph an execution-step budget derived from its rewrite limit
    - [x] Test successful retry/early stop, exhaustion/zero limits, and failure paths in the compiled graph
      - [x] Verify rejection followed by one successful retry stops early with exact query ordering
      - [x] Verify empty/all-rejected searches exhaust limits zero/one/two/six with matching fresh call IDs
      - [x] Verify retry-stage failures propagate and stop further searches
  - [x] Verify real-model rewriting inside the graph after a scripted initial retrieval miss
- [x] Answer generation node with citations
  - [x] Verify standalone reuse of `answer_question` with filtered passages, page citations, and empty-context refusal
  - [x] Add answer state/reset behavior and a dependency-injected generation node
    - [x] Add optional nullable `Answer` state and clear it at each turn, with stale-answer regression coverage
    - [x] Extract `create_generation_node` to return an Answer and one AI message from filtered passages
  - [x] Test filtered-context isolation, citation mapping, refusal, and generation failures offline
    - [x] Verify raw tool artifacts are excluded from generation input and citations map to filtered passages
    - [x] Verify zh/en empty-context refusal skips the model and generation failures preserve input state
  - [x] Integrate generation after retrieval finishes and verify the local-model graph
    - [x] Add a required answer-model dependency and route retrieval finish through generation
    - [x] Update graph callers/tests for the final AI answer and verify end-to-end citations/refusal
      - [x] Update all eighteen baseline graph cases for the answer-model dependency and final message
      - [x] Verify filtered passage renumbering/citations and all-filtered no-model refusal end to end
      - [x] Verify generation failure propagates from the compiled graph
- [ ] Multi-turn memory via checkpointer (thread id per session)
  - [x] Verify standalone in-memory message accumulation and thread isolation
  - [x] Inject a checkpointer into the agent graph and test history plus per-turn resets
    - [x] Accept an optional externally supplied checkpointer in the graph factory
    - [x] Verify agent message accumulation/isolation without model-server calls
    - [x] Register Answer/Citation in an explicit checkpoint serializer and test typed restoration
      - [x] Verify standalone explicit-allowlist serialization of Answer and nested Citation
      - [x] Extract the serializer factory and inject it into the memory saver
      - [x] Test complete state restoration including documents, messages, answers, and citations
    - [x] Test restored decision history and per-turn reset after a completed RAG turn
    - [x] Verify agent thread isolation in model inputs and saved checkpoint histories
  - [x] Add SQLite checkpoint durability and verify complete agent-state round trips
    - [x] Add the SQLite saver dependency (resolved version 3.2.0)
    - [x] Verify standalone message restoration across closed/reopened SQLite connections
    - [x] Extract a path-injected SQLite saver context manager with explicit connection cleanup
    - [x] Test parent-directory creation and connection closure on success/exception
    - [x] Test full RAG state recovery and next-turn continuation through a fresh SQLite connection/graph
    - [x] Verify standalone cross-process message restoration and thread isolation
    - [x] Add cross-process persistence regression coverage
  - [ ] Verify grounded follow-up resolution using conversation history before grading/generation
- [ ] CLI: `archivist chat`
- [ ] Re-run M2 eval and compare with M1/M3

**Done when:** follow-up questions work in `chat` and eval is not worse than the chain baseline.

---

## M5 — Retrieval quality ⬜

**Goal:** improve answer quality using measured experiments.
**Learning focus:** chunking strategies, MMR, hybrid search, reranking, metadata filtering.

- [ ] Chunk size / overlap experiments (format-aware splitting, e.g. Markdown headers)
- [ ] Embedding model comparison (`qwen3-embedding` 0.6b vs 4b vs 8b: quality vs indexing time)
- [ ] Qwen3-Embedding query instruction prefix (`Instruct: ...\nQuery:` on queries only); a
  5-note spot check on 2026-10-07 showed no clear gain, so measure on the M2 eval set first
- [ ] Calibrate `retrieval_max_distance` from eval data (off by default in M1)
- [ ] Structured answer output (`found` flag + text) so a not-found answer can never carry
  citations, instead of relying on the model to follow the prompt
- [ ] Multi-granularity (parent-document) retrieval: match small chunks, give the LLM their
  enclosing Markdown section; pairs naturally with header-aware splitting
- [ ] MMR retrieval
- [ ] Hybrid retrieval (BM25 + vectors)
- [ ] Reranking step
- [ ] Evaluate contradictory cross-source answers, including the M3 `cross-source-002` failure
- [ ] Metadata filters (by file type / source)
- [ ] Record each experiment's eval result here

**Done when:** at least one change shows a measurable improvement and is kept as the default.

---

## M6 — Web UI (Streamlit) ⬜

**Goal:** a simple local web interface over the same core modules.
**Learning focus:** separating core logic from interfaces, streaming responses.

- [ ] File upload → ingestion
- [ ] Chat view with streaming answers
- [ ] Show cited sources per answer
- [ ] Document list / remove

**Done when:** everything doable in the CLI is doable in the UI.

---

## Backlog ⏸️

- OCR for scanned PDFs
- More formats (PPTX, CSV/XLSX, images)
- LangGraph Studio / LangGraph server deployment
- Optional cloud provider (OpenAI / GitHub Models) selectable via config
- Watch a folder and auto-ingest changes
- Show sources as paths relative to the data directory
- User feedback on answers (e.g. `ask` prompts y/n, logged locally) to grow the eval set

---

## Changelog

- **2027-01-02** — Complete the SQLite checkpoint durability checkpoint.
  The owner verified seven checkpoint cases; full checks pass with 430 offline
  tests, Ruff lint, and formatting for 125 Python files. The context manager
  creates parent directories, configures typed serialization, and closes on
  success/failure. Complete RAG state restores across reopened connections and
  graphs; subprocess tests confirm message durability and thread isolation.
  Grounded semantic follow-up resolution, CLI chat, and the M4 evaluation
  comparison remain pending.

- **2027-01-02** — The owner verified independent-process restoration for
  two messages in session A and isolation of session B. Next automate those
  three subprocess invocations using the current interpreter, an isolated
  temporary database/working directory, explicit arguments, and a timeout.
  User process-persistence regression verification is pending.

- **2027-01-02** — The owner verified six checkpoint cases, including
  complete RAG state recovery and continuation through a new SQLite connection
  and graph. Next run a small database-path/message script in independent
  Python processes, checking saved history for the same thread and isolation
  for another thread. User cross-process smoke verification is pending.

- **2027-01-02** — The owner verified five checkpoint tests and the Ruff
  multi-context correction. SQLite connection lifecycle coverage is complete.
  Next test a completed cited RAG answer across closed/reopened database
  connections and freshly compiled graphs, including typed Answer/Citation/
  Document recovery and a subsequent direct reply with retained history and
  reset transient fields. Assistant verification passes; user regression
  verification and cross-process persistence remain pending.

- **2027-01-02** — The owner verified SQLite restoration through the
  imported context-manager factory and an automatically created nested path.
  Next add lifecycle regressions proving the connection is usable inside
  the context and closed after both success and an exception, with exception
  propagation preserved. User lifecycle-test verification is pending.

- **2027-01-02** — The owner verified standalone SQLite message restoration
  across fresh connections/savers/graphs. Next extract `open_sqlite_checkpointer`
  into the checkpoint module: create parent directories, use the registered
  serializer, and close the connection on context exit. Assistant checks pass
  nested-path restoration and closed-connection behavior; user helper smoke
  and lifecycle/durability tests remain pending.

- **2027-01-02** — Verified memory checkpoint commit `e1a30bf` and the
  owner-added `langgraph-checkpoint-sqlite` dependency (locked to 3.2.0).
  Begin SQLite durability with a temporary database and a new connection,
  saver, and compiled graph for each call. Pass the explicit project serializer
  through the SqliteSaver constructor and close each connection explicitly.
  Assistant reconnect verification passes; user smoke and cross-process
  durability checks remain pending.

- **2027-01-02** — Complete the in-memory checkpoint foundation. The owner
  verified three checkpoint cases covering typed state restoration, decision
  history recovery with per-turn resets, and isolation of model inputs/saved
  histories by thread. Full checks pass with 426 offline tests, Ruff lint, and
  formatting for 123 Python files. The graph accepts an optional injected saver;
  the explicit serializer registers Answer/Citation. This checkpoint does not
  provide process-restart durability or establish grounded follow-up resolution;
  SQLite persistence and semantic multi-turn behavior remain pending.

- **2027-01-02** — The owner verified both checkpoint tests: typed state
  restoration and a completed RAG turn followed by restored decision history
  with reset transient fields. Next add thread-isolation regression coverage,
  checking that session B receives only its own message and does not change
  session A's saved history. User isolation-test verification is pending.

- **2027-01-02** — Rechecked the complete serializer round-trip regression
  (1 passed) and current tracked M4 worktree. Next test an actual checkpointed
  RAG turn followed by a direct reply: restore saved message history into the
  decision model, retain past messages, and reset query/results/answer/rewrite
  count for the new turn. Assistant offline verification passes with the
  explicit serializer; user graph-memory test verification is pending.

- **2026-12-26** — The owner verified both serializer-factory and memory-
  saver smokes. Next add a complete agent-state round-trip test covering Unicode
  questions, query/count values, message IDs/types, Document text/metadata and
  distance, and nested Answer/Citation types. Compare retrieved pair contents
  through unpacking because msgpack normalizes tuple containers to lists.
  User serialization regression verification is pending.

- **2026-12-26** — The owner verified Answer/Citation typed restoration
  through the explicit serializer allowlist. Next extract
  `create_checkpoint_serializer` into `agent/checkpointing.py` and inject it
  into the memory saver, leaving graph construction independent of serializer
  setup. User factory/saver verification and regression tests are pending.

- **2026-12-26** — The owner verified agent checkpoint message counts
  two/four/two. Assistant full-RAG checks also restore history and reset old
  per-turn data, but the default serializer warns that custom Answer/Citation
  types are unregistered. Add an explicit allowlist for those two types before
  full-state tests/SQLite persistence. A strict-mode serializer probe restores
  Answer/Citation, Document, and message types successfully. Retrieved pair
  containers normalize from tuples to lists; nodes already unpack both forms,
  so round-trip tests will compare document/distance values. User serializer
  smoke verification is pending.

- **2026-12-26** — The owner verified the standalone in-memory checkpoint
  smoke. Next inject an optional `BaseCheckpointSaver` into `build_agent_graph`
  and pass it to compilation, preserving existing no-checkpointer callers.
  Assistant offline agent checks produce message counts two/four/two for
  repeated and isolated threads while resetting per-turn fields. User graph
  injection verification is pending; typed full-state durability is next.

- **2026-12-26** — Verified generation checkpoint commit `3e1b79f` and a
  clean tracked M4 branch before this roadmap update. Begin conversation memory
  with an offline `InMemorySaver` graph: each call supplies only a new message,
  repeated thread IDs accumulate messages, and different threads are isolated.
  Assistant verification passes; user smoke verification is pending. In-memory
  checkpointing is the teaching prototype; SQLite durability and grounded
  follow-up resolution remain required for the milestone.

- **2026-12-26** — Complete the grounded-generation checkpoint. The owner
  verified thirty-three node and twenty-one graph cases plus the real-model
  rewrite/retrieve/grade/generate smoke with a note citation. Full checks pass
  with 423 offline tests, Ruff lint, and formatting for 119 Python files.
  Generation consumes filtered passages, records Answer/citations, appends one
  AI message, refuses empty context without calling the model, and propagates
  failures. Each turn clears stale answers; greetings remain direct replies
  with no document Answer. Persistent conversation state, CLI chat, and the M4
  evaluation comparison remain pending; general factual/citation accuracy is
  not established by these integration checks.

- **2026-12-26** — The owner verified twenty graph cases, including
  filtered passage renumbering to citation [1], retained PDF page references,
  and all-filtered refusal without a generation-model call. Next verify that
  an answer-model failure after successful retrieval/grading propagates out
  of the compiled graph; user final boundary-test verification is pending.

- **2026-12-26** — The owner verified all eighteen updated baseline graph
  cases with the final answer message. Next add end-to-end answer/refusal cases:
  discard the first raw passage, map final citation [1] to the retained PDF page,
  and refuse without a model call when both passages are filtered out. Raw tool
  artifacts remain available for tracing. User answer-level tests are pending.

- **2026-12-26** — The owner verified the real-model graph now produces
  a cited final AI answer after one rewrite: the retained note supports the
  unchanged-file answer and maps to `notes.md`; greetings bypass retrieval and
  have no references. Next update existing graph tests with an independent fake
  answer-model fixture and final-message assertions. All eighteen adjusted
  baseline cases pass in a temporary test copy; user repository-test updates
  and end-to-end generation boundary coverage remain pending.

- **2026-12-26** — Rechecked all thirty-three node tests successfully,
  including no-model Chinese/English refusal and generation-error propagation
  with unchanged input. Next require a plain answer chat model in the graph,
  route retrieval finish through generation, and update the real-model smoke.
  Assistant in-memory graph checks pass direct replies, cited answers, exhausted
  refusal, and retry-then-answer paths. Existing graph test arguments/message
  assertions must then be updated for the final AI message; user integration
  verification is pending.

- **2026-12-26** — The owner verified thirty targeted node cases,
  including generation-input isolation from raw discarded tool artifacts,
  original-question use, filtered citation/page mapping, one AI message update,
  and input preservation. Next test Chinese/English empty-context refusal
  without model invocation plus generation-error propagation without partial
  answer/history updates. User boundary-test verification is pending.

- **2026-12-26** — The owner verified the generation-node smoke with a
  cited Answer and empty-context refusal. Next add a node test using a public
  chat-model-start callback to inspect actual prompt messages, exclude discarded
  raw tool content, preserve the original question, map the filtered passage's
  citation/page, and leave the input state unchanged. User test verification
  is pending.

- **2026-12-26** — The owner verified forty-seven node/graph cases after
  adding nullable answer state and stale-answer reset coverage. Next extract
  `create_generation_node`, receiving a plain chat model and reusing
  `qa.answer_question` with only filtered state passages. The node returns an
  Answer plus one AI message, including the existing empty-context refusal.
  User node-smoke verification is pending.

- **2026-12-26** — The owner verified the standalone generation smoke:
  a scripted cited answer maps to PDF page 2 and empty context returns refusal
  without references. Next add an optional nullable `Answer` field to graph
  state and clear it in `prepare_turn`, extending existing initializer and
  graph reset tests to prevent old answer leakage while preserving history.
  User state/reset verification is pending.

- **2026-12-26** — Verified rewrite checkpoint commit `6eb5313` and a clean
  tracked M4 branch before this roadmap update. Begin grounded generation by
  reusing `qa.answer_question`, `Answer`, and existing citation mapping. First
  demonstrate filtered document/distance inputs, a page-aware citation, and
  empty-context refusal with a scripted chat model. Generation will consume
  filtered state passages rather than raw tool artifacts; user smoke
  verification is pending.

- **2026-12-26** — Complete the bounded query-rewrite checkpoint. The owner
  verified the real-model graph with a mock store returning an initial miss:
  greetings perform zero rewrites; the document question rewrites once, searches
  again, and retains one passage with matching AI/tool message pairs. This
  confirms integration, not improved semantic retrieval quality. The prior full
  checks pass with 416 offline tests and Ruff lint/format (118 files); the final
  smoke-script change is checked separately. Grounded generation and persistent
  multi-turn chat remain pending.

- **2026-12-26** — The owner verified eighteen graph cases, including
  retry-stage rewrite/search/grading failures that propagate without later work.
  Full checks pass with 416 offline tests, Ruff lint, and formatting for 118
  Python files. Success, exhaustion, zero limits, and failure paths are covered.
  Next adapt the existing local-model smoke to return no passages on the first
  search and one passage on the retry, confirming real-model rewriting inside
  the graph. User final smoke verification is pending before rewrite closeout.

- **2026-12-26** — The owner verified fifteen graph cases, including all
  eight empty/all-rejected exhaustion combinations at limits zero/one/two/six.
  Exact search sequences, counts, and fresh matching call IDs pass. Next test
  failures in rewrite, retried search, and retried grading, verifying exceptions
  propagate without later work. User failure-test verification is pending.

- **2026-12-25** — The owner verified seven graph cases, including a
  rejected passage followed by one successful rewrite/search and early stop.
  Next test exhaustion for empty and all-rejected searches at rewrite limits
  zero/one/two/six, checking exact search sequences, counts, and unique matching
  tool-call/result IDs. Assistant offline checks pass all eight new cases;
  user verification is pending.

- **2026-12-25** — The owner verified six baseline graph cases after
  bounded-loop wiring and caller updates. Next add a successful-retry case:
  reject the first retrieved passage, rewrite once, retain the second passage,
  and stop before spending the remaining budget. Assistant offline verification
  passes exact query order, count/history updates, and one decision call;
  user integration-test verification is pending.

- **2026-12-25** — The owner verified all ten retry-router cases. Next
  close the graph loop from grading through rewrite back to tools, keeping
  preparation outside the cycle. Require explicit rewriter/max-rewrites inputs
  and update existing callers (baseline tests use zero retries). Set an explicit
  graph step budget of `10 + 4 * max_rewrites` for the current topology; assistant
  offline exhaustion checks pass for zero/two/six rewrites with one initial
  search plus the configured additional searches. User integration is pending.

- **2026-12-25** — The owner verified the retry-router smoke: useful
  passages finish retrieval, empty results rewrite while budget remains, and
  exhausted/zero budgets finish. Next test below/at/above-limit counts and
  rejection of negative, boolean, float, or string limits in the core router.
  User router tests are pending before graph-loop wiring.

- **2026-12-25** — The owner verified twenty-nine targeted node cases,
  including rewrite request/validation failures with unchanged state/count.
  Next introduce a pure retry router returning rewrite/finish labels: finish
  when relevant passages exist or the rewrite budget is exhausted, otherwise
  rewrite. Router limits must be nonnegative integers; user smoke verification
  and router tests remain pending before closing the graph loop.

- **2026-12-25** — The owner verified twenty-seven targeted node cases,
  including rejected missing-AI, latest-direct-reply, and wrong-tool contexts
  without a rewriter call or state mutation. Next test request failures and
  invalid rewritten queries after valid search context, preserving the original
  query/results/history/count and returning no partial update.

- **2026-12-25** — The owner verified twenty-four targeted node cases,
  including single/multiple search-query extraction, one-step count updates,
  fresh request IDs, exact rewrite payloads, and input preservation. Next reject
  missing AI context, a latest direct reply after an older search, and wrong-tool
  requests without invoking the rewriter. User rejection tests are pending.

- **2026-12-25** — The owner verified the imported rewrite-node smoke after
  restoring its standard-library/LangChain imports. Begin offline cases for
  one/multiple prior search queries, count increments, fresh request IDs, exact
  rewrite payloads, and preservation of the input state. User tests and failure
  coverage remain pending before bounded routing integration.

- **2026-12-25** — The owner verified a scripted rewrite becomes a fresh
  search request with a one-step count update. Next extract the rewrite node:
  read search wording from the latest AI message, validate the rewritten query,
  clear retrieval results, increment the counter, and append a fresh tool-call
  request. Routing will enforce the budget; user node verification is pending.

- **2026-12-25** — The owner verified six graph cases after adding the
  per-turn initializer, including stale-state reset on a direct reply with
  preserved history. Next demonstrate turning one validated rewritten query
  into a fresh search tool call and a one-step count update, before extracting
  the rewrite node and adding bounded loop routing. User verification is pending.

- **2026-12-25** — The owner verified twenty-two targeted node cases,
  including fresh/stale per-turn initialization and deep input/history
  preservation. Next route START through `prepare_turn` before decision,
  with a graph-level direct-reply case proving stale query/results/count
  reset even when retrieval is bypassed. User integration verification is pending.

- **2026-12-25** — The owner verified the turn-reset smoke through the
  imported project initializer with unchanged output. Next test fresh and
  stale search-state inputs with multi-message history, checking the exact
  reset update and preservation of the original state. User tests and graph
  entry wiring remain pending.

- **2026-12-25** — The owner verified the standalone initializer returns
  a current-question query, empty retrieval results, and zero rewrite count;
  the original count remains unchanged. Next move `prepare_turn` into the
  project node module and update the smoke import before adding tests and
  wiring it as the graph entry node.

- **2026-12-25** — The owner verified seven configuration tests, including
  zero/two rewrite limits, negative rejection, and environment overrides. Next
  demonstrate a per-turn initializer returning a fresh question-derived query,
  empty retrieval results, and zero rewrite count while preserving message
  history and leaving its input state unchanged. User initializer verification
  is pending; graph wiring will follow node extraction/tests.

- **2026-12-25** — The owner verified the settings default of two after
  adding the rewrite limit, optional state counter, and environment example.
  Next add config cases for limits zero/two, rejected negative limits, and
  environment overrides. Per-turn counter initialization and rewrite-node
  integration remain pending.

- **2026-12-25** — The owner verified the standalone loop at rewrite limits
  zero and two. Next add `agent_max_rewrites` to settings (default 2, zero
  disables additional searches) and optional `rewrite_count` to graph state.
  The limit counts additional rewrite/search rounds after the initial retrieval;
  the graph will initialize the counter for each turn. Config/state integration
  and validation tests remain pending.

- **2026-12-25** — The owner verified all eight offline rewrite-function
  cases, including empty/blank/type/field validation and request-error
  propagation. Next demonstrate a standalone bounded graph loop with a
  rewrite counter and limits of zero/two before introducing configurable
  per-turn retries in the RAG graph. User loop verification is pending.

- **2026-12-25** — The owner verified both initial offline rewrite cases
  (2 passed), covering typed output, whitespace normalization, prompt/payload
  fidelity, Unicode questions, and prior-query list preservation. Next reject
  empty/blank/non-string/missing/extra-field outputs and propagate rewriter
  request failures before adding rewrite state and bounded routing.

- **2026-12-25** — The owner verified the reusable rewrite function against
  the local model, receiving `unchanged files ingestion handling` for the
  unchanged-file question. Begin offline cases for prompt/payload fidelity,
  prior-query list preservation, typed output, and whitespace normalization.
  User test verification and failure cases are pending.

- **2026-12-25** — The owner verified the standalone real-model query-rewrite
  smoke as expected. Next extract the strict nonblank query schema, prompt,
  and dependency-injected `rewrite_query` into `agent/rewriting.py`, leaving
  model setup in the script. Assistant offline checks cover payload fidelity,
  whitespace normalization, and preservation of the prior-query list; user
  module verification is pending.

- **2026-12-25** — Verified relevance checkpoint commit `33199f4` and a
  clean tracked M4 branch before this roadmap update. Begin bounded query
  rewriting with a standalone structured query generated from the original
  question and prior search wording. The strict nonblank query schema and
  wrapper construction pass offline; user real-model verification is pending.
  Rewriting must preserve the question and does not establish improved recall
  without subsequent retrieval/evaluation.

- **2026-12-25** — Complete the relevance-grading checkpoint. The owner
  verified the integrated real-model graph: the greeting bypasses retrieval
  and grading, while the document question retrieves one passage and retains
  it after grading. The prior final checks pass with 372 offline tests and
  Ruff lint/format (109 files). Two standalone real-model relevance examples
  and offline filtering cases verify this functionality, not general judge
  accuracy. The graph currently ends after grading; bounded query rewrites,
  grounded generation, and persistent chat remain pending.

- **2026-12-25** — The owner verified all five targeted graph cases after
  relevance integration. Full checks pass with 372 offline tests, Ruff lint, and
  formatting for 109 Python files. Mixed/all-rejected/empty retrieval cases
  replace old state and preserve raw tool artifacts. The integrated graph's
  final real-model smoke remains pending before relevance-node closeout.

- **2026-12-25** — The owner verified both existing graph routes with the
  required grader dependency: search invokes grading and direct replies bypass
  it. Next add compiled-graph cases for mixed/all-rejected/empty search results,
  clearing seeded old retrieval state while preserving raw tool artifacts and
  the message history. User integration-test verification is pending.

- **2026-12-25** — The owner verified twenty targeted node cases, including
  empty-input no-call behavior and failure before/after a successful verdict
  without partial input mutation. Next require a relevance grader in the graph
  factory, route collection through grading, and update its script/test callers.
  Assistant offline checks cover direct replies, kept passages, and rejected
  passages; user graph-integration verification is pending.

- **2026-12-25** — The owner verified seventeen targeted node cases,
  including all/partial/no relevant results, original question payloads despite
  a different retrieval query, metadata/distances, original Document identity,
  and input preservation. Next test empty-input no-call behavior and grading
  failure before or after a completed verdict without partial input mutation.

- **2026-12-25** — The owner verified the filtering smoke through the
  imported `create_grading_node`, preserving one of two original passages and
  its source/page/distance. Begin node tests for all/partial/no relevant results,
  original-question grading despite a different retrieval query, input
  preservation, and document metadata/distances. User test verification is pending.

- **2026-12-25** — The owner verified the standalone filtering loop:
  two original passages yield one kept passage with its original source/page
  metadata and distance. Next extract `create_grading_node` into `agent/nodes.py`,
  receiving a structured grader and returning a filtered retrieved-state update,
  including explicit empty results. User node verification is pending.

- **2026-12-25** — The owner verified all seven offline relevance-function
  cases, including strict output rejection and grader-error propagation. Next
  demonstrate passage filtering in a standalone offline loop with scripted
  grader verdicts, preserving the original Document objects and distances,
  before extracting the grading node. User filtering verification is pending.

- **2026-12-25** — The owner verified both initial offline relevance cases
  (2 passed), covering true/false verdicts, prompt placement, a single grader
  invocation, and exact Unicode question/passage payloads. Next test rejected
  string booleans, empty/missing reasons, extra fields, and grader failures.

- **2026-12-25** — The owner verified the real-model relevance smoke through
  `agent.grading.grade_relevance`, preserving the true/false judgments and reasons.
  Begin offline tests for exact question/passage payloads, prompt placement,
  one grader invocation, and preservation of both verdict values. User test
  verification and validation/failure cases are pending.

- **2026-12-25** — The owner verified the standalone real-model relevance
  smoke: the unchanged-file passage receives true and the HTML-cleanup passage
  false, with reasons tied to the question. An initial load failure was traced
  to the disconnected external model SSD; reconnecting restored the smoke
  without code changes. Next extract `RelevanceGrade`, the prompt, and
  `grade_relevance` into `agent/grading.py`, receiving an already structured
  grader and validating its response. User module verification is pending.

- **2026-12-25** — Verified routing checkpoint commit `f9db2f9` and a clean
  tracked M4 branch before this roadmap update. Begin relevance grading with a
  standalone strict boolean/reason schema and two synthetic passages. Reuse
  the existing JSON-schema structured-output approach; schema validation and
  wrapper construction pass offline. User real-model judgment verification is
  pending. Relevance means useful evidence for at least part of the question,
  not proof of answer completeness or consistency.

- **2026-12-25** — Complete the model-decision and conditional-routing
  checkpoint. Final checks pass with 356 offline tests, Ruff lint, and formatting
  for 105 Python files. The owner verified greeting/document-question paths
  against the local model; offline cases cover decision history/updates/failures
  and both graph routes, including bypassing the store for direct replies.
  `build_agent_graph` takes explicit model/tool dependencies and currently ends
  after collection. Retriever-tool selection is complete; relevance grading,
  bounded rewrites, grounded generation, and persistent chat remain pending.

- **2026-12-25** — The owner verified both real-model paths through the
  imported graph factory with unchanged behavior. Begin offline graph-factory
  tests using scripted decision responses: direct replies must bypass the store,
  while search requests must execute once and update retrieval state. User
  routing-test verification is pending.

- **2026-12-25** — The owner verified both real-model graph paths: greetings
  end with human/AI messages and zero retrieved passages; the document question
  executes the search tool, collects one passage, and ends with a tool message.
  Next extract `build_agent_graph` into `agent/graph.py`, taking an already
  tool-bound decision model and a search tool. Grounded generation remains
  pending; user graph-factory verification and routing tests are next.

- **2026-12-25** — The owner verified fourteen targeted node cases,
  including rejection of non-AI responses/invalid tool calls and propagation
  of model failures. Next combine the decision node, `tools_condition`, tool
  execution, and collection in a standalone routing graph. Assistant offline
  checks cover direct-reply and search branches using scripted model responses;
  user real-model graph verification is pending. The graph stops after collection
  until relevance grading and grounded generation are added.

- **2026-12-25** — The owner verified eleven targeted node cases, including
  two decision-node cases for direct replies and tool requests. Prompt/history
  forwarding, one-message updates, and input-history preservation pass. Next
  cover non-AI responses, invalid tool calls, and model-request failures.

- **2026-12-25** — The owner verified the extracted decision node against
  the local model: the greeting returns a direct AI reply, while the document
  question produces a search call. Begin offline cases for prompt/history
  forwarding, one-message updates, and preservation of input history for both
  direct replies and tool requests. User test verification is pending.

- **2026-12-25** — The owner verified local-model automatic tool selection:
  a greeting receives a direct reply with no calls, while the document question
  requests `search_documents` with a query argument. Next extract the decision
  call into a node receiving an already tool-bound runnable, preserving message
  history and rejecting non-AI responses or invalid tool calls. User node-smoke
  verification and conditional routing remain pending.

- **2026-12-25** — Verified checkpoint commit `3284c4f` and a clean tracked
  M4 branch before this roadmap update. The local model API is reachable.
  Assistant verification of an automatic tool-binding prototype produced no
  call for a greeting and a `search_documents` call for a document question;
  the mock store was not invoked. Requested model: configured
  `qwen/qwen3.5-9b`, temperature 0, reasoning effort none, 256 output-token cap.
  Loaded quantization was not independently verified; this is a functionality
  smoke, not a model comparison. User script verification and routing are pending.

- **2026-12-25** — Complete the graph tool-execution checkpoint. The owner
  verified nine targeted node/integration cases; final checks pass with 349
  offline tests, Ruff lint, and formatting for 101 Python files. `ToolNode`
  executes the handcrafted search call and `collect_results` copies the latest
  tool-result batch into state, including empty-result clearing. Model selection,
  conditional routing, and the complete agent graph remain pending.

- **2026-12-25** — The owner verified all seven collector unit cases,
  including explicit empty updates and rejected missing, wrong-tool, failed,
  or non-list artifacts. Next verify actual `ToolNode` execution and collector
  state updates together in a compiled offline graph for non-empty and empty
  retrieval results; user integration-test verification is pending.

- **2026-12-24** — The owner verified the first collector unit test
  (1 passed), covering latest-batch ordering, historical-result exclusion,
  metadata/distances, and input preservation. Next add empty-result and rejected-
  input cases before compiled-graph integration coverage.

- **2026-12-24** — The owner verified the standalone graph using the
  imported `agent.nodes.collect_results` implementation with unchanged output.
  Begin collector tests with latest-batch ordering, historical-result exclusion,
  metadata/distance preservation, and returning updates without input mutation;
  user verification is pending.

- **2026-12-24** — The owner verified the standalone collector copies a
  search artifact into `retrieved` while preserving the AI/tool message history.
  Next extract the collector into `agent/nodes.py`, collecting the latest
  consecutive tool-result batch in order and rejecting missing, failed, or
  malformed search artifacts. User integration verification and tests are pending.

- **2026-12-24** — The owner verified the standalone `ToolNode` graph:
  a handcrafted AI search call produces a matching tool message with context
  and document/distance artifacts. Next add a collector for this single-call
  smoke, copying its artifact into `retrieved` without adding messages.
  Production handling of tool-call batches and offline node tests remain pending.

- **2026-12-24** — Verified retriever-tool checkpoint commit `79a9eb6` and
  a clean worktree on the tracked M4 branch. Next lesson runs `ToolNode` inside
  a compiled standalone graph with a handcrafted AI tool call and a mock store.
  Local verification shows direct `ToolNode.invoke` requires graph runtime
  context in the installed version, so the smoke supplies it through the graph.
  User verification, artifact-to-state updates, and model selection are pending.

- **2026-12-24** — Complete the retriever-tool wrapper checkpoint. The owner
  verified all four targeted tool cases; final checks pass with 340 offline
  tests, Ruff lint, and formatting for 98 Python files. The dependency-injected
  tool preserves formatted content and structured artifacts, handles empty and
  all-filtered results, and propagates store failures. Graph tool execution,
  artifact-to-state updates, and model-driven routing remain pending.

- **2026-12-24** — The owner verified the first retriever-tool test
  (1 passed), covering query/k delegation, query-only schema, distance filtering,
  formatted context, artifacts, and tool-call identity. Next cover empty and
  all-filtered results plus store-error propagation without a false no-results
  response.

- **2026-12-24** — The owner verified `create_retriever_tool` through the
  offline smoke: it delegates to existing retrieval, passes query/k once to
  the mock store, and returns formatted context plus structured artifacts.
  Begin tool tests with distance filtering, query-only schema, and preserved
  metadata/distances/call identity; user verification is pending.

- **2026-12-24** — The owner verified formatted context, document/distance
  artifacts, and the matching tool-call ID in the standalone tool smoke.
  Next extract `create_retriever_tool` into `agent/tools.py`, delegating to
  existing retrieval with explicitly supplied store/k/distance settings and
  an empty-result message; verify offline with a mock vector store.

- **2026-12-24** — The owner verified the standalone search tool's name,
  string query schema, and direct invocation with fixed demo output. Next
  return formatted context plus document/distance artifacts through a simulated
  tool call; real retrieval and graph-state updates remain pending.

- **2026-12-24** — Begin the retriever-tool lesson after the graph-state
  checkpoints. The local branch tracks `origin/feat/langgraph-agent` with a
  clean worktree before this roadmap update. Next verify a standalone tool's
  name, input schema, and direct invocation with fixed demo output; real
  retrieval, structured artifacts, and model-selected calls remain pending.

- **2026-12-23** — Complete the retrieved-state lesson. The owner verified
  all four targeted state cases; final checks pass with 336 offline tests,
  Ruff lint, and formatting for 95 Python files. Retrieved document/distance
  pairs replace prior results, including explicit empty results, while document
  metadata and question/query fields are preserved. The initial graph-state
  task is complete; next introduce the retriever as a tool.

- **2026-12-23** — The owner verified the retrieved-results smoke using the
  project's optional `AgentState.retrieved` field: an explicit empty update
  clears the seeded results. Next add two parameterized offline cases for
  non-empty replacement and empty clearing, including document metadata and
  distance preservation; user test verification is pending.

- **2026-12-23** — The owner verified that an explicit empty retrieved-results
  update clears the seeded document/distance pair in the standalone graph.
  Next move the optional retrieved-results field into `AgentState`, preserving
  default replacement semantics; project integration verification is pending.

- **2026-12-23** — Verified state checkpoint commit `370ac00` on
  `feat/langgraph-agent` with a clean worktree. Next lesson covers replacement
  semantics for retrieved document/distance pairs, including clearing stale
  results after an empty retrieval, before integrating the retriever tool.

- **2026-12-23** — Complete the initial M4 state lesson: the owner verified
  same-ID message replacement, and final checks pass (334 offline tests,
  Ruff lint, and formatting for 94 Python files). `AgentState` preserves the
  question/query fields and inherits message merging from `MessagesState`.
  This is a commit-ready checkpoint; retrieved-document state, agent routing,
  and conversation persistence remain pending.

- **2026-12-23** — The owner verified the first offline agent-state test
  (1 passed): a new AI message appends after the human message while question
  and query fields remain unchanged. Next test same-ID message replacement.

- **2026-12-23** — The owner verified the message smoke through the project's
  `AgentState`, now inheriting `MessagesState`: the question is retained and the
  AI message is appended after the human message. Begin offline state behavior
  tests; user verification of the first test is pending.

- **2026-12-23** — The owner verified that the standalone message graph
  retains the input human message when its node returns only a new AI message.
  Next integrate the built-in message reducer through `AgentState` inheritance;
  checkpoint persistence and cross-invocation memory remain pending.

- **2026-12-23** — The owner extracted `AgentState` into `agent/state.py`
  and verified unchanged smoke output through the project import. Next lesson
  introduces `MessagesState` message merging in a separate offline graph;
  message-history integration and state behavior tests remain pending.

- **2026-12-23** — The owner verified that a partial query update preserves
  the original question in the standalone graph. Next extract the initial
  question/query schema into `agent/state.py`; message history and retrieved
  documents will be added in later lessons.

- **2026-12-23** — The owner verified that returning an empty dictionary
  from the smoke graph node preserves the original question, including spaces.
  Next exercise separates the original question from a normalized query using
  a partial state update; project agent-state extraction remains pending.

- **2026-12-23** — The owner verified `scripts/graph_state_smoke.py`:
  a single-node graph replaces the question with its stripped value.
  Next exercise: return an empty update and observe preservation of input state.

- **2026-12-23** — Start M4 on `feat/langgraph-agent` from the merged M3
  baseline. The owner added LangGraph (locked to 1.3.6); graph imports pass.
  Next lesson: a standalone typed-state graph without model calls, before
  extracting the project's agent state. User verification of the graph is pending.

- **2026-12-23** — M3 complete after isolated six-format acceptance and a
  fresh real-model evaluation. Run `20261223T201021323716Z` has 100% source
  recall and 11/12 reference matches; the rejected cross-source answer contains
  a verified contradiction. Saved report recomputation and all six real-index
  manifests pass. Final checks: 332 tests, Ruff lint/format (89 files), and
  12-case validation. Updated usage, architecture, retry/integrity limits, and
  preserved requested/observed model-load provenance. No Git commit was made.

- **2026-12-23** — The owner loaded `archivist/qwen35-8bit` and provided
  `lms ps --json`: safetensors, quantization 8-bit, selected variant
  `archivist/qwen35-8bit@8bit`, parallelism 1, actual context 50432 after
  requesting 8192. Use that explicit alias for candidate and judge in a fresh
  M2 run; preserve the observed/requested discrepancy. This is setup evidence,
  not an evaluation result or controlled timing comparison.

- **2026-12-23** — Rechecked LM Studio outside the sandbox: API server runs
  on port 1234; no models are loaded. Installed aliases explicitly report
  `archivist/qwen35-8bit` as 8-bit and `archivist/qwen35-4bit` as 4-bit; the
  unqualified Qwen Hub key currently selects 4-bit. Next load the explicit
  8-bit alias with requested context 8192/parallelism 1 and inspect the actual
  load profile before a fresh evaluation. No evaluation run has started.

- **2026-12-23** — The owner verified mixed-format acceptance. The 12-case
  evaluation dataset validates; configured endpoint is localhost:1234 with
  Qwen3.5-9B chat, Qwen3 embedding, temperature 0.2, and reasoning disabled.
  The local API server reports stopped; available/loaded model identities and
  quantization are not yet reverified. Start the server and inspect models
  before preparing a fresh real-model M2 run; old artifacts remain untouched.

- **2026-12-22** — Start the sixth remaining commit theme, final acceptance.
  Candidate isolated smoke uses copies of five local format samples and a
  generated Markdown file, with deterministic fake embeddings: 6 files,
  31 loaded Documents, 477 chunks; repeat import skips all six unchanged;
  Markdown shrink and HTML remove/re-import pass. This is ingestion/metadata
  acceptance, not semantic retrieval or real-model answer-quality evidence.
  Owner script entry and a fresh real-model M2 run remain pending.

- **2026-12-22** — Verified remove commit `d801477` from a clean worktree:
  all 332 offline tests and Ruff lint/format (88 files) pass. Incremental
  indexing and list/remove requirements are complete. The fifth agreed commit
  theme is done; mixed-format acceptance, a fresh M2 evaluation, and final
  documentation remain before marking M3 complete.

- **2026-12-22** — The owner verified successful offline CLI removal cases.
  Added README removal usage, original-file preservation, and retry semantics.
  Final candidate CLI cases cover missing/corrupt/schemaless registries,
  missing vector storage, and pipeline error reporting with records preserved
  (27 CLI cases pass). Owner entry and full checks precede the fifth commit.

- **2026-12-22** — The owner verified maintenance-factory tests. Next add
  two real temporary-index CLI removal cases with present/missing originals,
  relative source paths, repeated deletion, retained other-source/profile
  records, and blocked embedding/chat/normal vector-store factories.
  Candidate CLI tests pass (22 cases); refusal tests and usage docs follow.

- **2026-12-22** — Confirmed offline maintenance factory and CLI removal
  are present; the owner reports 322 tests passing. Missing real storage is
  expected and does not block isolated tests. Next add three factory cases
  for opening without embeddings, refusing missing directories, and refusing
  missing collections without creation (18 candidate indexing cases pass).

- **2026-12-22** — The owner verified seven pipeline removal cases. Next
  add an existing-collection maintenance factory with no embedding client and
  wire CLI remove through an existing read/write registry, checking table
  presence before vector deletion. Candidate smoke removes a source whose
  original file is gone, verifies no model factories, and passes 322 tests.
  Dedicated maintenance-factory/CLI tests and documentation follow.

- **2026-12-22** — The owner verified vector-first removal smoke. Next add
  seven pipeline cases for full/registry-only/vector-only/missing states,
  thrown or silent vector-delete failure with retry, and SQLite failure after
  vectors are gone. Candidate pipeline tests pass (50 cases), including other
  source and original-file preservation. Offline CLI wiring remains next.

- **2026-12-22** — The owner verified registry deletion tests. Next add
  `RemoveResult` and vector-first `remove_document`; verify the source has
  no remaining chunks before removing SQLite rows. Candidate combined smoke
  preserves another source and supports repeat removal; existing 43 pipeline
  cases pass. Failure/retry tests and offline CLI wiring follow.

- **2026-12-22** — The owner verified registry deletion extraction. Next
  add five cases covering full/partial/missing source records, repeat deletion,
  other-source/profile preservation, and rollback when the second DELETE
  fails. Candidate registry tests pass (38 cases); pipeline removal follows.

- **2026-12-22** — The owner verified atomic SQLite deletion prototype.
  Next extract `delete_file_records`, removing a source's file record and
  manifest in one transaction and returning whether either row existed.
  Candidate smoke verifies repeat deletion returns false and existing 33
  registry cases pass; dedicated deletion/rollback tests follow.

- **2026-12-22** — Begin the fifth remaining commit theme, remove. Reuse
  obsolete-ID cleanup with an empty expected set for source-scoped vector
  deletion. The first new standalone experiment deletes a file record and its
  manifest in one SQLite transaction, preserving another source. Extraction,
  vector-first orchestration, offline CLI, and failure/retry tests follow.

- **2026-12-22** — Verified listing commit `9327269`, a clean worktree,
  and all 310 offline tests. The fourth agreed commit theme is complete.
  Remaining themes are source-scoped remove and final M3 mixed-format/M2
  evaluation/documentation acceptance. No branches or commits were created.

- **2026-12-22** — The owner verified CLI listing integration. Added README
  usage and prepared five offline CLI cases for missing/empty/populated,
  corrupt, and schemaless registries. Candidate tests verify sorted output,
  preserved registry bytes, no storage creation, and no model/vector factory
  calls (20 CLI cases pass). Owner test entry precedes the fourth commit.

- **2026-12-22** — The owner verified registry listing tests. Next wire
  `archivist list` to a read-only SQLite connection; missing storage returns
  an empty-list message without creation, and unreadable registries produce
  a short error. Candidate smoke verifies no model/vector factory calls and
  the existing 15 CLI cases pass. Dedicated CLI tests follow.

- **2026-12-22** — Confirmed typed registry listing extraction. Next add
  empty-read and sorted readback cases, verifying all fields, distinct sources
  sharing a hash, and no writes through a reopened read-only connection.
  Candidate registry tests pass (33 cases); CLI integration follows.

- **2026-12-22** — The owner verified sorted SQLite listing. Next extract
  `list_records`, returning `FileMetadata` objects in source order without
  writes or model/vector dependencies. Candidate smoke output is unchanged
  and existing 31 registry cases pass; dedicated listing tests and CLI follow.

- **2026-12-22** — Verified replacement commit `c50ab11`, a clean worktree,
  and all 303 offline tests. Begin the fourth remaining commit theme, list:
  first demonstrate a sorted SQLite query over file records without opening
  Chroma or creating model clients. Production listing and CLI tests follow.

- **2026-12-22** — Confirmed cleanup integration and the once-per-batch
  indexing correction. Next add four shrink/empty versus immediate-success/
  cleanup-failure-and-retry cases. They verify unchanged SQLite on failure,
  exact final IDs/text, other-source preservation, and a no-op repeat after
  successful replacement. Candidate pipeline tests pass (43 cases).

- **2026-12-22** — Review found `index_chunks` accidentally indented inside
  the manifest-building loop, repeating whole-batch embedding despite stable
  final IDs. A candidate regression test reproduces two calls for two chunks;
  dedenting the call makes all 39 pipeline cases pass. Owner correction is
  pending before shrink/empty and cleanup-failure/retry acceptance tests.

- **2026-12-22** — The owner verified six obsolete-ID cleanup tests. Next
  integrate cleanup into ingestion after upsert and before each source's
  SQLite save, propagating delete failures without recording new success.
  Candidate integration passes all 298 offline tests. Shrink/empty and
  cleanup-failure/retry integration coverage remain pending.

- **2026-12-22** — The owner verified obsolete-ID cleanup extraction.
  Next add six cases covering retained/removed/all-empty ID sets, source
  isolation, missing-expected-ID refusal, delete-error propagation, and an
  unknown empty source. Candidate indexing tests pass (15 cases); owner test
  entry and ingestion integration remain pending.

- **2026-12-22** — Verified the replacement prototype removes one obsolete
  tail while preserving another source. Next extract `remove_obsolete_chunks`
  into indexing.py. Read actual source IDs after upsert, require all expected
  IDs to exist before deletion, and remove only unexpected IDs for that source.
  Dedicated tests and ingestion integration remain pending.

- **2026-12-22** — Verified skip commit `483f5e4` and all 292 offline tests.
  Begin the third remaining commit theme: changed-file replacement. The first
  temporary-store experiment shows upsert alone retains an obsolete tail;
  delete old source IDs absent from the replacement after successful upsert,
  preserving another source. Production cleanup and failure/retry tests follow.

- **2026-12-22** — The owner verified five skip-refusal cases. Final skip
  acceptance tests cover mixed-directory processing, size/overlap mismatch
  before loading, and CLI skip reporting for normal and empty files. Candidate
  pipeline/CLI suites pass (53 cases); owner entry and full checks precede the
  second agreed commit. Changed-file obsolete-chunk cleanup remains next.

- **2026-12-22** — The owner verified repeat-ingestion no-processing and
  storage-preservation coverage. Next add five refusal cases: missing profile
  or manifest, changed source bytes, missing chunk, and changed stored text.
  Candidate pipeline tests pass (35 cases), including reprocessing and saved
  metadata/manifest checks. Remaining mixed-directory/config/CLI checks follow.

- **2026-12-22** — The owner verified unchanged-file skip integration.
  Next test that a repeat directory ingestion skips both files without
  loader/splitter/indexer calls or registry/vector-content changes. Candidate
  pipeline tests pass (30 cases); remaining skip refusal cases follow.

- **2026-12-22** — The owner reports 281 tests passing with ingestion-manifest
  coverage. Next enable skips only with a saved compatible chunking profile,
  unchanged file hash, and matching source text manifest. Missing profiles
  conservatively disable skips. Add skipped-file counts and an early return
  when no files need indexing; retain full profile checks at CLI/eval entry.
  Candidate code passes 281 tests and a no-loader/splitter/indexer smoke check;
  owner implementation and dedicated skip tests remain pending.

- **2026-12-22** — Prepared six ingestion-manifest regression cases:
  expected per-source digests come from planned text even if a test writer
  changes stored text; empty/whitespace files save explicit empty manifests;
  partial vector-write failures preserve missing/existing SQLite records and
  manifests. Candidate pipeline tests pass (29 cases); owner entry is pending.

- **2026-12-22** — Confirmed ingestion now builds expected text manifests
  from planned chunks before indexing and saves each source's manifest with
  its file record after successful vector writes. The owner reports all 275
  tests passing after correcting an import typo and docstring indentation.
  Dedicated ingestion manifest tests and unchanged-file skipping remain next.

- **2026-12-22** — Restored the missing Python 3.13.5 runtime and recreated
  the virtual environment with `uv sync --locked --python 3.13.5`, preserving
  the dependency lockfile. Verified 275 offline tests, Ruff lint/format, and
  all 12 evaluation cases. Ingestion still uses the old record-only save;
  resume the pending per-source manifest integration as the next lesson.

- **2026-11-10** — Verified six atomic-save cases. Next wire ingestion to
  compute expected chunk manifests before vector writes, group them by source,
  and save each manifest with its file record after indexing succeeds. Empty
  files retain explicit empty manifests. Candidate integration passes all
  275 offline tests; dedicated integration coverage and skipping follow.

- **2026-11-09** — Confirmed `save_indexed_file` is present. Next add six
  cases for committed updates/empty manifests through a new connection,
  rollback when the second SQL statement fails for new/existing sources,
  and preservation on invalid input. Candidate registry tests pass (31 cases);
  production ingestion still uses the previous save path until integration.

- **2026-11-09** — Verified commit `6ba520a` from a clean worktree: 269
  offline tests, Ruff lint, and formatting for 85 files pass. Start the second
  remaining commit theme, unchanged-file skipping, by adding an atomic SQLite
  file-record/manifest save. Existing save helpers commit independently and
  must not be nested to claim a shared transaction. Chroma remains outside
  the SQLite transaction; ingestion integration follows after rollback tests.

- **2026-11-08** — The owner verified source-manifest comparison in the
  smoke script. Next add nine real-Chroma/fake-embedding cases for absent
  versus empty manifests, matching/damaged data, unrelated sources, and
  read-only storage preservation. Candidate pipeline tests pass (23 cases);
  owner entry and final commit checks remain pending.

- **2026-11-08** — Verified all 25 registry cases, including strict manifest
  persistence and rejection paths. Next extract `source_manifest_matches`:
  compare the saved source manifest with source-filtered Chroma IDs/text;
  an absent manifest never counts as a match. This read-only comparison does
  not validate metadata or embedding values and is not yet an ingestion skip.

- **2026-11-08** — Confirmed manifest initialization/read/upsert extraction.
  Next add persistence, source-isolation, whole-manifest replacement,
  missing/empty, invalid-input preservation, and corrupt-JSON read tests.
  Fixed eleven MD060 table-format diagnostics using the installed markdownlint
  engine; existing long-line diagnostics are separate from these table warnings.

- **2026-11-08** — Verified the owner's standalone manifest round trip through
  a new read-only connection. Next extract source-keyed manifest storage into
  registry.py, preserving missing (`None`) versus saved empty (`{}`) manifests,
  using strict string-to-string JSON validation and source-keyed replacement.
  Production ingestion and atomic file-record/manifest saves remain pending.

- **2026-11-08** — Resume M3 in lesson mode at the pending standalone SQLite
  chunk-manifest persistence experiment. Keep the agreed six remaining commit
  themes: manifest persistence/consistency, unchanged-file skipping, changed-file
  replacement, list, remove, and mixed-format/M2 evaluation/documentation closeout.
  The owner enters implementation code; agents maintain the roadmap directly.

- **2026-11-04** — Verified all ten chunk-manifest unit cases on the committed
  implementation. Continue M3 in small steps within the six agreed remaining
  commit themes. The next standalone experiment saves a source-keyed JSON
  manifest and reads it back through a new read-only SQLite connection.

- **2026-11-04** — Confirmed the pure chunk-manifest builder and smoke-script
  integration are present. The next lesson adds ten offline cases covering
  fixed text digests, Unicode/empty text, distinct IDs with identical text,
  duplicate IDs, length mismatch, empty input, and pairing/input preservation.
  Candidate tests pass against the current helper; owner test entry is pending.

- **2026-11-04** — Verified the same-ID text-replacement experiment. Begin
  extracting `chunk_manifest.build_chunk_manifest`, mapping explicit IDs to
  UTF-8 text SHA-256 digests, with duplicate-ID and input-length rejection.
  The helper is independent of Chroma and SQLite; metadata/vector validation
  and persisted manifests remain separate pending work.

- **2026-11-04** — The owner verified expected/actual ID-set comparisons,
  including equal-count mismatches. Next extend the temporary prototype with
  per-chunk text SHA-256 digests to detect same-ID text replacement. This
  experiment does not validate metadata or embedding values; persisted chunk
  manifests and production skip decisions remain pending.

- **2026-11-04** — Verified the temporary registry/vector experiment:
  deleting one of two chunks leaves the registry content status unchanged.
  Extend the prototype to compare independently recorded expected chunk IDs
  with actual source-filtered IDs and expose equal-count replacements.
  Expected IDs are still experiment constants, not persisted registry state.

- **2026-11-04** — Verified query-guard commit `3e0c316` from a clean worktree:
  239 offline tests, repository-wide Ruff lint, and formatting for 81 files pass.
  CLI and evaluation refuse incompatible query settings before backend setup;
  evaluation refusal preserves the indexed manifest and creates no results.
  Begin incremental-index consistency lessons with a temporary-store experiment:
  an unchanged file hash does not establish that all prior chunks still exist.

- **2026-11-04** — Evaluation execution now verifies the recorded embedding
  model and requested endpoint against a read-only registry before output or
  manifest writes, then uses the validated profile for its embedding factory.
  The owner reports tests passing. Dedicated refusal cases and a successful
  run with a changed current embedding setting are the final tests for this
  focused query-guard commit stage.

- **2026-11-04** — The owner reports CLI refusal tests passing for missing
  registry/profile and changed embedding model/endpoint. They assert neither
  backend factory runs and storage remains unchanged. Next apply read-only
  compatibility checks before evaluation output creation, using the recorded
  embedding model and the requested endpoint; refusal workflow tests follow.

- **2026-11-04** — CLI ask now checks the registry through a read-only
  connection before constructing model clients or opening Chroma. The owner
  reports tests passing after explicitly preparing profiles for offline query
  fixtures. Next cover missing registry/profile and changed embedding settings
  at the CLI boundary, including factory non-invocation and unchanged storage.

- **2026-11-04** — The owner reports the four query-guard cases passing:
  matching settings return the profile, changed model/endpoint and missing
  profile are rejected, and read-only checks preserve registry contents.
  Next integrate the guard into CLI ask and explicitly seed profiles for
  existing offline query tests; entry-point refusal tests follow.

- **2026-11-04** — Extracted `pipeline.ensure_query_compatible` and switched
  the read-only smoke to use it. The owner reports 227 tests and Ruff passing;
  matching settings succeed, while a changed model or missing profile is
  rejected. Dedicated query-guard tests and production entry wiring remain pending.

- **2026-11-03** — Start the next focused query-guard commit stage after a
  clean-worktree checkpoint. Extract the verified prototype into
  pipeline.ensure_query_compatible, returning the validated stored profile;
  missing/mismatched configuration raises without initializing any profile.
  Tests and CLI/evaluation query wiring follow before the next commit checkpoint.

- **2026-11-03** — Close a commit-ready registry/profile-guard checkpoint:
  227 offline tests, repository-wide Ruff lint, and all 81 Python files pass
  formatting checks. Query checking remains a standalone prototype; production
  query guards, unchanged-file skip/replacement, list/remove, and M2 rerun remain
  separate follow-up work. Commit this verified stage before the next lesson.

- **2026-11-03** — The owner verified matching query configuration succeeds,
  while a different requested embedding model and a missing stored profile are
  rejected by the temporary read-only prototype. Module extraction, regression
  tests, and production query/evaluation integration remain pending.

- **2026-11-03** — Verified all 227 offline tests, including evaluation profile
  provenance and guard-failure orchestration. Next lesson previews query-time
  model/endpoint checks against a stored profile using a read-only connection.
  Query checks reject missing profiles and do not initialize them. They compare
  requested configuration, not loaded-weight identity; CLI/eval query integration
  and per-source vector completeness checks remain pending.

- **2026-11-03** — Verified all 225 offline tests after evaluation preparation
  profile integration. Next lesson checks saved profiles against captured run
  parameters and injects a guard failure to verify no ingestion, no indexed
  manifest status/counts, and no fabricated registry records. These are script
  orchestration checks; actual compatibility decisions have separate tests.

- **2026-11-03** — Verified all 225 offline tests after CLI guard coverage.
  Next lesson adds the same guard to evaluation preparation, derives the index
  profile from the captured RunParameters/runtime inputs, records its registry
  path in new manifests, and uses the checked profile for embedding/splitting.
  Candidate changes pass 225 tests plus targeted saved-profile/failure probes;
  existing evaluation artifacts are not rewritten.

- **2026-11-03** — Verified all 223 offline tests after CLI ingest profile
  enforcement. The CLI collects shared version inputs, reuses the checked store,
  and reports compatibility failures before ingestion. Next lesson extends
  CLI tests for persisted settings and refusal of unprofiled/mismatched stores,
  asserting ingestion is not called and prior records/data remain unchanged.

- **2026-11-03** — Verified all 223 offline tests, including cross-store
  profile initialization/match/refusal with preserved data. Next lesson wires
  CLI ingestion to a profile built from explicit settings/runtime versions,
  shares the relevant package-name list with the smoke script, and reports
  compatibility failures before ingestion. Evaluation/query entry integration
  and per-source completeness checks remain pending.

- **2026-11-03** — Extracted the cross-store profile guard; the owner reports
  the seeded-vector smoke is rejected as expected. Next lesson tests empty-index
  initialization, refusal of unprofiled vectors, and matching/mismatching
  profiles with preserved existing vectors and profile records. These tests
  do not establish per-source chunk completeness or production skip behavior.

- **2026-11-03** — The owner verified the index-guard prototype: empty temporary
  Chroma permits profile creation, while seeded vectors without a profile are
  rejected. Next lesson extracts pipeline.ensure_index_compatible without
  calling it from production ingest yet. The helper checks initialization and
  profile compatibility, not per-source chunk completeness or concurrent writes.

- **2026-11-03** — Verified both actual index-guard smoke script branches:
  empty temporary Chroma initializes a profile; seeded unprofiled Chroma is
  rejected. Next lesson extracts the cross-store guard into pipeline.py while
  registry.py remains SQLite-only. The guard does not yet check per-source
  chunk completeness and is not called by production ingest/ask.

- **2026-11-03** — Verified all 219 offline tests, including seven registry
  profile cases. Next lesson uses temporary Chroma/SQLite and fake embeddings
  to distinguish a new empty collection from existing vectors without a profile.
  Probe one ID through public get(limit=1, include=[]); no real indexes are
  relabeled and production enforcement is still pending.

- **2026-11-03** — The owner verified extracted profile helpers reject chunk
  changes and preserve the matching baseline. Next lesson adds reopen/match
  checks, preserved mismatch/corruption cases (invalid JSON, invalid model,
  changed JSON, changed digest), and rejection of pre-profile file records.
  Production profile enforcement remains pending.

- **2026-11-03** — Begin profile persistence extraction into registry helpers.
  Initialization adds the profile table without deleting file records; lookup
  validates stored JSON/digest, and ensure returns created/matching status.
  A registry with file records but no profile must not be relabeled with current
  settings. Checking for unregistered Chroma data remains an entry-point task
  before production profile initialization. Candidate helpers pass 212 existing
  tests; owner implementation and regression cases follow.

- **2026-11-03** — The owner verified chunk-size 800 is rejected against the
  saved 1000 baseline; a subsequent default run still matches the original
  fingerprint. The profile smoke prototype preserves its baseline on mismatch.
  Module extraction, automated stored-JSON/digest checks, and production index
  compatibility enforcement remain pending.

- **2026-11-03** — The owner verified initial profile persistence and matching
  readback in the smoke database. Combined connection/transaction contexts to
  satisfy Ruff SIM117; lint/format checks pass. Owner-run mismatch rejection
  and baseline-preservation verification remain pending.

- **2026-11-03** — Verified all 212 offline tests, including 18 profile cases.
  Next lesson persists complete profile JSON plus fingerprint in a separate
  smoke SQLite table, initializes once, and rejects mismatches without updating
  the baseline. Validate stored JSON against its digest before comparison.
  This prototype does not certify or initialize an existing vector index.

- **2026-11-03** — The owner verified the extracted IndexProfile smoke step;
  all 194 existing offline tests pass. Next lesson adds fixed-input JSON/hash
  checks, dictionary-order independence, sensitivity to eight index conditions,
  and rejected invalid/extra query or secret fields. Configuration persistence
  and production skip enforcement remain pending.

- **2026-11-03** — The owner verified chunk-size 1000/800 profile previews
  produce different fingerprints with the same remaining recorded fields.
  Next lesson extracts a strict explicit IndexProfile model and fingerprint
  function, preserving prototype serialization while keeping environment/version
  collection in entry points. No profile persistence or skip is enabled yet.

- **2026-11-03** — Verified all 194 offline tests, including all content-status
  branches with unchanged records/counts. Begin index-profile fingerprinting:
  selected embedding/splitting settings, separator order, explicit pipeline
  revision, Python and relevant package versions; omit secrets/query-only
  settings. Requested model identity is not proof of loaded weights. Profile
  persistence, compatibility enforcement, and vector consistency remain pending.

- **2026-11-03** — The owner verified unchanged-content status against the
  smoke registry; manual changed/new observations remain unreported. Next
  lesson extracts the content-status query and adds deterministic tests for
  all three states plus preserved records/counts. Classification alone does
  not authorize skipping embedding or prove vector/index compatibility.

- **2026-11-03** — Verified all 191 offline tests, including committed registry
  success and unchanged missing/old records when the indexing entry point raises.
  Next lesson previews source/hash-based content classification against the
  smoke registry in SQLite read-only mode. No production skip is enabled;
  compatible index configuration and registry/vector consistency are prerequisites.

- **2026-11-03** — The owner verified registry integration with 188 offline
  tests and lint/format checks passing. Next lesson adds reopened-registry
  success checks and injected indexing-failure cases for both new sources and
  previously recorded sources. These cover registry ordering, not rollback of
  partial Chroma writes or cross-store transaction recovery.

- **2026-11-03** — Verified all 188 offline tests, including registry lookup,
  close/reopen persistence, source-keyed updates, and distinct sources sharing
  hashes. Next lesson injects registry connections into ingestion and saves
  records only after vector upsert returns; CLI/eval own connection lifetimes,
  and CLI tests must isolate the new storage side effect. A temporary candidate
  checkout passes all 188 tests; production edits remain owner-entered.

- **2026-11-03** — The owner verified extracted registry helpers through the
  smoke script; all 184 existing offline tests pass. Next lesson adds isolated
  tests for absent sources, close/reopen persistence, source-keyed replacement,
  and independent sources sharing a hash, including a quoted source path.

- **2026-11-03** — Begin registry module extraction from the verified SQLite
  prototype. Initialization/read/save functions receive a sqlite3 connection;
  the entry point owns its path and lifetime. Read results reuse FileMetadata.
  Record writes commit independently; Chroma integration remains pending.

- **2026-11-03** — The owner reports the standalone SQLite registry smoke
  prototype passes. Pre-commit checks confirm 184 offline tests, repository-wide
  Ruff lint, and format checks pass. Production registry integration, unchanged
  file skipping, and changed-file replacement remain pending.

- **2026-11-03** — Verified all 184 offline tests, including reopened-Chroma
  metadata checks for multiple files/chunks and per-chunk source/hash/text
  position associations. File metadata support is complete for this scope.
  Start the registry prototype with standard-library sqlite3, keyed by source;
  prototype records are separate from production indexing. Skip/replacement,
  configuration compatibility, and Chroma/registry recovery remain pending.

- **2026-11-03** — Integrated per-file metadata into pipeline.ingest and
  updated CLI/evaluation preparation/direct tests to supply explicit time.
  All 183 offline tests pass. Next: regression coverage checking multiple
  files/chunks, persisted per-file hashes/time, and source text positions via
  a reopened Chroma instance; unchanged-file skipping remains unimplemented.

- **2026-11-03** — Verified all 183 offline tests, including attachment field
  preservation through splitting, independent top-level metadata dictionaries,
  and rejected missing/mismatched sources. Next lesson integrates per-file
  metadata into pipeline.ingest with an explicit caller-supplied timestamp;
  CLI, evaluation preparation, and direct pipeline tests must supply it.

- **2026-11-03** — The owner verified extracted attachment on the two-page
  PDF smoke sample with unchanged 122-chunk output. All 178 existing offline
  tests pass. Next lesson adds attachment/splitting, copy-isolation, and source
  identity tests; production ingestion still does not attach file metadata.

- **2026-11-03** — The owner verified the two-page PDF metadata prototype:
  122 chunks retain page/type, shared file hash/time, and start indices without
  mutating original Document metadata. Next: extract a copy-based attachment
  helper preserving Document IDs and rejecting mismatched source identity.
  Formal ingestion integration remains pending.

- **2026-11-03** — Verified all 178 offline tests, including deterministic
  FileMetadata builder fields, UTC normalization, timezone rejection, and
  hash/time independence. Next lesson previews shared file metadata merged
  with existing page metadata on copied Documents before splitting; no
  ingestion-pipeline or persistent-index behavior has changed yet.

- **2026-11-03** — The owner verified the FileMetadata builder smoke output
  and all six existing hash tests after extraction. Next lesson adds fixed-time
  builder tests for complete field mapping, UTC normalization, rejected naive
  datetime input, and content hashes independent of ingestion timestamps.

- **2026-11-03** — The owner verified repeated metadata previews retain the
  same content hash while UTC timestamps differ. Next lesson extracts an
  immutable FileMetadata record and a builder receiving an explicit aware
  datetime, normalizing to UTC and rejecting timestamps without a timezone.
  Metadata propagation and persistence remain pending.

- **2026-11-03** — Verified all 174 offline tests, including six file-hash
  cases. Next lesson constructs a timezone-aware UTC ISO 8601 timestamp in the
  metadata smoke script. This is a metadata preview, not a completed ingestion
  record; pipeline propagation and successful-index persistence remain pending.

- **2026-11-03** — Extracted `metadata.hash_file`; the owner reports passing
  smoke verification. The 168 existing offline tests pass. Next lesson adds
  known SHA-256 vectors, repeated/changed/restored content, path-independent
  identity, binary/newline sensitivity, and missing-file regression tests.

- **2026-11-03** — The owner verified the SHA-256 prototype output and
  lint/format checks. Additional temporary-file checks confirm repeated bytes
  yield the same digest, changed bytes differ, and restored bytes restore the
  digest. Next: extract `metadata.hash_file` before adding timestamp metadata.

- **2026-11-03** — Begin file-level metadata/incremental-indexing lessons
  with a standalone raw-byte SHA-256 prototype using `hashlib.file_digest`.
  Source identity remains separate from content identity. Fingerprint equality
  alone does not validate embedding/chunking/parser configuration compatibility;
  unchanged-file skipping and changed-file replacement are not implemented yet.

- **2026-11-03** — The owner verified a real-model EPUB answer naming the two
  Lewis Carroll books in the inspected bibliography, with the correct
  `childrens-literature.epub` source and `s04.xhtml` section citation. EPUB
  loading and page/section citation support are complete for this scope.
  This confirms one end-to-end example, not general EPUB or citation accuracy.

- **2026-11-03** — Verified all 168 offline tests after EPUB registration,
  including lowercase/uppercase recursive mixed-format loading in spine order.
  The real sample loads through the public entry point; splitting at 1000/200
  produces 392 chunks with 392 unique IDs. Real-model EPUB Q&A remains pending.

- **2026-11-03** — Verified all 166 offline tests after adding EPUB section
  context, structured Citation identity, and CLI display. References retain
  distinct sections while evaluation still receives raw source paths.
  EPUB registration/mixed-format discovery is the next lesson.

- **2026-11-03** — Verified section-aware chunk IDs with all 163 offline
  tests passing. Repeated temporary Chroma upserts retain distinct sections
  with matching start indices; existing text/PDF ID formats remain unchanged.
  Next: carry section identity through context, structured references, and CLI.

- **2026-11-03** — Verified all 161 offline tests, including generated EPUB
  spine order, navigation/empty/out-of-spine exclusion, retained non-linear
  text/footer notes, section metadata, and missing-file errors. Next: add
  section-aware chunk identity before enabling EPUB discovery.

- **2026-11-03** — Verified extracted `load_epub` on the real sample with
  unchanged section/text length/preview. Next lesson uses generated EPUB input
  with reversed spine order, navigation, empty content, an out-of-spine item,
  and non-linear text to test the current extraction contract before indexing.

- **2026-11-03** — The owner verified spine-ordered text extraction on
  `childrens-literature.epub`: one non-empty Document for `s04.xhtml`, 313310
  characters, with source/type/section metadata. Lint/format checks pass.
  This establishes sample extraction behavior, not full text fidelity.
  Module extraction and section-aware indexing/citations remain pending.

- **2026-11-03** — Verified EbookLib 0.21 spine inspection on
  `childrens-literature.epub`: image-only cover, navigation document, and
  `s04.xhtml` content, all marked linear. Next prototype skips navigation and
  text-empty items, preserves other spine text (including non-linear content),
  and records content-file paths as section identities rather than chapter numbers.

- **2026-11-02** — Start EPUB with an EbookLib spine-inspection prototype.
  Inspect declared reading order and internal resource identities before text
  extraction; EPUB content-file boundaries need not match logical chapters.
  Section-aware chunk IDs and citation rendering remain required before integration.

- **2026-11-02** — The owner verified an HTML end-to-end answer through the
  CLI: backups are retained for 14 days, matching the controlled sample body,
  with the correct `sample.html` source path and no inferred page number.
  This confirms one smoke example, not general webpage extraction accuracy.

- **2026-11-02** — The owner reports passing HTML/HTM registration checks,
  including mixed-format recursive loading for lowercase/uppercase suffixes
  and the public-entry smoke script (159 expected tests). Real-model HTML
  question answering remains pending; cleanup remains a tag-based heuristic.

- **2026-11-02** — Verified HTML cleanup/metadata, bodyless fragments, empty
  input, empty body with a non-empty title, and missing-file errors. All 155
  offline tests pass. HTML/HTM registration and mixed-format loading are next.

- **2026-11-02** — Extracted `load_html`; the owner reports the smoke step
  passed. The 150 existing offline tests still pass. Next lesson adds isolated
  cleanup/metadata and fragment/empty/error tests before HTML registration.

- **2026-11-02** — The owner verified the controlled UTF-8 HTML prototype:
  retained heading, English/Chinese paragraphs, and decoded ampersand; excluded
  navigation, script/style content, and footer. Lint/format checks pass.
  Module extraction and regression tests remain pending.

- **2026-11-02** — Start HTML ingestion with a standalone Beautiful Soup
  prototype using the standard-library `html.parser`. First verify explicit
  script/style/navigation/footer removal and text extraction on controlled
  UTF-8 input; this heuristic is not general article extraction or rendering.

- **2026-11-02** — The owner verified a real-model DOCX answer through the CLI:
  `sample.docx` contains 18 chapters of lorem ipsum, matching the extracted
  introduction, with the correct source path and no inferred page number.
  This confirms one end-to-end example, not full-document extraction fidelity
  or general answer/citation accuracy.

- **2026-11-02** — Registered DOCX loading and verified recursive mixed-format
  discovery for lowercase/uppercase suffixes. The owner reports 150 tests and
  lint/format checks passing, with unchanged real `sample.docx` smoke output
  through `load_documents`. Real-model DOCX question answering remains pending.

- **2026-11-02** — Verified DOCX text/metadata and empty-body extraction using
  minimal ZIP/XML parser inputs, plus missing-file and corrupt-container errors.
  All 148 offline tests pass. Registration and recursive mixed-format loading
  remain pending; these tests do not establish general Word-format fidelity.

- **2026-11-02** — Extracted `load_docx`; the owner confirms unchanged text
  preview and metadata on the real sample after the refactor. Next lesson adds
  isolated parser/error tests before DOCX discovery is enabled.

- **2026-11-02** — Verified the DOCX standalone prototype with docx2txt 0.9
  on `sample.docx`: one Document with source/type metadata and a text preview.
  The owner reports passing lint/format checks. Full-document extraction
  fidelity is not established by the preview; module extraction/tests follow.

- **2026-11-02** — Start the DOCX lesson with docx2txt for plain-text
  extraction, returning one Document per file with source/type metadata.
  This loader will not infer page numbers from extracted text; standalone
  verification precedes module extraction, tests, and registration.

- **2026-11-02** — The owner verified two real-model PDF answers through the
  CLI: the 30-minute lab duration cites `lt3-lab1.pdf` page 3, and the GoTravel
  support challenges cite page 4. Both answers agree with the inspected source
  text and display the supporting PDF page. This confirms two end-to-end smoke
  examples, not general PDF extraction, retrieval, or citation accuracy.

- **2026-11-02** — Verified Answer/CLI integration of structured references;
  source paths remain unchanged for evaluation while CLI displays PDF pages.
  All 144 offline tests pass. Real-model PDF ingestion, grounded answers, and
  page-citation inspection remain pending.

- **2026-11-02** — Verified structured Citation mapping with source/page
  deduplication, first-appearance ordering, plain-text references, and invalid
  passage-number filtering. All 142 offline tests pass. Answer/CLI integration
  is next, preserving raw source paths for existing evaluation consumers.

- **2026-11-02** — Verified PDF page numbers in numbered answer context while
  preserving plain-text context formatting; all 140 offline tests pass.
  Next: structured source/page citation mapping before Answer/CLI integration;
  evaluation must continue receiving unformatted source paths.

- **2026-11-02** — Registered PDF loading and verified recursive mixed-format
  discovery with lowercase/uppercase PDF suffixes. The owner reports 139 tests
  passing and unchanged 26/25-page real-PDF smoke output through the public
  loading entry point. Next: page-aware answer context, then citation display
  that preserves source paths used by evaluation.

- **2026-11-02** — Verified page-aware chunk IDs while preserving existing
  MD/TXT IDs. All 137 offline tests pass, including repeated real Chroma upserts
  that retain two pages with the same start index. PDF registration/mixed-format
  discovery is next; section-aware IDs remain part of EPUB integration.

- **2026-11-02** — Verified all 135 offline tests, including PDF text/metadata
  mapping, real blank-page preservation, and missing-file errors. Page-aware
  chunk identity is the next lesson before enabling PDF discovery.

- **2026-11-02** — Extracted `load_pdf` with explicit binary-file lifetime and
  preserved per-page source/type/1-based page metadata. The owner confirms
  unchanged smoke output for both real PDFs and passing lint/format checks.
  PDF test coverage and page-aware indexing remain pending.

- **2026-11-02** — Selected pypdf 6.21.4 for PDF text extraction. The owner
  ran the standalone prototype on two real PDFs (26 and 25 pages), reporting
  per-file page counts and extracted text/source/type/1-based page metadata
  for the first two pages. Full-document extraction quality is not yet assessed.
  Loader extraction, tests, and page-aware chunk IDs remain pending.

- **2026-11-02** — Verified registry dispatch, uppercase extensions, unsupported
  extension rejection, and multi-Document flattening; all 132 offline tests pass.
  Next lesson starts standalone PDF extraction with pypdf before integration.

- **2026-11-02** — Extracted plain-text loading into `loaders/text.py` and
  extension dispatch into `loaders/__init__.py`, preserving public import paths.
  The owner reports all 128 existing tests and loader lint/format checks passing.
  Dispatch and multi-Document regression coverage remain pending.

- **2026-11-02** — Verified the standalone loader registry on the existing
  Markdown corpus: one Document with source/type metadata and extracted text.
  Package extraction and dispatch regression tests remain pending.

- **2026-11-02** — Start M3 on `feat/multi-format-loaders`. Begin with a
  standalone extension-dispatch prototype and a uniform `list[Document]`
  loader contract before package extraction and format-specific dependencies.
  Make page-aware chunk identity and citation rendering explicit acceptance
  tasks; current source/start-index IDs can collide across PDF pages.

- **2026-11-02** — Close M2 after verified model comparison and documentation
  review. README now documents unified/staged evaluation, saved artifacts,
  offline reporting, local alias setup requirements, and metric limitations.
  AGENTS records the evaluation module/script boundary and avoids assuming an
  unqualified model name pins 8-bit weights. Final checks: 128 tests passing,
  Ruff lint and format checks passing, and all twelve evaluation cases valid.

- **2026-11-02** — Completed the verified 4-bit/8-bit comparison using the same
  8-bit reference judge. Validated and saved the 4-bit run report with grading
  batch `20261102T105639547639Z`: 12/12 matches and 100% mean source recall over
  nine answerable cases. Recorded 3.788 s versus 5.187 s mean generation time,
  differing observed contexts, and single-run/judge limitations. Documentation
  closeout remains before M2 completion.

- **2026-11-02** — Verified all twelve answers in 4-bit candidate run
  `20261102T105018572021Z`: IDs/questions and snapshot hashes match. Attached
  post-generation model observation confirming 4-bit/parallel 1/context 92672.
  Mean source recall is 100% over nine answerable cases; observed mean retrieval
  and generation times are 0.171/3.788 s. Reference quality has not yet been graded
  for this run; next switch to the same verified 8-bit judge used for the control.

- **2026-11-02** — Verified `archivist/qwen35-4bit` is loaded at 4-bit/parallel 1
  after unloading the 8-bit model. MLX reports context 92672 despite the same 8192
  request, versus 50432 for the 8-bit control. Prepared isolated run
  `20261102T105018572021Z` (six documents/chunks, twelve cases), attached its
  original preflight observation, and confirmed identical dataset fingerprints
  and parameters except candidate model/variant. Answer generation is pending;
  grade later with the same verified 8-bit judge, using sequential model residency.

- **2026-11-02** — Completed verified 8-bit control run `20261102T104331523050Z`
  using `archivist/qwen35-8bit` for both candidate and judge. Recomputed report
  matches: source recall 100%, reference matches 12/12, mean retrieval 0.228 s,
  mean generation 5.187 s. Input fingerprints are unchanged. Attached original
  preflight and post-run model observations confirming 8-bit/parallel 1/context
  50432; requested context was 8192. The 4-bit candidate and fixed 8-bit judge
  comparison remains pending; avoid simultaneous large-model residency when
  collecting the next run's timings.

- **2026-11-02** — Verified the explicitly loaded 8-bit alias and parallelism 1.
  The request specified context 8192 but `lms ps` reports 50432. Original copied
  model definitions contain no load-time context override. This is consistent
  with upstream MLX auto-fit issues #366/#2318, though the precise local cause
  has not been independently isolated. Saved the observed load profile under
  local `storage/model-profiles/`. Continue the same-dataset application comparison
  with requested and actual context recorded; do not claim a strictly controlled
  quantization-only timing effect when actual contexts differ. No runtime update
  or new model load was performed during this check.

- **2026-11-02** — Confirmed `lms get --select` did not switch the unqualified
  model's selected variant; no models were loaded at inspection time. The native
  load API also rejected the full indexed variant key. Added two new local model
  definitions under `~/.lmstudio/hub/models/archivist/`, each binding exactly one
  existing MLX weight repo, with original operation/customFields preserved.
  `lms ls` and the native models API identify `archivist/qwen35-4bit` as 4-bit and
  `archivist/qwen35-8bit` as 8-bit, both retaining reasoning off/on capability.
  No weight files were copied/downloaded or original definitions changed. The
  8-bit alias resolves in CLI estimation at context 8192/parallel 1 (13.63 GiB,
  low-confidence estimate); actual loading verification and comparison runs remain
  pending. Keep the local definition files for reproducing these API model IDs.

- **2026-11-01** — Audited installed weights and live model identity before the
  quantization comparison. Both Qwen3.5-9B MLX builds are present on the accessible
  external SSD; their config files report 4/8 bits. `lms ls --variants --json`
  and `lms ps --json` show the unqualified hub key currently selects/loads 4-bit.
  Earlier runs used that unqualified key plus hand-entered 8-bit labels, so their
  historical quantization is unverified; artifacts are retained unchanged.
  The installed CLI also rejected an @8bit key in a non-loading estimate command,
  matching upstream lms issue #588. Verified variant selection and fresh comparison
  runs are required. No models were downloaded, loaded, or unloaded during this audit.

- **2026-11-01** — Added two offline unified-entry tests with real temporary
  Chroma and fake models. Verified distinct candidate/judge IDs and temperatures,
  saved complete reports, restoration of prior environment/argv on success, and
  stopping before report generation when grading fails. Failure preserves the
  completed answer run and incomplete grading record, and removes temporary model
  overrides when no prior value existed (128 tests passing). M2 now awaits the
  4-bit comparison and final documentation closeout.

- **2026-11-01** — Verified the unified evaluation entry on a new real-model run
  `20261101T223119480432Z`. Preparation, twelve answers, twelve reference grades,
  and saved report completed in order. Report recomputation matches the saved
  artifact: source recall 100%, reference matches 12/12, mean retrieval 1.418 s,
  mean generation 9.617 s. Candidate/judge model selection is explicit; unified
  entry regression tests and the controlled 4-bit comparison remain pending.

- **2026-11-01** — Extracted `build_eval_report`; the report script now handles
  arguments and JSON display only. Thirteen offline cases verify partial source
  recall, unanswerable-case exclusion, reference-match denominators, mean timings,
  rejected incomplete/mixed/hash-mismatched/count-mismatched metadata, changed
  inputs/answer snapshots, missing grades, and invalid timing values (126 tests
  passing). The recorded 8-bit report remains unchanged.

- **2026-11-01** — Verified the standalone unified report and recorded the 8-bit
  single-run baseline: nine-case mean source recall 100%, twelve-case reference
  match rate 100%, mean retrieval 1.310 s, and mean generation 13.865 s. The report
  checks completed states, run identity, hashes, per-case snapshots, coverage/counts,
  and finite non-negative timings. No new model calls were needed. Report module
  extraction/tests, one-command orchestration, and 4-bit comparison remain pending.

- **2026-11-01** — Added three offline batch-judge script cases verifying saved
  true/false grades, source-run/result/input/prompt provenance, judge configuration,
  output schema, secret exclusion, and unchanged original answers. Failures on the
  first or second request preserve the actual completed rows, mark the batch
  incomplete, and do not fabricate failed grades (113 tests passing).

- **2026-11-01** — Extracted typed per-case reference-grade records and a lazy,
  dependency-injected batch grading iterator. The script retains incremental
  writes, progress counts, and metadata updates. Six new offline cases verify
  input-to-record mapping independent of answer-dictionary order, preserved false
  verdicts, deferred model calls, exception propagation after a yielded record,
  and rejected empty/duplicate/mismatched IDs (110 tests passing). Actual script
  persistence and provenance/failure-count regression coverage remain pending.

- **2026-11-01** — Completed standalone batch reference grading of recorded run
  `20261028T214751612403Z`; grading batch `20261101T204407833512Z` contains twelve
  grades, all reference matches. Verified saved answer/reference snapshots, IDs,
  questions, result-file hash, input fingerprints, metadata counts, and completed
  status. Judge: Qwen3.5-9B, user-labeled MLX 8-bit, temperature 0, thinking off.
  Spot-checked the cross-source comparison and French refusal reasons. A prior
  connection-refused attempt was preserved as incomplete with 0/12 grades. The
  100% figure is this judge's reference-match rate, not independently verified
  factual/citation accuracy. Reusable batch implementation/tests remain pending.

- **2026-10-31** — Extracted `ReferenceGrade`, `REFERENCE_JUDGE_PROMPT`, and
  dependency-injected `grade_reference`; the smoke script retains input selection,
  model configuration, and display. Six offline cases verify structured-output
  setup, payload contents, preservation of true/false verdicts, propagation of
  judge failures, and invalid output fields (104 tests passing). These tests
  verify code behavior; semantic judge calibration remains limited to the two
  previously observed real-model examples. Batch grading/provenance is pending.

- **2026-10-31** — Calibrated the standalone reference judge with one deliberately
  contradictory candidate: the saved SHA-256 answer plus an MD5 claim. It returned
  false and identified the conflict. Together with the correct-answer smoke check,
  this verifies two examples, not general judge accuracy. Restore the unmodified
  candidate input before reusable judge extraction and offline tests.

- **2026-10-31** — Verified the standalone local reference judge on recorded run
  `20261028T214751612403Z`, case `indexing-001`: JSON-schema output parsed and
  correctly accepted the SHA-256 answer. An initial connection-refused error was
  resolved by starting the local model service. Negative-case calibration and
  reusable judge implementation/tests remain pending. The owner reports moving
  model files to an external SSD, with the original local model directory linked
  to the corresponding SSD directory; the local API remains the integration point.

- **2026-10-30** — Added three offline script-workflow tests using temporary
  directories, real persistent Chroma, and fake embedding/chat dependencies.
  Verified successful preparation/execution uses copied inputs and recorded model
  parameters despite changes to the originals/current settings. Verified generation
  failure preserves earlier rows without completed status, and embedding setup
  failure leaves prepared status without results (98 tests passing).

- **2026-10-30** — Extracted `load_indexed_run` with explicitly supplied current
  software versions and removed duplicate checks from the execution script.
  Added eleven offline cases for matching runs, rejected states/schema, modified
  case/document snapshots, missing index files, changed Python/package versions,
  and preserving existing results (95 tests passing). These tests cover preflight
  validation using an index-file placeholder, not Chroma contents or the complete
  preparation/execution lifecycle.

- **2026-10-29** — Verified recorded run `20261028T214751612403Z` completed all
  twelve cases using its prepared snapshot/index. Result IDs and questions match
  the snapshot; fingerprints remain unchanged. All nine answerable cases have
  full source recall (mean 100%). Answer-quality reviews for this newly generated
  batch are still pending and cannot be inherited from the earlier run. Dedicated
  preparation/execution guard tests remain pending.

- **2026-10-28** — Prepared run `20261028T214751612403Z` with a copied twelve-case,
  six-document input snapshot, manifest, and fresh six-chunk Chroma index. Checked
  indexed status, snapshot hashes, case count, and index presence. Generation from
  this recorded run is pending; the old batch and its reviews remain separate.

- **2026-10-28** — Added strict `RunParameters` and switched configuration preview
  to serialize this explicit non-secret parameter model. Ten new offline test
  cases cover JSON round trips with/without a distance threshold, invalid ranges,
  strict integer typing, chunk overlap, blank variant labels, and unexpected API
  key fields (84 tests passing). The batch runner still needs to consume these
  parameters and construct an associated fresh evaluation index.

- **2026-10-28** — Verified offline configuration preview for the current MLX
  8-bit label, selected chat/embedding/chunk parameters, effective prototype
  retrieval settings (k=4, no distance threshold), data fingerprints, Python,
  and installed package versions. The label is user-supplied rather than server
  detected. This preview is not a historical run record; shared execution
  parameters, index association, and persisted run metadata remain pending.

- **2026-10-28** — Extracted typed evaluation data fingerprints and added seven
  offline tests. Fingerprints detect case-byte, document-content, and relative
  filename changes while ignoring unsupported/hidden files and absolute corpus
  location. Empty supported corpora are rejected (74 tests passing; Ruff passed).
  Run-settings capture and association with index construction remain pending.

- **2026-10-28** — Verified the standalone data-fingerprint prototype against
  the current twelve-case, six-document dataset. Case fingerprints cover raw
  bytes; corpus fingerprints cover relative filenames and file hashes with
  deterministic key ordering. Current fingerprints are not retroactive evidence
  of the data or index used by the earlier run. Module extraction, tests, and
  integration with run configuration/index provenance remain pending.

- **2026-10-28** — Completed rubric-v1 reviews for all twelve saved batch answers.
  Added ten assistant-reviewed decisions with source-based reasons and exact
  answer/citation snapshots to a new full-review file, retaining the two-review
  example. Existing validation and summary scripts confirm 12/12 coverage and
  12/12 passes for each criterion and the all-criteria check. Recorded these as
  preliminary assistant-reviewed observations rather than independent ratings
  or the final reproducible baseline.

- **2026-10-28** — Extracted pure `summarize_reviews` and typed review-summary
  counts; the standalone summary script retains result/dataset matching and
  display. Five new offline test cases verify partial/full coverage and that
  each individual failed criterion prevents an all-criteria pass (67 tests
  passing; Ruff passed). Structured manual review coverage remains 2/12; no
  full-dataset answer-quality score has been declared.

- **2026-10-28** — Verified the standalone manual-review summary: coverage is
  2/12 (16.7%); each criterion and the all-criteria check pass for both reviewed
  answers. Full-dataset answer pass rate remains N/A, with ten pending IDs listed.
  Reusable summary extraction and tests remain pending.

- **2026-10-28** — Added strict `AnswerReview`/`ReviewFile` models and reusable
  `load_reviews`; the validation script now delegates to the module. Added ten
  offline tests covering preserved snapshot whitespace, invalid judgment fields,
  unknown IDs, changed answers/citations, duplicate reviews, and wrong run files
  (62 tests passing; Ruff passed). Two of twelve answers have structured manual
  reviews; full review coverage and answer-score aggregation remain pending.

- **2026-10-28** — Saved two structured manual reviews for batch
  `20261028T131020882835Z`, with rubric version, answer/citation snapshots, three
  boolean judgments, and reasons. Verified both snapshots against the twelve-row
  result file; review coverage is 2/12, not a full-dataset answer score. Reusable
  validation and tests remain pending.

- **2026-10-28** — Defined separate manual answer criteria for correctness,
  completeness, and citation support. Concise answers need not repeat the
  reference verbatim or cite every expected retrieval source. Under this rubric,
  the saved batch's concise `cross-source-002` answer and French `privacy-002`
  refusal both pass all three checks. This does not change the earlier smoke
  answer's contradiction failure. Structured review persistence remains pending.

- **2026-10-28** — Extracted the pure `source_recall` metric and added eight
  parameterized offline tests. Source sets prevent duplicate passages from
  inflating recall; empty expectations return None and are excluded from the
  mean. The scorer still reports 100% mean source recall for the nine answerable
  cases in the saved batch (52 tests passing; Ruff passed). Automated answer
  quality checks and run configuration capture remain pending.

- **2026-10-28** — Verified the standalone source-recall scorer on the first
  saved batch: nine answerable cases scored 100% mean source recall; three
  unanswerable cases were reported as N/A and excluded. Result matching rejects
  duplicate IDs, missing/extra IDs, and changed question text. Reusable metric
  extraction and tests remain pending; this metric does not assess answer quality.

- **2026-10-28** — Extracted `run_eval_case` into `evaluation.py`, receiving its
  vector store, chat model, corpus path, and retrieval parameters explicitly.
  The batch script retains configuration and incremental JSONL output. Added
  two offline tests for result recording, a single retrieval call, reference
  isolation from prompts, deterministic timing boundaries, and skipping the
  model when retrieval is empty (44 tests passing; Ruff passed). The first batch
  recorded mean retrieval/generation times of 1.447/13.703 seconds; these include
  request overhead and any model loading, without a controlled warm-up protocol.
  Automated scoring and run configuration capture remain pending.

- **2026-10-28** — Completed the first twelve-case batch run with the standalone
  prototype (`20261028T131020882835Z.jsonl`, under ignored `storage/eval-results`).
  All nine answerable cases retrieved every expected source at top-k four
  (mean source recall 100%); all three unanswerable cases refused without citations
  on manual inspection. `cross-source-002` no longer contradicted itself, but
  only explicitly stated and cited the backup side of the comparison. These are
  preliminary observations; automated scoring, run configuration capture, and
  reusable runner tests remain pending before declaring a formal baseline.

- **2026-10-28** — Smoke-tested the expanded six-document index with top-k four.
  `cross-source-002` cited both expected sources but incorrectly opened by saying
  conversation exports contain original files, contradicting its later correct
  explanation and conclusion. Treat this answer as a manual quality failure.
  The complete `privacy-002` output correctly stated in French that the context
  does not specify external diagnostic data retention, without citations; it
  passed manual inspection. Preserve these
  observations for baseline evaluation before changing prompts or model settings.

- **2026-10-28** — Completed the initial golden dataset: twelve validated cases
  over six documents, adding import, search, and export topics. Includes nine
  answerable cases, three unanswerable cases, two cross-source questions, and
  French answer/refusal coverage. The five newest cases have not been run through
  RAG yet; automated scoring and baseline measurements remain pending.

- **2026-10-28** — Manually smoke-tested RAG using an isolated evaluation index
  (three documents, three chunks). The backup answer included both required facts
  and cited `backups.md`; the unsupported encryption question received a refusal
  without citations. The privacy answer correctly described external transmission
  and cited `privacy.md`; the cross-source answer covered both facts and cited
  `indexing.md` and `backups.md`. All four added cases passed manual inspection.
  These observations are not a scored evaluation baseline.

- **2026-10-28** — Expanded the evaluation seed to seven validated cases across
  three documents. Added backup and privacy topics, a two-source question, and
  an unanswerable backup-encryption question. Further corpus expansion is needed
  to measure source selection with the default top-k of four.

- **2026-10-28** — Added a seed evaluation corpus and three reference cases.
  Added typed dataset loading, source validation, and eight offline tests
  (42 tests passing overall). The dataset still needs expansion before baseline evaluation.

- **2026-10-28** — Enabled LangSmith tracing for the CLI using agent-based
  workspace configuration. Required `langsmith>=0.14.9` and
  `langchain-core>=1.6.11`; disabled tracing during tests to keep them offline.
  Verified the standalone smoke script and a real CLI answer trace.

- **2026-10-09** — Desktop apps (LM Studio, Bionic) removed; models now served by the headless
  `llmster` daemon (`lms daemon up` + `lms server start`). Pitfall found: after the apps were
  removed the hub model definition was gone, so the chat model appeared as `qwen3.5-9b-mlx`
  with no reasoning config — `reasoning_effort` was silently ignored (1,190 thinking tokens,
  ~211 s per answer). `lms get qwen/qwen3.5-9b --mlx` restored it (171 KB, no re-download).

- **2026-10-09** — Model runtime switched from Ollama to LM Studio's engine (Bionic and
  LM Studio share `~/.lmstudio`; `lms server start` launches whichever app ran last). Models:
  `qwen/qwen3.5-9b` (MLX 8-bit) and `text-embedding-qwen3-embedding-0.6b` (GGUF Q8).

- **2026-10-09** — M1 completed: `archivist ingest` / `ask` work end to end on local
  Ollama models. Known limitations recorded under M1 and scheduled into M1.5, M5 and Backlog.

- **2026-10-08** — Decided to replace Ollama after M1 (attribution, closed-source GUI, cloud
  pivot, proprietary model store); added M1.5 to evaluate OpenAI-compatible local runtimes.
  Added multi-granularity retrieval to M5; user feedback on answers moved to Backlog.

- **2026-10-05** — M0 completed: Typer CLI (`archivist config`), ruff/pytest config, 5 passing tests.

- **2026-10-05** — Default models chosen: chat `qwen3.5:9b-mlx` (fast on Apple Silicon via MLX,
  supports tools for M4), embeddings `qwen3-embedding:0.6b` (fast re-indexing during experiments).
  Compare against larger embedding variants (4b / 8b) once the M2 eval exists.

- **2026-10-05** — Switched LLM and embeddings from OpenAI to local **Ollama** (`langchain-ollama`)
  to avoid paid APIs. Cloud providers moved to backlog as an optional, config-selectable backend.

- **2026-10-05** — Default branch is `master` (not `main`); AGENTS.md git workflow updated.
  Remaining M0 work continues on `chore/project-scaffolding`. OpenAI API not yet funded —
  not needed for M0; M1 will keep loading/splitting and tests offline (fake embeddings) until it is.

- **2026-10-05** — M0 started. Chose `pydantic-settings` for configuration; M0 deps limited to
  `typer`, `pydantic-settings` (runtime) and `pytest`, `ruff` (dev). LangChain deps deferred to M1.

- **2026-10-05** — Initial roadmap: milestones M0–M6 and backlog defined. Decisions: OpenAI for LLM
  and embeddings, Chroma as vector store, CLI first then Streamlit, docs in English.
