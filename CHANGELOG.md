# Changelog

All notable changes to `ann-router` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] - 2026-12-31

### Changed

- **A sandbox where `os.cpu_count()` answers `None` now reports `"cpu_count": 1`.** The hardware report reads `osh.cpu_count_logical()`, the macOS checks call `osh.macos()`. Apple Silicon still means an arm64 interpreter: under Rosetta, Python loads x86_64 wheels, so the router keeps it on the CPU profile.

## [0.5.0] - 2026-12-29

### Changed (breaking)

- **The JSON commands print one envelope, `{"ok", "data", "error"}`.** `route`, `build`, `search`, `bench` and `capabilities` move their result under `data`. A refused criterion sets `ok` to false and puts the exception type and its message in `error`, on stdout, while the one line on stderr stays. `route --markdown` is unchanged. Read `.data.backend` where a script read `.backend`.

### Changed

- **Dependencies keep a floor only.** No requirement has an upper bound any more (`os-helper>=4.3.0` instead of `os-helper>=4.3.0,<5`). A cap published on PyPI stays frozen there, so each major of a sibling forced a release of this package before the two would install together. The `numpy<2` beside annoy stays, since it excludes a known ABI break rather than a future release.
- **The JSON envelope comes from os-helper.** The command line builds on `os_helper.envelope` from os-helper 4.4.0, which replaces this package's own copy. What it prints stays the same.
- `scripts/sync_docs_from_csv.py` no longer names a model. Without `--model`, standpoint names the axes with whatever best-engine-ai-helper resolves for this machine, instead of `gemma3:12b`.
- **The `[all]` extra leaves annoy out from Python 3.13.** annoy and its `numpy<2` pin install only below Python 3.13. numpy 1.x has no wheel for 3.13, so pip compiled numpy from source for one optional engine.
- **The quick start starts from PyPI.** `pip install ann-router` comes first, with the clone moved to "From a clone". The quick start names the `[hnsw,turbovec]` extras its output depends on and says what the base install returns (exact search, with the preferred engine named). It warns that hnswlib compiles from source on Python 3.13.
- **The Windows console fix comes from os-helper.** The cp1252 fix of the previous release now calls os-helper's `console_never_refuses_a_character()` in place of a local copy of that function. os-helper 4.3.0 is the new minimum.
- **The MCP (Model Context Protocol) surface runs on FastMCP.** Installing the `[mcp]` extra now pulls `fastmcp` in place of `fastapi-mcp` and its `mcp<2` cap, which clashed with every package needing version 2 of the `mcp` library. Python 3.11 and later get fastmcp 4, built on `mcp` 2.x, while Python 3.10 gets fastmcp 3, which stays on `mcp` 1.x. Every HTTP route is published as a tool at the same `/mcp` path, as before.

### Fixed

- **`ann-router-mcp` without its extra prints one line.** A missing extra ended in a traceback that buried the install command. The command, `--help` included, now prints that command (`pip install 'ann-router[mcp]'`) on one line and exits 1. A library import of the module raises `ImportError` as before.

## [0.4.1] - 2026-12-07

### Fixed

- **`--help` survives a redirected Windows console.** Redirected on Windows (`--help > help.txt`, a CI log), stdout takes the cp1252 code page, which has neither ⭐️ nor →, so the last line of the help killed the command with a `UnicodeEncodeError`. stdout and stderr now print `?` for a character the code page lacks; a test replays the `--help` of each console script on a cp1252 stream.

## [0.4.0] - 2026-11-23

### Added

- Every command line ends its `--help` on one line, after a blank one: `⭐️ on GitHub: https://github.com/warith-harchaoui/ann-router`. A test checks it for each console script. README.md and LISEZMOI.md carry one invitation to star the repository, right after the paragraph that says what the tool does.

### Changed

- Every module that logs declares `logger = logging.getLogger(__name__)` at the top and logs through it instead of `osh.info(...)`, so each record carries the module's dotted name rather than `os_helper`, and a CLI that configures its own package logger now sees them. Logging is still configured only in the entry point.
- CODING.md states the logging rule (a module logger, configuration only in the entry point).

## [0.3.4] - 2026-11-15

### Changed

- **No upper bound on Python any more.** `requires-python` was capped at
  `>=3.10,<3.14` with no recorded reason, which refused every newer Python at install
  time; it is now `>=3.10`. Badges and prerequisites say "Python 3.10 or later".

## [0.3.3] - 2026-11-05

### Fixed

- **`ann-router-mcp --help` started a server on 8019 and never returned.** The
  entry point called uvicorn straight away and ignored its arguments. It is
  now a click command: `--help` answers, `--host` / `--port` override the bind,
  and a bare run serves on `127.0.0.1:8019` exactly as before. A test runs
  every console script with `--help`.
- **`TRIGGERS.md` and the skill's `references/triggers.md` are identical
  again.** The skill copy carried a "When NOT to use ann-router (SKIP)"
  section the root lacked; both now hold it (it replaces the shorter "What it
  does NOT do" list), and the files read section names `ANN_ROUTER_PG_DSN`.
  `scripts/check_triggers.py` and the skill test now fail when the two
  copies differ.

## [0.3.2] - 2026-11-01

### Fixed

- **The published metadata capped `os-helper<4`, so nobody installing from the
  index could reach 4.0.0.** The ceiling was raised in this repository on
  2026-10-31, but a wheel's `Requires-Dist` is frozen at upload: until this
  release a fresh resolve still pulled os-helper 3.1.0 and the raised ceiling
  reached no installer at all. This release is what carries the `<5` to the
  index. This package never calls `hashfile` or `hashfolder`, the two functions whose
  contract 4.0.0 tightened, so the ceiling was the only thing in the way.

## [0.3.1] - 2026-10-28

### Added

- `tests/test_catalog_matches_policy.py` keeps the catalogue honest about the
  thresholds it quotes. Proven by breaking it: restoring `10k` fails with
  `assert 1000 in {10, 10000}`.

### Fixed

- **`ann-router capabilities` told readers `n < 10k`; the router crosses over
  at 1000.** `backends.yaml` is not an internal note -- the CLI prints it and
  the docs render it -- and its `exact` entry had been quoting a figure ten
  times larger than `policy.EXACT_MAX_N`. The entry now quotes the real
  crossover and the 10 ms reference budget it was calibrated at, since the
  number scales with `latency_budget_ms` and reads as absolute without it.

- **The package docstring claimed `import ann_router` "works even with only
  numpy installed".** It does not: four base dependencies are declared (click,
  numpy, os-helper, pyyaml). The true and more useful claim -- that no *engine*
  is imported at import time -- is what it says now.

- `skills/ann-router/SKILL.md`'s frontmatter was not valid YAML:
  `description:>-` has no space after the colon, so the whole block failed to
  parse and anything reading the skill saw no description at all.
  `tests/test_skill.py` missed it by asserting the substring `"description:"`
  rather than parsing the frontmatter.

### Documentation

- **The six documents now carry the suite's shared spine** (CODING.md rules
  16-18). `README`/`LISEZMOI` gained `## The Promise` / `## La promesse` and
  `## Status` / `## État du projet` as headings over prose that was already
  there, and `Quick start (library)` / `Démarrage rapide (bibliothèque)` lost
  their parenthetical so the heading is the two words the rule names.
  `LANDSCAPE`/`PAYSAGE` gained `## When to pick what` / `## Quand choisir
  quoi`, including the cases where the honest answer is *not* this package, and
  `Positioning` moved below `Positioning map` to match the required order.
  `EXAMPLES`/`EXEMPLES` gained the language-switch links they never had, plus
  `## Table of Contents` / `## Table des matières`, `## Setup` / `## Mise en
  place`, `## Command line` / `## Ligne de commande` and `## Troubleshooting` /
  `## Dépannage`.

- **Every example output is now measured rather than sketched.** All thirteen
  Python blocks in each examples file were executed and their real stdout
  pasted back. That caught three documents making a false claim: `auto_index`
  on 5 000 vectors was shown returning `exact`, when the calibrated
  `EXACT_MAX_N` has been 1 000 since the policy was measured, so it returns
  `hnsw`; the README and LISEZMOI repeated the same "a 5k-vector corpus wants
  an exact scan" in prose; and the fallback example asserted an `hnsw` result
  that only happens on a machine without the turbovec extra, which the
  documenting machine was not. The fallback is now demonstrated by making one
  adapter report itself unavailable, so the pasted rationale is the one the
  router really prints.

- **Stale version and dependency claims corrected.** Both entry points cited
  `v0.1.6` and `0.1.x` three minor releases after 0.3.0 shipped, and claimed
  `import ann_router` "works with only numpy installed" when the package
  declares four core dependencies. The same numpy-only claim is still in
  `ann_router/__init__.py`'s module docstring.

- **The comparison document's one competitor benchmark is now sourced.** The
  pgvectorscale figure was re-verified against TigerData's own post and is
  cited there, with the dimensionality it was measured at, the note that its
  publisher also publishes pgvectorscale, and the index-build time the original
  reports alongside it — Qdrant builds the same index in under a third of the
  time. A comparison that quotes only the flattering half of someone else's
  benchmark is advertising.

## [0.3.0] - 2026-10-25

### Changed
- **One command line, built with click.** `ann-router` now runs the click
  implementation. The argparse CLI and the `ann-router-click` twin are both
  gone, along with the `[cli]` extra: `click` is a core dependency, since the
  CLI is no longer optional.

  The suffix named the parsing library, not the interface — it belonged to the
  migration. And keeping two front-ends meant every scenario was written twice
  so the pair could be checked for drift; one door needs no such check.

  Verified before the removal, by introspecting the `ArgumentParser` and
  `click.Group` objects rather than diffing help text: the two agreed on all
  five subcommands and on every flag, so nothing was lost in the swap.

- `cli_click.py` is now `cli.py`, and `cli_argparse.py` is deleted. The module
  no longer guards its own `import click` behind a try/except with an
  install hint, because the dependency is no longer optional.

- **The dev command lines moved to click as well**, so no argparse is left in
  the repository: `bench/harness.py`, `bench/calibrate.py` and
  `scripts/sync_docs_from_csv.py`. Every flag keeps its exact spelling, and
  `-h` keeps working beside `--help` — argparse supplied the short form for
  free and click does not, so each command declares
  `context_settings={"help_option_names": ["-h", "--help"]}`: a regression
  prevented, not a gap filled. None of these files ships in the wheel
  (`[tool.setuptools.packages.find]` includes only `ann_router*`, verified by
  building one), so no version moved.

  The sweep flags were the risk. `--dims`, `--targets`, `--ns` and
  `--backends` were argparse `nargs="+"`, which takes every value after one
  occurrence; click's `multiple=True` takes one value *per occurrence*, so
  `python -m bench.calibrate --dims 128 384 768` — the spelling in
  `bench/README.md` and `run_bench.sh` — would have calibrated dim 128 alone
  and treated `384 768` as stray positionals. Silently: a wrong threshold, not
  an error. `bench.VariadicCommand` normalises the argv through click's public
  `Command.parse_args` hook before parsing, and two tests in
  `tests/test_bench.py` hold it — one asserts the three-value form arrives as
  three, the other that no command carrying a multi-value flag is a plain
  `click.Command`. Both were watched failing with the `cls=` removed.

- `tests/test_bench.py` built `argparse.Namespace` objects to drive
  `cmd_dryrun` and called `build_parser()`. It never had a command line of its
  own, so it gained none: the `cmd_*` functions now take keyword arguments,
  and the parser test became a click-group test that also pins the `\f`
  keeping numpydoc out of every rendered `--help`.

- `os-helper` cap widened to `<4` (os-helper 3.0.0 dropped its own CLI).

### Migration
`ann-router-click <cmd>` becomes `ann-router <cmd>` — same subcommands, same
flags. `pip install "ann-router[cli]"` fails on the unknown extra; plain
`pip install ann-router` now carries the CLI.

## [0.2.0] - 2026-10-19

### Added

- **`sensitivity`: how close the routing call actually was.**

  The policy is a priority-ordered tree of threshold guards, so a rationale
  reads exactly as confident a hair either side of a boundary. With
  `n_vectors=500_000, dim=768, dynamic=True`, a `target_recall` of **0.89**
  routes to turbovec and **0.90** routes to hnsw. One percentage point —
  comfortably inside the noise of how anyone picks a recall target — changes
  the engine, and nothing in the wording suggests it. `n_vectors` has the same
  shape: 800 routes to exact, 1000 to hnsw.

  This package's contract is a *discussable* rationale, and a recommendation
  you cannot argue with is not discussable. So every decision now carries the
  small changes that would change it:

  ```python
  choice = route(Criteria(n_vectors=500_000, dim=768, dynamic=True, target_recall=0.89))
  choice.sensitivity
  # [{'criterion': 'target_recall', 'from': 0.89, 'to': 0.9,
  #   'backend': 'hnsw', 'relative_change': 0.0112}]
  ```

  Available on `BackendChoice.sensitivity` and through `to_dict()`, so the
  library, CLI, API and MCP surfaces all get it without asking.

  An empty list is the reassuring case: no criterion flips the verdict within
  25 %, so the pick survives however roughly the criteria were measured.

  **It reports what a hand-written note would miss.** At `n_vectors=900` it
  flags the *latency budget* alongside `n_vectors` — both sit near a boundary
  there, and nobody writing the rationale by hand would have thought to mention
  the latency budget on a 900-vector corpus.

  Implementation notes worth keeping: it scans linearly rather than bisecting,
  because the rules are not monotonic in every criterion and a bisection could
  step over a narrow band and report stability that is not there; and it is
  computed against the *policy* rather than against availability, since "would
  the rules have chosen differently?" is the question a reader of the rationale
  is weighing — a pick forced by a missing backend is already explained by
  `considered`.

## [0.1.9] - 2026-09-03

### Fixed

- **Non-atomic `.meta.json` sidecar write in `do_build`.** A plain
  `open(path, "w")` + `json.dump` could leave a truncated sidecar file if
  the process died mid-write; `do_search` trusts that exact file to rebuild
  the index adapter without guessing. Now written via a same-directory
  temp file + `os.replace`.

## [0.1.8] - 2026-08-24

### Fixed

- **`TurboVecIndex.add()` could silently collide with ids already on disk
  after `load()`.** Same root cause as the `build()` fix in v0.1.7, one
  call away: turbovec's native `IdMapIndex` exposes no way to enumerate or
  count its ids, so the id high-water mark `add()` relies on is genuinely
  unrecoverable after loading a persisted index. `load()` now sets
  `_next_id` to an explicit `None` sentinel, and a bare `add()` on an
  index in that state raises a clear `RuntimeError` pointing at
  `add_with_ids(vectors, ids)` instead of guessing `0` and colliding.
  Regression test:
  `test_turbovec_bare_add_after_load_raises_instead_of_colliding`.

## [0.1.7] - 2026-08-21

### Fixed

- **`TurboVecIndex.add()` (no explicit ids) crashed or silently collided with
  the ids `build()` had already inserted.** The adapter's internal id
  high-water mark (`_next_id`) was only ever set inside `add_with_ids()`;
  `build()` never touched it, so a bare `add()` call right after `build()`,
  with no `add_with_ids()` call in between, restarted id assignment at 0 and
  collided with the ids `build()` had just assigned
  (`ValueError: id 0 already present in index`). `build()` now seeds
  `_next_id` from the ids it just inserted, so a later `add()` continues past
  them. Added a regression test to `test_backend_lifecycle` covering a bare
  `build()` then `add()` sequence, for every backend.

## [0.1.6] - 2026-08-17

### Fixed

- **`auto_index()` routed on the caller's possibly-stale `Criteria.n_vectors`/
  `.dim`, not the array's real shape**, contradicting its own documented
  contract ("the array wins... the criteria are advisory for routing"). Only
  the *built index's* `dim` came from the array; the routing decision itself
  (which backend gets picked) ran on the un-corrected criteria first —
  `raw_memory_gb()` is `n_vectors * dim`, feeding the tight-memory rules, so a
  wrong `dim` could silently route to the wrong backend. Now reconciles
  `criteria` against `vectors.shape` before routing.
- **Tests**: `test_backend_lifecycle[annoy]` could hard-fail with a confusing
  "recall@10=0.000" on a machine where `annoy`'s native extension is
  importable but returns wrong results (observed on Python 3.13; annoy is
  unmaintained upstream, no official 3.13 support). Added a direct
  self-check of the installed extension before running the recall test, and
  skip with a clear reason when it fails — same treatment as the existing
  pgvector-needs-a-live-server skip. Not an ann-router bug: verified with a
  raw, ann-router-independent repro against the bare `annoy` package.

### Documentation

- **README.md/LISEZMOI.md** opened by using "vector," "ANN," and "engine"
  before ever grounding what a vector actually is in this context. Reordered
  so the concrete explanation (turning a photo, sentence, or product into a
  list of numbers, similar things landing close together, why approximate
  search is needed at scale) comes first, then the router framing. Also
  glossed "RAG," used but never explained anywhere in the file.
- Removed the em dash used as a title/subtitle separator and as a
  mid-sentence aside from every module-opening docstring (25 files), per
  this project's writing charter; no meaning change. Fixed a stray French
  word ("brique") left in `ann_router/__init__.py`'s English docstring.

## [0.1.5] - 2026-08-15

### Fixed

- **`Criteria.validate()` did not check `hardware`/`metric` against their
  allowed values.** Both are typed `Literal` for static checking only —
  `Literal` is not enforced at runtime, and every surface (CLI/API/MCP)
  ultimately accepts them as plain strings (`CriteriaModel.hardware`/
  `.metric: str` in `api.py`). Without this check, a typo (e.g.
  `metric="euclidean"`) did not raise: every backend's search path treats
  any string outside `{"cosine", "ip"}` as L2 silently (see e.g.
  `backends/exact.py`), so a caller's typo would compute wrong-semantics
  distances with no indication anything was ignored, instead of a clear
  rejection at the one validation choke point every surface funnels
  through. `validate()` now raises `ValueError` for both.
- **The HTTP API collapsed `Criteria.validate()`'s `ValueError` into a
  generic 500.** `POST /route` with malformed criteria (an out-of-range
  field, or now an unrecognised `hardware`/`metric`) now returns 400 with
  the library's own message instead of an opaque 500.
- **Both CLI twins printed a raw Python traceback on a library exception**
  (e.g. `Criteria.validate()`'s `ValueError` — reachable via `--n-vectors`,
  which, unlike `--hardware`/`--metric`, is not constrained by argparse's
  own `choices=`) instead of a clean one-line message. Both `ann-router`
  and `ann-router-click` now print `Error: ...` to stderr and exit 1;
  `ann-router-click`'s console-script entry point now points at a new
  `cli_click.main()` wrapper (was the bare `cli` group).

## [0.1.4] - 2026-08-13

### Fixed

- **`rank_backends()` never actually consulted `HIGH_RECALL`**, despite the
  threshold being calibrated specifically for this (`bench/results/
  calibrated_policy.yaml`: turbovec's measured recall consistently undershoots
  0.9 at every calibrated dim/n) and `Criteria.target_recall`'s own docstring
  promising "high values push toward exact/HNSW and away from aggressively
  quantised indexes." The `turbovec` rule fired for any `dynamic=True` corpus
  regardless of `target_recall`, so a caller asking for the house default
  (`target_recall=0.95`) on a dynamic corpus was silently routed to a backend
  proven not to meet that recall. The `turbovec` rule now also requires
  `target_recall < HIGH_RECALL`; the `hnsw` fallback rule's rationale now
  distinguishes this case (recall too high for turbovec) from the pre-existing
  one (turbovec policy-eligible but not installed at runtime). `POLICY_VERSION`
  bumped `1.1.0` -> `1.2.0` (a decision-tree logic change, not just a threshold
  value). README/LISEZMOI/EXAMPLES/EXEMPLES updated: the Quick Start demo used
  `target_recall=0.95` with `dynamic=True` and claimed `'turbovec'`, which is
  no longer true and never should have been claimed as the default behavior.

## [0.1.3] - 2026-08-13

### Fixed

- **`HNSWIndex`/`AnnoyIndex`/`TurboVecIndex.search()` did not pad short
  results to `(q, k)`**: `ANNIndex.search()`'s documented contract is a
  rectangular `(q, k)` result with `-1`-padded ids when the corpus has fewer
  than `k` points (already honoured by `ExactIndex`, `FaissIndex`,
  `QdrantIndex` and `PgVectorIndex`), but hnswlib, Annoy and turbovec all
  return only as many columns as the corpus actually has, so those three
  adapters silently returned a narrower array instead. Added a shared
  `ANNIndex._pad()` helper (used by `ExactIndex` too, replacing its private
  duplicate) and applied it to the three affected backends. Covered by a new
  regression assertion in `tests/test_backend_lifecycle` (build a 3-vector
  corpus, search for k=10, assert the padded shape and fill value).

### Changed (bundled, previously unreleased on `main`)

- Converted `LANDSCAPE.md`/`PAYSAGE.md` to the suite's mechanical
  CSV -> standpoint-figure pipeline.
- Full documentation rewrite pass for `WRITING.md`/`ECRITURE.md` compliance
  and freshness; added `EXEMPLES.md` (French sibling of `EXAMPLES.md`) and a
  README "Documentation" section (`Install` renamed to `Installation`).
- `requirements-dev.txt` is now derived from `pyproject.toml`'s `[dev]`
  extra rather than hand-maintained.
- Updated `blob`/`raw` GitHub links from `master` to `main` (the default
  branch was renamed).

## [0.1.2] - 2026-08-09

### Changed

- **CI had no lint job at all** (only `test` and `package`). Added a `lint`
  job running `ruff check .` + `ruff format --check .`, matching the rest
  of the suite; the tree was already clean.
- **`assets/logo.png` recolored to the suite reference palette**
  (OT color-transfer, applied in an earlier session but never committed).

## [0.1.1] - 2026-08-08

- **Applied the bench calibration to `policy.py`**: thresholds bumped from
  the provisional values to the measured crossovers in `bench/results/`;
  provisional routing retired now that real numbers back every threshold.
- **Fixed `_fit_predict_crossover` ignoring `target`/`nq`/`seed`** when
  gathering points for the dichotomic bisection search.
- **Suite-consistency fixes for full `ai-helpers` membership**: added the
  missing `ann-router-mcp` console-script entry (`ann_router.mcp_server:main`)
  — every other surface (argparse CLI, click CLI, FastAPI API, FastAPI-MCP)
  already existed in code but had no installed entry point for the MCP/API
  door, unlike every other suite member's `<name>-mcp` script. Fixed a
  `__version__`/`pyproject.toml` drift (`0.1.0` vs the just-bumped `0.1.1`)
  caught by this repo's own `test_version_is_consistent` guard.

## [0.1.0] - 2026-08-06

Initial release. First cut of the ANN vector-search router for the *AI
Helpers* suite. (The suite's `CHANGELOG` convention keeps every change ever
made under the version that first ships it — nothing below this line reached
PyPI before today, so it is all one initial release, not a diff against a
prior published version.)

### Changed
- **MCP door rebuilt on `fastapi-mcp`**: `ann_router/mcp_server.py` no longer
  hand-writes three `@server.tool()` wrappers duplicating `api.py`'s
  route/capabilities/bench parameter lists and docstrings. It now mounts
  `fastapi-mcp` on a fresh copy of the same FastAPI app (each route tagged
  with an explicit `operation_id`), so the three MCP tools are generated
  from — and always match — the REST API's schema. This is an architectural
  change: MCP is now served over **Streamable HTTP** (`/mcp` on a running
  app, default port 8019), not stdio; `pip install 'ann-router[mcp]'` now
  pulls in `fastapi`/`uvicorn` too. Verified end to end (initialize handshake,
  `tools/list`, `tools/call` for all three tools) against a live server, not
  just import-time. `mcp<2` is pinned — `fastapi-mcp==0.4.0` breaks against
  the `mcp==2.0.0` `Server()` signature change.

### Added
- **`bench/` calibration sweep run to completion**: 491 measured cells across
  `exact, turbovec, hnsw, faiss, annoy, qdrant, pgvector` (n up to 1,000,000;
  dim in {128, 384, 768}), including dichotomic bisection of the
  `EXACT_MAX_N`/`FAISS_MIN_N` crossovers. See `bench/results/`.
- **`bench.calibrate` now also emits a coloured Mermaid decision tree**
  (`bench/results/decision_tree.md`) with the measured thresholds filled in
  per dimension, regenerated on every calibration run.
- **`bench.harness dry-run`**: a fast (~seconds), exhaustive-over-backends
  smoke test on a tiny grid, never touching `measurements.yaml`. Catches a
  broken backend before it pollutes a real measurement (see Fixed, below).
- **`run_bench.sh`** (repo root): the sweep launcher, with an `all` target
  chaining `dry -> day1 -> day2 -> day3 -> bisect -> calibrate`, resumable at
  every step. Pins the `ann-router` conda env's interpreter explicitly.
- **`environment.yaml`**: minimal conda environment for local use, delegating
  every actual dependency to `requirements.txt`.
- **`Dockerfile`**: a server image with every pip-installable backend + the
  `[api]` extra, serving the HTTP door on port 8018.
- **CI**: ultra-light GitHub Actions (`.github/workflows/tests.yml`) and
  GitLab CI (`.gitlab-ci.yml`) — a `test` job runs the suite on the
  always-available core install, and a `package`/`package` stage only runs
  (never fails) when `test` succeeds, via a `needs:` dependency.
- **`Criteria.latency_budget_ms` is now load-bearing**: it was collected but
  never consulted. `ann_router.policy.effective_exact_max_n` scales
  `EXACT_MAX_N` by `latency_budget_ms / LATENCY_REFERENCE_MS` (a new
  threshold, default 10 ms — the same reference `bench.calibrate.exact_max_n`
  was already calibrated against) before every rule's n-vectors comparison,
  since a brute-force scan's cost is ~linear in n for fixed dim: a tighter
  budget shrinks the exact/ANN crossover, a looser one extends it. Every
  other threshold (`FAISS_MIN_N`, `HIGH_RECALL`) is unaffected.

### Changed
- **Calibration applied to `ann_router/policy.yaml`** (`POLICY_VERSION`
  `1.0.0` -> `1.1.0`): `bench.calibrate` measured per-dimension thresholds
  from the 491-cell sweep (`bench/results/calibrated_policy.yaml`) —
  `EXACT_MAX_N` 384->1000/768->5000/128->never lost in range, `FAISS_MIN_N`
  128->20000/384->5000/768->1037, `HIGH_RECALL` 0.9 consistently across all
  three dims. Since the shipped policy uses one scalar per threshold (not
  per-dim), each was reduced conservatively across the measured dims —
  `EXACT_MAX_N` takes the minimum non-null value (`10000` -> `1000`),
  `FAISS_MIN_N` the maximum (`1000000` -> `20000`), `HIGH_RECALL` was
  unanimous (`0.95` -> `0.9`) — so no threshold is trusted beyond what was
  actually measured at every calibrated dim. The now-obsolete
  `ann_router.policy.PROVISIONAL_ROUTING` router-layer override (which had
  redirected every non-exact pick to `turbovec` while the calibration above
  was still unreviewed) is removed; `ann_router.router.route` now trusts
  `rank_backends` directly.
- **Test suite consolidated**: `tests/test_backends.py`'s five parametrized
  checks per backend (recall, save/load, add, remove, capabilities) merged
  into one `test_backend_lifecycle` per backend plus the standalone
  capability-descriptor check, cutting collected test items while keeping
  the same behavioural coverage on one continuously-built index. Coverage of
  `ann_router/` rose to ~86%.
- Fixed the `turbovec` `bit_width` sweep ladder (`bench/harness.py`,
  `bench/plan.yaml`): `8` is not a valid `bit_width` (only 2/3/4 are) and was
  crashing every turbovec calibration cell.
- **`.gitignore` reviewed end to end**, not just appended to. The comparison
  CSVs behind `LANDSCAPE.md`/`PAYSAGE.md` (`references/landscape-{en,fr}.csv`,
  moved from `.private/`) and their generator (`scripts/sync_docs_from_csv.py`)
  are now tracked: both are the reproducible source of already-committed docs
  and contain nothing private (public 1-5 competitive ratings, no secrets),
  so a fresh clone could not previously regenerate those tables/SVGs at all.
  `.private/` stays ignored for genuine personal session notes. The local
  index-artifact patterns (`*.ann`, `*.tv`, `*.faiss`) were replaced with
  what the code and docs actually produce (`*.idx`, `*.hnsw`, `*.meta.json`,
  `*.ids.npy`) — the old ones matched no real backend output. The dead
  `*config.json` rule (no JSON config anywhere in this project — it's all
  YAML) was dropped. `bench.calibrate`'s `source:` field in
  `calibrated_policy.yaml`/`decision_tree.md` now records a repo-relative
  path instead of the generating machine's absolute path.

### Removed
- **ScaNN dropped entirely** as a supported backend (adapter, registry entry,
  policy rule, `SCANN_MIN_N`/`SCANN_MIN_RECALL` thresholds, `backends.yaml`
  catalog entry, `scann` extra in `pyproject.toml`) — no Apple-Silicon wheel
  exists, and the project has definitively abandoned it rather than keep
  carrying an always-unmeasured heuristic. `ann-router` now routes among six
  backends: exact, turbovec, hnsw, faiss, annoy, qdrant, pgvector (plus the
  pgvector/qdrant persistence layer — seven registered adapters total).

### Fixed
- **annoy measurements recorded under the wrong interpreter**: the base conda
  env's `annoy` PyPI build is silently broken on this machine (near-empty
  neighbour lists, no error) while the project's own `ann-router` conda env
  works correctly. 23 polluted `measurements.yaml` rows were purged and
  `run_bench.sh` now pins the interpreter explicitly so this cannot recur
  silently — `bench.harness dry-run` also now catches this class of bug in
  seconds instead of a multi-hour sweep.
- **`bench.harness._fit_predict_crossover` ignored `target`/`nq`/`seed`**:
  the point filter that gathers each backend's measured `(n, p50)` pairs
  only matched on `backend`/`dim`/`k`/`metric`, so its log-log crossover fit
  could silently mix latency points measured at different recall targets or
  query configurations into one curve. Now filters on `target_recall`/`nq`/
  `seed` too, so the fit only ever compares apples to apples — one operating
  point. `cmd_bisect`'s use of the prediction was already safe either way
  (it only narrows the bisection bracket when the prediction falls strictly
  inside `[lo, hi]`, else falls back to the full range), so this changes the
  quality of the bracket seed, not the correctness of the final bisected
  crossover.

### Added
- **Router** (`ann_router.route`, `ann_router.auto_index`): selects a backend
  from measured `Criteria` and returns a justified, discussable
  `BackendChoice` (chosen backend + rationale + considered shortlist + config).
- **Pure policy** (`ann_router.policy`) with versioned thresholds
  (`POLICY_VERSION = 1.1.0`) encoding the suite's decision tree:
  exact → turbovec → FAISS → Qdrant/pgvector → Annoy → HNSW.
- **Common `ANNIndex` interface** (`build`/`add`/`add_with_ids`/`remove`/
  `search`/`save`/`load`) plus a `Capabilities` descriptor and the
  `NotSupported` / `BackendUnavailable` errors.
- **Seven backend adapters** with lazy/optional imports: `exact` (always
  available, numpy reference + ground truth), `turbovec`, `hnsw`, `faiss`,
  `annoy`, `qdrant`, `pgvector`. Qdrant and pgvector expose a
  metadata-filtering `search_filter`.
- **Five surfaces over one core**: library, argparse CLI (`ann-router`), click
  CLI (`ann-router-click`), FastAPI app (`ann_router.api`), MCP server
  (`ann_router.mcp_server`), and a `skills/ann-router` agent skill.
- **Tunable YAML config** (`policy.yaml`, `backends.yaml`, `hardware.yaml`) read
  by `ann_router.config`, overridable via `ANN_ROUTER_POLICY`.
- **Hardware probing** (`ann_router.detect`) classifying cpu / apple_silicon / gpu.
- **Test + eval suite**: decision-tree assertions, per-backend recall@k against
  the exact ground truth above versioned floors, save/load round-trips, and
  add/remove capability checks, with clean skips for uninstallable backends.

### Notes
- Built on the shipped brute-force → turbovec routing prototype from `roitelet`.
