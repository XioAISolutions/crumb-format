# Changelog

## v1.6.1 (unreleased)

- Keep development builds distinct from the October 1 tag. Publication is on hold.
- Support recovery of reviewed GitHub release files after an interrupted PyPI upload.
- Include both standalone validators in the installed package.

## v1.6.0

Originally intended as a development bump. GitHub created the release on October 1, 2026. The initial PyPI upload failed during the Trusted Publishing exchange.

## v1.5.0

Post-v1.4.0 mainline content, versioned so the trunk merge no longer answers to the v1.4.0 tag.

### Wavefield phase 2: a decoded, resumable latent stream (PR #63)

- Pretrained video-VAE latent path (LTX / Wan) with a decoded long-stream screen; `--vae-path` accepts pipeline repos/dirs as well as bare VAE dirs.
- Every artifact is identity-bound and fails closed: VAE weights/config/normalization fingerprints on shards, checkpoints and training resumes; the encode journal is keyed by canonical source path; manifests carry content digests; decode and eval receipts carry the code that produced them; run identity covers the Wan text encoder and LongLive's VAE sources.
- Resumable everywhere: encode resumes inside a long video; training resumes bind to the latent dataset; the stream rebuilds with its saved half-life bounds; index/shards/journals/configs are written atomically and a torn journal line is tolerated.
- Decode uses the decoder's measured receptive field rather than a one-latent overlap; holdouts count full segments; the rollout horizon comes from the longest held-out shard.
- The latent stream fits a 24 GB card (capped-size decoder probe, per-sample decode).
- Receipts, recorded as measured: LONG_HORIZON 8.4 verdict — clean write PROVE, constant memory PASS, write gate fails; the SEQ arm now defaults to `--clean-write`.
- The LongLive 2.0 minutes-long baseline runs on one RTX 4090 (`longlive_long.py`, `long_eval.py`, `run_longlive.sh`), re-checking identity and refusing stale outputs before any skip.

### Long-horizon co-tenancy (PRs #61, #62)

- Slice v2: VRAM pre-gate (ComfyUI `/free` + defer below 21 GiB) and OOM-rescue while the card is shared with another job; v2.1 defers while the ComfyUI queue is busy and never frees mid-job.
- Auto-batch OOM retry depth extended 4->9 at all three sites (batch / eval eb / rollout chunk-seeds).

### Research notes (PR #64)

- Field notes on how Seedance, Open-Sora 2.0, Kling 3.0 and Veo 3.1 build long video, and DEPTH_AGENDA — the build-beyond-the-industry plan (closed-loop minute-scale training, multi-timescale state, state-native features).

### CI

- The suite workflows fetch full history so the released-version tripwire can actually fire (PR #66).

## v1.4.0

Post-v1.3.0 mainline content, versioned so the trunk merge no longer answers to an existing tag.

### One trunk: engine + wave-lattice lines merged

- The standalone wave-lattice line (ported modules under `crumb_wavelm/`) and the engine line are merged into a single `main`; the `crumb-llm` name stays reserved for the analysis product.

### Long-horizon memory + correctness (PR #58)

- Per-channel half-life fade (opt-in): at 1,000 training steps the model recovers a 64-frame occlusion (recall 0.67 vs 0.12 at the default fade).
- `run_long_horizon.sh`: pre-registered pass/kill criteria and a resume-and-slice runner that respects the 5,400 s box cap.
- Fixes: no future-frame leakage in training under long memory; streaming/training match for hybrid arms; the fusion test now catches the divergence it previously missed.
- Benchmark honesty: the CPU attention comparison, re-measured fairly, is about 886x (the 417x figure was an un-warmed single-shot measurement).

## v1.3.0

Everything below shipped after `v1.2.0` was tagged. It is a separate version
because the tag already exists and carries different content — continuing to
call this 1.2.0 would mean two different trees answering to one version, which
is the drift the release checks exist to prevent. `scripts/release_check.py`
now fails when the working tree's version is already tagged at another commit.

### The handoff loop closes itself

- **`crumb resume`** injects the last session's handoff at `SessionStart`, the
  other half of `crumb capture`. Previously the README's next step was "paste
  it into whatever you open next", and the step people forget is the one that
  decides whether a tool gets used twice. It injects on a fresh `startup` only
  — never on `clear`, which is the user asking for a clean slate, and never on
  `compact`, which fires mid-session when the newest crumb belongs to a
  *different* session. Injects at most once per session even when the hook is
  registered twice (plugin *and* `install.sh`).
- **A SessionStart hook's stdout is model context**, so every diagnostic goes
  to stderr; the tests assert each skip path leaves stdout byte-for-byte empty.

### Crumbs carry their own numbers

- **`measured=`** records what the compression cost, in the artifact:
  `measured=3705->565 tokens, 84.8% saved, 30.5% retention, tiktoken:o200k_base`.
  Written to a fixed point, so `crumb measure` on the finished file reproduces
  the header exactly. Excluded from fact matching, because retention is a
  substring test over digit-heavy patterns and a receipt reading `->3502` would
  otherwise make a source `502` count as retained.
- **`captured=`** records when the handoff was made. A crumb's mtime is not its
  age: `git checkout` stamps every file with the checkout time, so a handoff
  committed months ago arrived on a fresh clone looking newly written, and the
  staleness gate was blind to exactly the crumbs most likely to be stale.
- Both headers are optional and ignorable, so the wire format stays at **v1.4**.

### Distribution that does not depend on PyPI

- **A Claude Code plugin** (`.claude-plugin/`). Plugins install from GitHub, so
  this channel would have delivered a working CRUMB throughout the four months
  PyPI served a stale wheel. `/plugin marketplace add XioAISolutions/crumb-format`
  then `/plugin install crumb-format` wires up both hooks, the MCP tools and the
  slash commands. The CLI is stdlib-only and runs from the plugin checkout, and
  a test fails if that ever stops being true.
- **The release became reachable.** Tag pushes are rejected from this org's
  automation and the Actions dispatch API answers 403 for the same identity, so
  a merge to `main` carrying an untagged version now releases itself; a `gate`
  job stops the run when the tag already exists. The PyPI trusted-publisher
  prerequisite — undocumented, and the reason the first attempt failed — is now
  in `docs/RELEASING.md`.

### Measuring other tools, not just other strategies

- **`benchmarks/external/`** takes real output from competing tools, measured
  through the same code as every built-in row and carrying no `-style` suffix.
  Cases nobody has supplied print as `—` rather than being skipped, so the
  table cannot imply coverage it does not have.

### Known limitation

- The plugin's hooks invoke `python3`, which on native Windows is usually
  `python` or `py -3`. No Windows machine was available to verify a fallback,
  so the gap is documented in `.claude-plugin/README.md` rather than papered
  over with an untested launcher.

## v1.2.0

### Phase 6 — stop publishing invented numbers

- **`crumb bench` no longer emits a score or a grade.** It reduced a crumb to a
  number out of 100 built from axes it invented for itself — keyword density
  and "conciseness" — plus a compression ratio measured against a squeezed copy
  of the same file. That ratio was misleading in the expensive direction: it
  graded the transcript handoff at **"74/100, 1.3x"** when the same crumb
  measures **9.0x** against the conversation it was actually compressed from. A
  self-comparison cannot report what compression cost, because it never sees
  the source. The command now prints structure, a token count from a named
  tokenizer, required-section completeness, and clearly-labelled redundancy
  headroom, and points at `crumb measure`. It emits a deprecation notice on
  stderr.
- **The PR comment reports facts instead of judgements.** `bench-pr.yml`
  published that Score/Grade/Compression table on every pull request. It now
  lists file, kind, wire version, token count, and validity — and names the
  tokenizer. Rejected files say *why* they were rejected rather than showing
  `N/A`. Deliberately-invalid fixtures are excluded so they don't read as
  failures.

**The reference implementation was committing files its own validator rejects.**
`auto-crumb-pr.yml` generated `.crumb/latest.crumb` on every pull request using
YAML front matter — `--- task: ...`, a `source:` line, a closing `---` — with no
`BEGIN CRUMB`, no `v=`, no `kind=`, and no `END CRUMB`. Nothing validated it, so
an invalid file sat in the repository and was regenerated on every PR. The
generator now emits v1.4 (carrying PR metadata as namespaced `x-github.*`
headers per SPEC §3.3), the workflow validates before committing, and
`tests/test_repo_crumbs_valid.py` asserts every `.crumb` in the repository
parses — with the deliberately-invalid fixtures enumerated explicitly, and
separately asserted to still be invalid so the exclusion list cannot hide a
regression.

**Two copy-paste templates were running as live workflows.**
`.github/workflows/bench-template.yml` and `auto-crumb-template.yml` are
documents meant to be copied into *other* repositories, but sitting in
`.github/workflows/` meant GitHub executed them here too. The effects were
visible on every pull request: two identical bench comments (the template's
copy called `bench-pr.yml@main`, so it always ran main's logic rather than the
version under review), and two workflows writing the same
`.crumb/latest.crumb` — both emitting the invalid YAML front matter. Both are
now in `docs/integrations/`, and the auto-crumb template's generator is fixed
and gains the same pre-commit validation, so nobody copies a workflow that
produces files the validator rejects.

1.2.0 was never published — PyPI still serves 0.2.0 — so the parser extraction
lands in the same release rather than a later one. This matters for the
dependency contract: CrumbContext and CrumbLLM both require
`crumb-format>=1.2.0` for `crumb_core`, and a 1.2.0 without it would satisfy
that constraint while failing on import.

### Phase 5 — one parser, one spec version

CRUMB called itself a standard while carrying three independent parsers across
three repositories, with no shared code and no test comparing them:
`crumb-format` emitted `v=1.4`, `CrumbContext` hand-wrote `v=1.3` as a string
literal, `CrumbLLM` forked a 334-line copy of the validation logic and ran a CI
job asserting it could *not* import `crumb-format`, and `CrumbLLM`'s EJA
schemas required `crumb_version: "1.5"` — a version no spec defines. Nothing
detected the drift, because nothing compared them.

- **`crumb_core`** is now the single normative parser: `parse_crumb`,
  `render_crumb`, the additive v1.2/v1.3 validators, and the shared constants
  and regexes. Stdlib-only and dependency-free, so a consumer can depend on the
  format without inheriting the ~46-command CLI, the MCP servers, or a PyTorch
  language model. `cli.crumb` re-exports every name, so existing
  `from cli.crumb import parse_crumb` callers are unaffected — 757 tests passed
  unchanged across the extraction.
- **`WIRE_VERSION`** is exported so emitters stop hardcoding a version string.
  Hardcoding is exactly how CrumbContext came to emit v1.3 against a v1.4 spec.
- **`conformance/`** — 31 executable cases (12 accept, 19 reject) with a
  machine-readable `manifest.json`, each citing the SPEC section it derives
  from. Only the accept/reject decision is normative; rejection messages stay
  free. Covers structure, the version and kind whitelists, additive
  forward-compatibility, required and empty sections, fold pairs, refs and
  content-ref digests, and deltas — plus a `render(parse(x))` round-trip check.

**The suite found a real interop bug the first time both implementations ran
the same cases.** `validators/validate.js` accepted a malformed `sha256:`
content ref, and accepted a `kind=delta` crumb with no `base` header — a delta
that cannot be applied to anything. The reference parser rejects both. The JS
validator now enforces both rules, and both are permanent cases.

**First PyPI release since 0.2.0 (April 2026).** Everything between 0.3.0 and
1.1.0 shipped to the repository but never to the index, so this release carries
four months of accumulated work to anyone installing from PyPI.

### Phase 4 — release pipeline repair

The publish path was broken in three compounding ways, all fixed here.

- **`publish-pypi.yml` is now tag-triggered.** It previously fired on
  `release: published`, which required a hand-created GitHub Release. Between
  the workflow landing (2026-05-28) and 2026-08-12 nobody created one, so it
  never ran a single time. Pushing `vX.Y.Z` is now sufficient, and the workflow
  creates the GitHub Release itself.
- **Publishing uses Trusted Publishing** (OIDC) instead of a `PYPI_API_TOKEN`
  secret. The old workflow declared `id-token: write` and then passed an API
  token anyway; if the secret was unset the publish step simply failed.
- **The release now has to run its own documentation.** Before publishing, the
  built wheel is installed into a clean venv outside the source tree and the
  README quickstart is executed against it — `crumb doctor`, `from-messages`,
  `validate`, `measure`. A wheel that cannot run its own README cannot ship.
- **`scripts/release_check.py`** enforces three invariants, and runs on every
  PR via `tests.yml` rather than only at release time:
  1. `pyproject.toml`, `cli.crumb.CLI_VERSION`, the `CHANGELOG.md` heading and
     the git tag all agree.
  2. Every `crumb <subcommand>` shown in a code block in README, QUICKSTART,
     SPEC, PROTOCOL or PACKS is a subcommand the CLI actually registers.
  3. The publish workflow is still tag-triggered.
- **`verify-pypi.yml`** reinstalls from the public index on 3.10/3.11/3.12
  after a release and re-runs the quickstart, and separately runs a weekly
  `detect-drift` job comparing the published version against the working tree.
  That job is what turns a silently stale index into a red build.

**Documentation drift caught by the new check on its first run** — three
commands were documented but had been folded into `crumb optimize` and no
longer existed:
- `crumb compress` in `README.md` and `docs/QUICKSTART.md` → `crumb optimize --mode signal`
- `crumb squeeze` in `SPEC.md` → `crumb optimize --mode budget`

Also corrected: `README.md` linked `crumb_llm/`, renamed to `crumb_wavelm/` in
`8c38846`; the test count claim (291 → 757); and `TRANSPORTS.md` listed
CrumbBeam as an `experimental` optical transport when the repository contains
no implementation — now marked `specified, unimplemented`.

`docs/RELEASING.md` previously listed the tag push as **"(Optional)"**, noting
that tag pushes "have historically 403'd" and naming the merge commit the
"canonical release marker." Nothing downstream reads merge commits. The tag is
now documented as the release mechanism.

### Phase 3 — real conversation ingest + honest measurement

No wire-format change. Two commands that close the gap between what CRUMB
claims (compress and hand off conversation context) and what it could
previously demonstrate.

- **`crumb from-messages`** — reads the shapes conversations are actually
  stored in, rather than the ad-hoc `User:` / `AI:` text `from-chat`
  expects:
  - OpenAI Chat Completions — `{"messages": [...]}`, a bare array, or a
    response envelope with `choices`. `tool_calls` and `role=tool` turns
    are understood.
  - Anthropic Messages API — content-block arrays with `text`,
    `tool_use`, `tool_result`, and `thinking`.
  - ChatGPT data export — `conversations.json`, the mapping-tree form,
    replayed in creation order.
  - Claude.ai data export — `chat_messages` arrays.
  - JSONL of any of the above.

  Output is a v1.4 `kind=task` handoff: derived goal, decisions reached,
  files and tools touched, constraints stated along the way, and open
  threads as `[handoff]` items. `thinking` blocks are dropped — the most
  expensive and least reusable part of a transcript. Extraction is
  deterministic and model-free, so the same transcript always yields the
  same crumb and the output can be diffed in CI.

- **`crumb measure`** — compares a crumb against the source it was
  compressed from and reports two numbers:
  - **Token savings**, counted with `tiktoken` when available and with an
    explicitly labelled `chars/4` heuristic when not. The report always
    names which one produced the number; a ratio computed from
    `len(text) // 4` is presented as approximate, never as a measurement.
  - **Fact retention**, the share of load-bearing tokens (paths, URLs,
    identifiers, error codes, numbers with units, quoted strings) that
    survive into the compressed form — broken down by category so you can
    see *what kind* of information the packer drops. Documented as a
    lexical proxy for fidelity, not a task-success measure.

  `--json` emits a machine-readable report; `--min-saved` and
  `--min-retention` turn it into a CI gate that exits non-zero.

  Install exact counting with `pip install crumb-format[measure]`.

- **Sentence splitting no longer truncates dotted identifiers.** The
  extractors split on `[.!?]` followed by whitespace *and* a capitalised
  opener, so `tests/checkout_refresh.spec.ts` and `v1.4` stay intact —
  previously a naive split cut exactly the filenames a handoff needs most.

- **`tests/test_transcripts.py`** (23 cases) and **`tests/test_measure.py`**
  (14 cases). Every provider shape is asserted to yield identical extracted
  signal; the tokenizer tests stub `tiktoken` both ways so they pass with or
  without it installed.

### Phase 2 — trust + capability

No wire-format change. Phase 2 of the post-1.0 roadmap (trust track).

- **JSON Schema for v=1.4** at `schemas/crumb-v1.4.schema.json`. Describes
  the parsed form of a CRUMB document (the dict shape `parse_crumb`
  returns). Per-kind required sections are enforced, including the
  fold-pair-satisfies-required rule (SPEC §10.3): for each required
  section, either the bare section or its `fold:NAME/summary` +
  `fold:NAME/full` pair satisfies the requirement. Pinned to JSON
  Schema draft 2020-12. Useful for IDE completion, downstream tools,
  and language ports that don't want to re-implement the spec.
- **`tests/test_e2e_roundtrip.py`** — 27 cases. For every kind,
  `crumb new → file → validate (Python) → validate (Node) → inspect`
  round-trips cleanly. Covers the version whitelist (v=1.1..1.4 accept,
  v=1.5+ reject), parse → render → parse stability, and the
  `crumb context` output (must be v=1.4 and include `[handoff]`).
  Catches the class of regression that the v0.7 audit caught after the
  fact.
- **`tests/test_json_schema.py`** — 23 cases. Schema metaschema check,
  every example crumb validates, and 5 negative cases (unknown kind,
  unsupported version, missing required section, missing source,
  agent missing id) confirm the schema rejects bad input.
- **`crumb context` glow-up.** Now emits `v=1.4` (was v=1.1) and
  includes a `[handoff]` block with a concrete `next:` action — first
  open todo if any are present, otherwise the goal as an action line.
  Receivers no longer have to pick from goal/context to decide what to
  do first.

750 passing total (was 673 at v1.1.0 cycle; +77).

## v1.1.0

First post-1.0 minor. No wire-format change — format stays at v=1.4.
Semver-minor since it adds a shipping integration (Cursor) and three
new top-level CLI commands (`hello`, `doctor`, plus friendlier
argparse errors). Two themes: **adoption** (Cursor + dry-run installers
+ stale-doc cleanup) and **first-touch UX** (`crumb hello`, `crumb doctor`).

CLI_VERSION → 1.1.0. pyproject.toml version → 1.1.0.

**673 tests passing** (was 614 at v1.0.0).

### Cursor integration + dry-run + stale-doc sweep

No wire-format change. Phase 1 of the post-1.0 roadmap (adoption track).

- **Cursor integration** at `integrations/cursor/`. Installer mirrors the
  Claude Code shape: registers the global MCP server in `~/.cursor/mcp.json`,
  optionally drops three rule files (`crumb-export.mdc`, `crumb-import.mdc`,
  `crumb-it.mdc`) into the current project's `.cursor/rules/`. Idempotent,
  marker-tracked uninstall, supports `bash <(curl ...)` direct install.
  Doubles the IDE coverage (Claude Code + Cursor today; Aider/OpenCode
  briefs remain).
- **`install.sh --dry-run`** flag on both `claude-code/` and `cursor/`
  installers. Shows every action — directory creation, file write, MCP
  merge, prompt — without touching the filesystem. Useful for previewing
  changes in CI or auditing what the installer wants to do.
- **Stale design-doc sweep.** `docs/v1.2-ref-resolution.md`,
  `docs/v1.2-fold-heuristic.md`, `docs/v1.3-DRAFT.md`,
  `docs/v1.4-scoping.md`, and the three `docs/v1.4/*.md` candidate docs
  now carry "Status: shipped in v=1.X (see SPEC.md §X)" headers. The
  drafts produced shipping spec, so they're now historical record. No
  more `TODO(author)` markers anywhere under `docs/`.
- **README "Native integrations" section** added. Top-of-funnel install
  one-liners for both Claude Code and Cursor, alongside the existing
  no-install AI-prompt path.
- **`docs/integrations/cursor.md`** updated from "Plan only" to "shipping"
  with a one-line install pointer.
- **21 new tests** in `tests/test_integrations_smoke.py`: per-integration
  installer syntax, --help / --dry-run / unknown-arg behavior, MCP template
  JSON validity after substitution, frontmatter checks on Cursor rules
  and Claude Code slash commands, uninstaller marker-check assertion.
  673 passing total (was 652).

### User-friendly surface

No wire-format change. Three additions aimed at first-touch friction:

- **`crumb hello`** — 30-second walkthrough. Prints a working sample
  task crumb, validates it, copies it to the clipboard if a clipboard
  tool is available, then lists three concrete next steps. Lands a
  brand-new install at "I have a working crumb in my clipboard"
  without any flags. `--no-clipboard` skips the copy.
- **`crumb doctor`** — install diagnostic. Reports Python version,
  validator presence (Python and Node), clipboard tool availability,
  Palace state in the current dir, Claude Code integration status, and
  MCP server registration. Always exits 0; warnings are advisory so it
  can run in CI without flaking.
- **Friendlier argparse errors.** Missing required arguments and
  invalid choices now append a one-line pointer to
  `crumb <cmd> --help` and `crumb hello`. Implementation is a single
  `_FriendlyArgumentParser` subclass propagated to all subparsers via
  `parser_class=`; subcommand wiring is unchanged.

Help text on the top-level `--help` now leads with `hello` and
`doctor` so a new user sees the walkthrough as the obvious first step.

## v1.0.0

### v1.4 wire format normative + 1.0 release marker

The wire format is now stable. v=1.4 lands normatively, the SPEC is
labeled "Stable" rather than "Draft", and the project moves to its
first 1.0 release.

**Wire-format additions** (all backward-compatible per SPEC §8 — a
v1.3 parser accepts a v1.4 file by ignoring unknown semantics):

- **§11.4 — `[handoff] deadline=` ISO-8601 normative.** Two accepted
  forms: date-only `YYYY-MM-DD` (receiver-local) or datetime
  `YYYY-MM-DDTHH:MM:SS<tz>` with required `Z` or `±HH:MM` suffix.
  Other ISO-8601 variants explicitly NOT permitted (no fractional
  seconds, no second-precision offsets, no missing seconds).
  Validator emits WARN on malformed values, never raises.
- **§21.1.1 — typed `[checks]` thresholds.** Four annotations
  reserved with normative semantics: `value=`, `threshold=`, `op=`
  (default `>=`), `unit=`. When all of value/threshold/op are
  present, status MUST agree with the comparison (`pass` for true,
  `fail` for false). `warn`/`skip`/`pending` opt out.
- **§21.1.2 — canonical failure-mode names.** Ten closed-list names
  (`hallucinated_tool_call`, `refusal_loop`, `tool_error_unhandled`,
  `semantic_drift`, `token_budget_exceeded`, `invalid_handoff_target`,
  `circular_reference`, `truncated_output`, `prompt_injection_suspected`,
  `unauthorized_tool_call`) are normative-by-convention. Validators
  continue to accept any name; receivers SHOULD recognize these.

**Validators**

- `validators/validate.py` and `validators/validate.js` both add
  `"1.4"` to `SUPPORTED_VERSIONS`. v=1.5+ continues to reject
  (whitelist enforced; sanity test added).
- `cli/crumb.py` matches.

**Templates**

- `crumb new <kind>` defaults to emitting `v=1.4` for all 6 kinds.
- v=1.1, v=1.2, v=1.3 continue to validate on the parser side.

**Examples**

- `examples/v14-release-gate.crumb` — worked example combining
  normative deadlines, typed checks, and canonical failure-mode
  names. Validates clean against both validators.

**Tests**

- New `tests/test_v14_normative.py` (20 cases): version acceptance
  whitelist, template emission, SPEC.md amendments cross-checked
  against the runtime canonical-names list, Node validator parity.
- 637 tests passing total (was 614 at v0.11.0).

**1.0 commitment**

Post-1.0, the wire-format spec is treated as stable. Future
additions must be backward-compatible (additive headers and
sections only, per §8) or wait for a v2.0. CLI surface continues
to evolve under semver minor bumps.

CLI_VERSION → 1.0.0. pyproject.toml version → 1.0.0.

## v0.11.0

### Simplification + neutral naming

No wire-format change. This release removes accumulated complexity
and external-product affiliations from the user-facing CLI.

**Removed: 9 deprecated aliases.** The v0.7 deprecations are gone:
`compress`, `compact`, `squeeze`, `share`, `dashboard`, `todo-add`,
`todo-done`, `todo-list`, `todo-dream`. Their replacements have been
shipping for 4 releases:
- `compress` / `compact` / `squeeze` → `crumb optimize --mode {signal,minimal,budget}`
- `share` → `crumb handoff` (clipboard) or paste directly
- `dashboard` → `crumb audit export --format html`
- `todo-*` → `crumb todo {add,done,list,dream}`

**Renamed: `cli/mempalace_bridge.py` → `cli/memory_bridge.py`** to
match the actual scope (a memory-bridge framework with adapter
registry; MemPalace is just one adapter). `cli/mempalace_bridge.py`
remains as a one-line compat shim that re-exports from the new
location; remove in v0.12.

**Demoted: `crumb from-halo` is now a hidden alias of `crumb from-otel`.**
HALO traces are standard OTEL JSONL — `from-otel` is the canonical
name. `from-halo` still works but is hidden from `--help` and the
grouped command index. The bridge code is unchanged; only the surface
naming is now neutral.

**Two-tier `--help`.** Default `crumb --help` now shows only the
five core commands a new user reaches for (`new`, `validate`,
`handoff`, `receive`, `lint`) plus a pointer to `--help-all`. The
full grouped command index (~40 commands) moved behind
`crumb --help-all`. Surface-area complexity is opt-in.

**README rewrite.** Front-loads "Add crumb it to your AI" as Step 1
(no install required) and "Try it" as Step 2 (paste-only). The CLI
install moves to "Optional — install the CLI for power tooling"
much further down. Tagline becomes "The copy-paste AI handoff
format. No install required." Stale v0.6.0 release banner removed.

**Tests.** 604 passing. Updated `TestRemovedAliases` to confirm the
deprecated names now reject as unknown subcommands (exit 2).
Updated `TestGroupedHelp` to assert the new core-vs-all tier split.

CLI_VERSION → 0.11.0.

## v0.10.0

### HALO/OTEL bridge, v1.4 surface completion, release fix-ups

No wire-format change. No new dependencies. Format stays at v=1.3.

**HALO/OTEL bridge** (landed via #25)

- `cli/halo_bridge.py` — permissive OTEL JSONL parser. Handles flat-dict
  and OTLP attribute shapes, snake_case/camelCase keys, OTLP enum status
  codes (numeric + string), out-of-range timestamps, scalar status
  payloads, scalar `events` values, missing fields, and 4 envelope
  shapes (`resourceSpans` / `scopeSpans` / legacy
  `instrumentationLibrarySpans` / bare `spans` batches). Skips
  non-span objects (debug logs) via a `_looks_like_span` gate. 20
  Codex-caught defects, every one a real corner case from real OTEL
  exporters.
- `crumb from-halo <file>` and `crumb from-otel <file>` — same
  parser, two entry points. Listed under Create in grouped `--help`.
- `examples/halo-trace-to-log.crumb` — worked example.
- `docs/integrations/halo.md` — pipeline pattern doc.
- `docs/v1.4/agent-failure-modes.md` — 10 canonical `[checks]`
  names for common agent failure modes.

**v1.4 surface completion**

- `cli/failure_modes.py` + `crumb lint --check-failure-modes` —
  wires the canonical vocabulary into runtime. Emits INFO findings
  for canonical names; suggests canonical replacements for ad-hoc
  names via a 21+ pattern heuristic table.
- `validators/validate.js` — JS deadline parser mirrors
  `cli/deadlines.py`. Same form-first dispatch, same calendar
  round-trip via `Date.UTC`, same explicit `Z`/`±HH:MM` regex.
  Exported alongside `parseCrumb`.

**Release fix-ups**

- Deprecation calendar bumped v0.9 → v0.10. The v0.7 deprecations
  (compress, compact, squeeze, share, dashboard, todo-add/-done/
  -list/-dream) now scheduled for removal in v0.10. All shims still
  function with `[deprecated]` stderr hints.
- README "Try it right now" example modernized v=1.1 → v=1.3 with
  a back-compat note that all three versions validate.
- `crumb delta` same-file is now exit 0 with `Note:` instead of
  exit 1 with `Error:`. No-op is not a failure for CI scripts
  diffing for change detection.

**Tests.** 595 passing (was 500 at v0.9.0). New: 40 halo_bridge,
33 failure_modes, 16 JS deadline harness, 1 delta-no-op. All four
new modules ship in the wheel.

CLI_VERSION → 0.10.0.

## v0.9.0

### v1.4 deadlines — first implementation behind opt-in flag

No wire-format change. Format stays at v=1.3. This release implements
the v0.8.x deadlines design doc (`docs/v1.4/handoff-deadlines.md`) and
lets adopters opt in via a new lint flag before v1.4 lands normatively.

**`cli/deadlines.py`** — strict ISO-8601 parser for `[handoff] deadline=`
annotations. Two accepted forms:
- Date-only `YYYY-MM-DD` (receiver-local).
- Datetime `YYYY-MM-DDTHH:MM:SS` with required `Z` or `±HH:MM` suffix.

Anything else raises `DeadlineParseError`. Public surface:
`parse_deadline`, `is_overdue`, `check_deadline_lines`.

**`crumb lint --check-deadlines`** — new opt-in flag. Walks `[handoff]`
lines; emits `WARN malformed_deadline` for non-ISO-8601 values and
`WARN overdue_deadline` for past-due deadlines. Off by default.
`--strict` promotes to exit 1 (matching the existing strict-warning
convention; exit 2 stays reserved for parse failures, per the v0.7.0
unification).

**Backward compat.** Free-form `deadline=` values continue to validate.
Receivers that don't pass `--check-deadlines` see no behavior change.

**Tests.** 28 new cases in `tests/test_deadlines.py`. Each Codex-found
defect from PR #23's review (10 across 6 rounds) plus PR #24's review
(naive-`now` comparison crash) maps to a dedicated test. 500 tests
passing (was 472).

**Out of scope.** JS validator mirror, SPEC.md amendment, wire-format
bump. v1.4 is still scoping; ship a Python-side reference impl now
and mirror to JS in a follow-up.

## v0.8.0

### Guardrails bridge, MCP v1.3 surface, CI bench fix

No wire-format changes. v0.8.0 makes a normative SPEC SHOULD actually
work, exposes the v1.3 surface through MCP, and fixes the CI workflows
that were silently producing N/A bench scores for newer crumbs.

**`[guardrails]` → AgentAuth bridge (SPEC §21.2 implemented)**

Was aspirational in v0.6.0 ("AgentAuth-aware runtimes SHOULD translate"),
now there is code:

- `cli/guardrails.py` — `parse_guardrail_line`, `translate_guardrails`,
  `apply_guardrails_to_policy`. Dry-run by default.
- `crumb guardrails <file>` — preview the translation. `--apply --agent-name <name>`
  actually sets policy via `agentauth.ToolPolicy`.
- 11 new tests in `tests/test_guardrails.py` covering parsing, bucketing,
  dry-run, real application, and no-op paths.

Smoke against `examples/v13-guardrails.crumb`:
```
[DRY-RUN] agent_name=unknown-agent
  deny:      shell-exec
  require:   tests
  approval:  merge by human
  scope:     files=5
```

Listed under Governance in `crumb --help`.

**MCP surface exposes v1.3**

`mcp/server.py`:
- `crumb_new` accepts `kind=agent` plus `agent_id` / `identity` / `rules` / `knowledge`.
- `crumb_lint` accepts `check_refs`.
- New tools: `crumb_resolve`, `crumb_guardrails`.
- Tool count went from 22 → 24.

**CI workflow fixes**

- `bench-pr.yml`, `auto-crumb-pr.yml`, `auto-crumb-template.yml` all installed
  via `pip install crumb-format`, which pinned to the last PyPI release.
  Result: `crumb bench` returned `N/A` for every crumb using features newer
  than that release (v=1.2, v=1.3, kind=agent, kind=delta). All three
  workflows now install from the local checkout when running inside the
  `crumb-format` repo (detected via `pyproject.toml` name check), and from
  PyPI when called from another repo. External callers keep working.
- `auto-crumb-template.yml` was triggering on `[opened, synchronize]`,
  which made every push to a PR auto-commit a new crumb (which was itself
  a push that triggered another commit). Trigger scoped to `[opened, reopened]`.

**v1.4 scoping doc**

`docs/v1.4-scoping.md` is a non-normative parking lot for next-bump
candidates: `kind=review`, typed `[checks]` thresholds, `kind=receipt`,
`[handoff] until=` deadlines normative. Explicitly scoping-only — nothing
committed.

**Tests**

466 passing (was 455). Adds 11 guardrails tests. All pre-v0.8 deprecation
shims still honored — `compress`, `compact`, `squeeze`, `share`,
`dashboard`, `todo-add`/`-done`/`-list`/`-dream` continue to function with
their `[deprecated]` stderr hint. Removal still scheduled for the release
after v0.8 (i.e. v0.9), since v0.7 was the announce release and v0.8 is
the second release of the deprecation window.

## v0.7.0

### Usability and simplicity pass

No wire-format changes. This release is about reducing surface friction and
fixing places where the repo contradicted its own docs.

**Dissonance fixes**

- `crumb new <kind>` templates now emit `v=1.3` for every kind (was `v=1.1`
  for everything except `agent`). README documented v1.3 features the default
  emitter wouldn't produce.
- Unknown-kind errors now enumerate valid kinds. `unknown kind: 'frogpile'`
  → `unknown kind: 'frogpile'. valid: agent, delta, log, map, mem, task, todo, wake`.
- AgentAuth's `.crumb-auth/` storage now prints a one-time stderr notice on
  first creation so users aren't surprised by a new directory tree appearing
  silently. Suppress with `CRUMB_QUIET=1`.
- `crumb validate` exit code on parse error is now `2` (was `1`), matching
  `crumb lint` and pytest convention. Scripts pinned to exit `1` need updating.
- Missing-section error simplified: `missing required section for kind=task: [goal]`
  (no fold-syntax tail). Run `crumb validate --hint <file>` to see the fold
  alternative when relevant.
- `crumb handoff` now exits `1` and warns explicitly when every clipboard
  tool fails (pbcopy / xclip / xsel / clip.exe), rather than printing the
  crumb to stderr and silently exiting `0`.
- `crumb optimize --mode budget` failure suggests recovery (`--metalk-max-level`,
  `--seen`, raise budget) instead of just "cannot squeeze".

**Surface simplification**

- New `crumb todo {add,done,list,dream}` nested form (mirrors `palace`,
  `passport`, etc.). Old `todo-add` / `todo-done` / `todo-list` / `todo-dream`
  remain as deprecated aliases for one release; they print a `[deprecated]`
  hint to stderr and call through to the new handler.
- New `crumb optimize --mode {minimal,signal,budget}` replaces the three
  separate `compact` / `compress` / `squeeze` commands. Old commands are
  deprecated aliases for one release.
- `crumb share` and `crumb dashboard` are now deprecated (removal scheduled
  for v0.8). Replacements: `crumb handoff` (clipboard) and
  `crumb audit export --format html` respectively.
- `crumb --help` now opens with a grouped command index (Create, Inspect,
  Edit, Optimize, Handoff, Memory, Format, Governance, Todo, Other) instead
  of an alphabetical dump.

**Onboarding**

- README front-loads the "Add 'crumb it' to your AI" prompt above the v1.2
  / v1.3 spec deep-dives so users adopting via AI custom instructions see
  the most relevant content first.
- README's "Configuration" subsection documents `CRUMB_HOME`, `CRUMB_STORE`,
  `CRUMB_SEEN_FILE`, and `CRUMB_QUIET`.
- `docs/QUICKSTART.md` adds a "0. (Optional) One-time setup" block calling
  out `crumb palace init` for the Palace / Wake / Receive flows.
- `examples/v13-script.crumb` replaced. The original Weave-DSL example was
  abstract; the new one carries a literal shell verification command
  (`pytest tests/test_auth.py -q`) that a receiver can run to reproduce the
  sender's checks.

**Tests**

- New `tests/test_usability.py` with 21 cases covering template versions,
  deprecation aliases, optimize modes, exit codes, unknown-kind enumeration,
  AgentAuth notice, and grouped-help rendering.
- 455 tests passing (was 445).

**Deprecations (removal scheduled for v0.9 — see v0.8.0 note above)**

`compress`, `compact`, `squeeze`, `share`, `dashboard`, `todo-add`,
`todo-done`, `todo-list`, `todo-dream`. All print `[deprecated]` hints and
continue to function.

## v0.6.0

### v1.3 wire format

First release to bump the wire format from `v=1.2` to `v=1.3`. All additions are optional and purely additive. A v1.2 parser accepts a v1.3 file by ignoring unknown headers and sections (per SPEC §8); a v1.3 parser accepts `v ∈ {1.1, 1.2, 1.3}`.

**Closed v1.2 open questions**

- **Ref resolution (§1)** — normative order: bare id → local dir, `sha256:` → content store, URL (opt-in), registry (opt-in). Default depth limit 5 with visited-set cycle handling. New module `cli/ref_resolver.py`.
- **Fold heuristic (§2)** — size-greedy with summary floor. Writer override via new optional `fold_priority=` header. New helper `squeeze.select_folds_size_greedy()`.

**New primitives**

- **`kind=agent`** — reusable agent personas. Required `[identity]`; optional `[rules]`, `[knowledge]`, `[capabilities]`, `[guardrails]`.
- **`[handoff]` dependencies** — optional `id=<token>` and `after=<id>[,...]` on handoff lines for non-linear graphs. Cycle detection and unknown-dep rejection in the parser.
- **`[workflow]` section** — numbered steps with `status=`, `owner=`, `depends_on=`. Same cycle detection as `[handoff]`.
- **`[checks]` section** — verification results in `name :: status` form with trailing `key=value` annotations.
- **`[guardrails]` section** — structured enforcement hints (`type=`, `deny=`, `require=`, `who=`, `action=`) for downstream runtimes. Parsers do not enforce.
- **`[capabilities]` section** — handoff-time self-description (`can=`, `cannot=`, `prefers=`).
- **`[script]` section** — executable-intent carrier with required `@type:` first line. Parsers do not execute.
- **`[invariants]` on `kind=task`** — previously map-only; now allowed on task crumbs too.
- **Structured `[constraints]` lines** — optional `deny=`, `require=`, `prefer=`, `why=` keys alongside prose bullets. Unknown keys do not invalidate a line.

**Parser & validator**

- `cli/crumb.py`, `validators/validate.py`, `validators/validate.js` accept `v=1.3` and `kind=agent`, validate handoff/workflow dependency graphs, cycle-check both, and enforce `@type:` on `[script]`.
- `CLI_VERSION` bumped to `0.6.0`.

**Examples & tests**

- `examples/v13-agent.crumb`, `v13-handoff-deps.crumb`, `v13-checks.crumb`, `v13-guardrails.crumb`, `v13-workflow.crumb`, `v13-script.crumb`, `v13-fold-priority.crumb`.
- `tests/test_v13.py` — 35 new cases covering kind=agent, handoff deps, workflow, fold_priority, checks, script, ref resolver, size-greedy folds.

**Validator mirror fix**

- The Node validator (`validators/validate.js`) was missing `kind=delta` support from v0.5.0; now mirrors the Python validator's REQUIRED_SECTIONS entry.

## v0.5.0

### Efficiency layers (SPEC §§13-16)

Four additive layers that let a sender fit more signal into a fixed token budget without changing v1.2 compatibility. Inspired by the KV-cache-quantization playbook: compose decomposition, sparse references, delta encoding, and dictionary compression to push the token/information ratio down.

- **Content-addressed refs** — `refs=sha256:<hex>` entries identify a CRUMB by a stable digest computed over its canonical form (volatile `id`, `dream_pass`, `dream_sessions`, and `refs` headers excluded). A receiver's "seen set" (`$CRUMB_SEEN_FILE`, default `~/.crumb/seen`) lets the sender elide content the receiver already holds.
- **Priority annotations** — `@priority: 1..10` on a section body tells a budget-aware consumer which optional sections to drop first. Required sections are always priority 10.
- **Delta crumbs** — `kind=delta`, `base=sha256:...`, `target=sha256:...` carries only the `+` / `-` / `~` operations needed to reconstruct the target. Headers diffs travel in a pseudo-section `@headers`. Apply is verify-by-default: the reconstructed digest is checked against `target=`.
- **Budget-aware packing** — a prescriptive ordering that composes the above: elide seen refs → drop `[fold:X/full]` → drop lowest-priority optional sections → escalate MeTalk (1 → 2 → 3) → fail loudly if required content still won't fit.

### New CLI commands

- `crumb squeeze FILE --budget N` — apply the budget-aware packing order end to end. `--seen`, `--seen-hash`, `--no-seen`, `--metalk-max-level`, `--dry-run` for report-only.
- `crumb hash FILE [--short N]` — print a CRUMB's `sha256:<hex>` content digest.
- `crumb seen {add,remove,list,check,clear}` — manage the receiver-side seen set.
- `crumb delta BASE TARGET` — compute a `kind=delta` crumb.
- `crumb apply BASE DELTA` — reconstruct a target from its base + delta (verify by default).

### Parser & examples

- `cli/crumb.py` now recognises `kind=delta`, validates `@priority:` integer values and `refs=sha256:...` digest format, and parses `[changes]` entries with the `+` / `-` / `~` prefix grammar.
- New examples: `examples/v12-priority.crumb`, `examples/v12-content-ref.crumb`, `examples/v12-delta.crumb`.
- Tests: `tests/test_squeeze.py` covers all four layers (30 new cases).

All additions are v1.2-compatible. A v1.2 consumer that ignores §§13–16 is still a compliant consumer.

## v0.4.0

First release to bump the wire format itself from `v=1.1` to `v=1.2`. All four additions are optional, purely additive, and a v1.1 parser accepts a v1.2 file by ignoring unknown headers and sections (per `SPEC.md §8`).

### New Format Primitives

- **Cross-crumb references** — optional `refs=` header and `[refs]` section let a CRUMB point at other CRUMBs by id, turning an isolated handoff into a navigable graph. Resolution scheme left open for v1.3; see `docs/v1.2-ref-resolution.md`.
- **Foldable sections** — namespaced `[fold:NAME/summary]` + `[fold:NAME/full]` pairs carry short and long forms of a single logical section while preserving the flat grammar. A fold pair substitutes for the plain required section (fold-satisfies-required rule). Consumer selection heuristic left open for v1.3; see `docs/v1.2-fold-heuristic.md`.
- **`[handoff]` primitive** — optional explicit "next AI do this" block with advisory `to`/`do`/`why`/`deadline`/`ref` keys, distinct from `[goal]`.
- **Typed content annotations** — a section's first line MAY start with `@type: code/LANG` (or `diff/unified`, `json`, `yaml`, `toml`, `text/markdown`, `text/plain`) to tag content for consumers.

### Parser & Validator Updates

- `cli/crumb.py` accepts `v ∈ {1.1, 1.2}`, enforces the fold-satisfies-required rule, and validates v1.2 primitives as additive.
- Reference validators `validators/validate.py` and `validators/validate.js` updated to match.
- All v1.1 CRUMBs continue to validate unchanged.

### Examples & Docs

- `examples/v12-refs.crumb`, `v12-fold.crumb`, `v12-handoff.crumb`, `v12-typed-content.crumb` — one example per v1.2 feature.
- `docs/v1.2-ref-resolution.md`, `docs/v1.2-fold-heuristic.md` — open design docs framing the two deferred decisions for v1.3.

### Standalone Posture

Explicit decision: no bridge code to Weft/WeaveMind, LangGraph, n8n, or external orchestration runtimes. CRUMB stays plain text that travels via copy-paste, git, and clipboard. Existing bridges (`openai-threads`, `langchain-memory`, `crewai-task`, `autogen`, `claude-project`, MemPalace) continue unchanged.

### Unchanged from 0.3.0

Palace, Reflect, MeTalk, Wake, AgentAuth (passport/policy/audit/webhooks), deterministic `crumb pack`, MemPalace bridge, `crumb lint`, REST/A2A bridges, MCP servers, golden fixture suite, 41+ CLI commands — all ship unchanged in 0.4.0.

## v0.3.0

Protocol-grade release. CRUMB 0.3.0 turns the project from a useful handoff tool into a protocol-grade context workflow while keeping CRUMB file compatibility at `v=1.1`. The 0.3 track (deterministic packs, adapter bridges, safety linting, golden fixtures, extension model) is now merged into the main line alongside v0.2's Palace, Reflect, Wake, AgentAuth, and MeTalk surfaces.

### New Features

**Deterministic Context Packs**

- `crumb pack` builds a task/mem/map CRUMB from a directory of crumbs under a token budget
- Four ranking strategies: keyword, ranked (TF-IDF), recent, hybrid (default)
- Output shaping via `--mode implement|debug|review` — context sections shaped for the task you're handing off
- Optional `--ollama` final compression pass using a local model
- Git-aware context pickup: diff summaries, repo tree, recent files

**Bridge Adapter Surface**

- `crumb bridge mempalace export` — pull context from MemPalace (or saved export) into a new CRUMB
- `crumb bridge mempalace import` — convert CRUMB files into a MemPalace-ready adapter bundle
- Peer of the existing format bridges (`bridge export --to openai-threads`, etc.) — both coexist under the same subcommand
- Adapter abstract base class (`BridgeAdapter`) for future backends

**Safety Linting**

- `crumb lint` scans CRUMBs for credentials (OpenAI, GitHub, AWS, Slack, JWT, bearer, generic) with regex-based patterns
- `--redact` rewrites matches to `[REDACTED:label]` in-place or to `--output`
- `--max-size` warnings for oversized raw logs and overall CRUMBs
- Budget checks against `max_total_tokens` / `max_index_tokens` headers
- Namespaced header validation; `--strict` exits non-zero on any warning

**Extension Model**

- Documented optional headers: `id`, `url`, `tags`, `extensions`, `max_total_tokens`, `max_index_tokens`
- Namespaced extension names (`x-*`, `ext.*`, reverse-dns) with warnings in `crumb lint` for non-namespaced use
- `append_extension()` helper for programmatic extension declaration

**Golden Fixture Suite**

- `fixtures/valid/`, `fixtures/invalid/`, `fixtures/extensions/` with expected JSON / expected error files
- Python and Node validators (`validators/validate.py`, `validators/validate.js`) now walk directories and expand globs
- CI exercises the full fixture suite on every push and PR
- Enables third-party CRUMB implementations to verify conformance

### Improvements

- `crumb validate <dir>` and `crumb validate '*.crumb'` now work (glob + directory expansion)
- Git-aware helpers (`_git_repo_root`, `_build_repo_tree`, `.gitignore` handling) available to the scanner surface
- Two new MCP tools: `crumb_pack`, `crumb_lint` (tool list grows from 20 to 22)
- SPEC.md adds §8.1 documenting the extension model
- `log`, `todo`, and `wake` kinds now recognized by both reference validators

### Stats

- 323 tests passing (up from 291 in v0.2.0)
- 8 new modules: `cli/pack.py`, `cli/linting.py`, `cli/extensions.py`, `cli/local_ai.py`, `cli/mempalace_bridge.py`, plus fixture helpers
- Package layout unchanged: cli, agentauth, mcp, api, a2a

## v0.2.0

Major expansion: CRUMB grows from a simple handoff format into a full AI knowledge system with 41 CLI commands, persistent spatial memory, self-learning gap detection, agent governance, and cross-tool interoperability.

### New Features

**Palace Spatial Memory**

- Hierarchical knowledge base: wings (people/projects) > halls (facts/events/discoveries/preferences/advice) > rooms (topics)
- Pure filesystem storage -- every room is a `.crumb` file, grep-able, git-able, diff-able
- Auto-classification of observations into halls via rule-based keyword/regex patterns
- Cross-wing tunnel detection for related topics
- Session wake-up crumbs (`crumb wake`) for instant AI context bootstrap (~170 tokens)

**Self-Learning Gap Detection**

- `crumb reflect` scores palace health 0-100 with letter grades
- Detects 7 gap types: empty halls, thin wings, stale rooms, missing cross-wing halls, undocumented preferences, no discoveries, empty palace
- Actionable suggestions with exact commands to fill each gap
- `crumb palace wiki` generates a structured knowledge index
- `crumb wake --reflect` injects top knowledge gaps into session wake-ups

**MeTalk Caveman Compression**

- Three compression levels for AI-to-AI communication
- Level 1: dictionary substitution (lossless, reversible)
- Level 2: dict + grammar stripping (~40% token savings)
- Level 3: aggressive condensing (~50-60% token savings)
- Chainable with existing two-stage compression (`crumb compress --metalk`)

**AgentAuth -- Agent Identity & Governance**

- Cryptographic agent passports with registration, inspection, revocation
- Tool authorization policies with glob-pattern allow/deny rules
- Credential broker for secure secret access
- Full audit trail with risk scoring and evidence export
- Shadow AI scanner to discover unauthorized agents in projects
- Compliance reports (general, EU AI Act, SOC2)
- HTML dashboard for agent fleet overview

**Cross-AI Interoperability**

- REST API server (OpenAPI 3.1) with 15+ endpoints
- Google A2A protocol bridge (agent card, task handler)
- Format bridges: openai-threads, langchain-memory, crewai-task, autogen, claude-project
- Event webhooks for agent activity monitoring

**New CLI Commands**

- `crumb receive` -- clipboard/file/stdin intake with validation and palace auto-filing
- `crumb context` -- generate task crumbs from git state, palace facts, and open TODOs
- `crumb metalk` -- MeTalk compression encode/decode
- `crumb palace init/add/list/search/tunnel/stats/wiki` -- full palace management
- `crumb classify` -- standalone hall classification with explain mode
- `crumb wake` -- session bootstrap crumb generation
- `crumb reflect` -- knowledge gap analysis
- `crumb passport register/inspect/revoke/list` -- agent identity
- `crumb policy set/test` -- tool authorization
- `crumb audit export/feed` -- audit trail
- `crumb scan` -- shadow AI scanner
- `crumb comply` -- compliance reports
- `crumb dashboard` -- HTML agent dashboard
- `crumb bridge export/import/list` -- format conversion
- `crumb webhook add/list/remove/test` -- event hooks
- `crumb init --all` -- seed all AI tools at once (Claude, Cursor, Copilot, Gemini, etc.)

**MCP Servers**

- CRUMB MCP server for Claude Desktop/Cursor/Claude Code integration
- AgentAuth MCP server with 13 tools for agent governance

### Improvements

- Two-stage compression renamed for clarity (dedup + signal pruning)
- `crumb compress --metalk` adds MeTalk as optional Stage 3
- `crumb bench` updated with MeTalk stats
- `--version` flag added to CLI
- New examples: log, todo, and wake crumb files
- Quickstart guide (`docs/QUICKSTART.md`)

### Infrastructure

- GitHub Actions CI workflow for pytest on Python 3.10/3.11/3.12
- CRUMB Bench reusable workflow for PR quality gates
- Shadow AI scan workflow
- PyPI and ClawHub publish workflows
- Pre-commit hook for `.crumb` validation
- Fixed packaging: `api` and `a2a` modules now included in pip install

### Stats

- 41 CLI commands (up from ~12 in v0.1)
- 291 tests passing
- 6 Python packages: cli, agentauth, mcp, api, a2a, validators

## v0.1.0

Initial release. Core CRUMB format with parse, validate, create, inspect, search, merge, compact, diff, compress, bench, export, import, and handoff commands.
