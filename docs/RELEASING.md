# Releasing crumb-format

## Development hold

The file `.github/release-hold` contains one exact tag. While it contains
`v1.6.1`, main builds stop at the publication gate for that version. Tag pushes,
manual releases and the local upload script also refuse it. Explicit recovery
of the earlier `v1.6.0` assets remains independent. The weekly drift check
still compares the current development version with PyPI.

Removing the hold from an untagged version on main can publish it immediately.
Only remove it as part of an approved release, with the changelog finalized.

## New releases

A push to `main` with a new, untagged version outside the hold starts publication automatically.
Treat merging a version bump as a release action. The other supported entry points
are a new tag push or a manual dispatch of `publish-pypi.yml` with the matching
`tag` input. Use stable `vX.Y.Z` tags. Leave `recovery` empty for a new release.

The workflow checks metadata, runs pytest, builds a wheel and source distribution,
checks them with Twine and runs the README quickstart against the installed wheel
in a clean environment. It creates the GitHub release before publishing on PyPI.
A successful GitHub release alone cannot establish that PyPI received either file.

## Why this document changed

crumb-format served **0.2.0 on PyPI from April to August 2026** while the
repository moved to 1.1.0 and gained ~40 commands. Anyone who ran
`pip install crumb-format` in that window got a package where the README's own
first command did not exist.

The project previously encountered three causes of drift.

1. The publish workflow triggered on `release: published`, requiring a
   hand-created GitHub Release. Between the workflow landing (May 28) and
   August, nobody created one, so it never ran. It is now tag-triggered.
2. This very checklist listed the tag push as **"(Optional)"**, noting that
   tag pushes "have historically 403'd" and declaring the merge commit the
   "canonical release marker." Nothing downstream read merge commits, so that
   marker meant nothing.

   The 403 was real, and it is still real: pushing `v1.2.0` from this org's
   automation is rejected at `git-receive-pack` for any ref outside the
   session's allowed branch, and `POST /actions/workflows/.../dispatches`
   answers `403 Resource not accessible by integration` for the same identity.
   Rather than leaving the release gated on a human at an unrestricted
   terminal — the exact dependency that let 0.2.0 sit on PyPI for four months
   — the merge commit is now genuinely load-bearing: a push to `main` carrying
   an untagged version releases, and the workflow creates the tag itself.
   `tests/test_release_metadata.py` fails if that branch trigger is ever
   removed, or if the gate that prevents republishing is bypassed.
3. Nothing compared the published version to the working tree. A weekly
   `detect-drift` job now does, and `scripts/release_check.py --check-pypi`
   does it on demand.

## Trusted Publishing

Check [Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
on the existing `crumb-format` project. A project owner can verify the publisher under
Manage → Publishing. Use these values for CRUMB.

| Field | Value |
| --- | --- |
| Owner | `XioAISolutions` |
| Repository | `crumb-format` |
| Workflow name | `publish-pypi.yml` |
| Environment name | `pypi` |

Use the workflow filename without the path. PyPI allows the environment field
to be left blank. This project uses the `pypi` environment. Check its reviewers and allowed
workflow refs on GitHub. Only the isolated publish job needs `id-token: write`.
An `invalid-publisher` exchange means PyPI could not match the token's claims.
Resolve the registration with the owner before retrying. Never add a token fallback.

## Recover an existing release

A push to `main` for a tagged version stops before the build and warns if PyPI
lacks either distribution. It cannot substitute the current tree for the tag.

1. Confirm release intent. Inspect the exact version at
   `https://pypi.org/pypi/crumb-format/X.Y.Z/json`, including filenames, yanks and
   SHA-256 values. Only a 404 signals absence. Stop on ambiguous responses.
2. Resolve the original tag to its full commit. Verify the published GitHub
   release targets that SHA and independently review both original assets against
   the tagged source and build history. Stop for missing assets, non-SHA targets,
   changed tags or digest conflicts. Changed package contents need a new version.
3. After approval, dispatch **Publish to PyPI** from an allowed, reviewed branch
   containing this workflow and its gate. Do not select an old tag as the workflow
   ref. Supply `tag=vX.Y.Z` and `recovery="<commit> <wheel-sha256> <sdist-sha256>"`
   with lowercase hex values and single spaces. This can publish immediately.
4. Check that the build uses the tag commit, validates both original assets and
   skips the GitHub release job. The publisher receives only missing files.
   Matching pairs are a no-op. If an upload races or fails, inspect PyPI again
   and use a fresh dispatch with the same reviewed pins.
5. Verify both public hashes. Explicitly dispatch `verify-pypi.yml` from `main`
   with `version=X.Y.Z` for the Python 3.10–3.12 public-install matrix. Scheduled
   runs only check drift. A release created by the workflow token may not
   trigger a separate run.

## Local tooling for new releases only

```bash
# Modern toolchain for local builds (PEP 639 license metadata needs packaging>=24.2)
pip install --upgrade build twine 'packaging>=24.2'
```

The bundled script can upload directly with local credentials. It skips the
isolated wheel smoke test. Keep it out of the recovery procedure.

```bash
git checkout main
git pull origin main

# Smoke against TestPyPI first (recommended for any major release)
scripts/publish.sh --test

# Then ship to real PyPI
scripts/publish.sh
```

The script:
- Reads version from `pyproject.toml` (no Python required)
- Confirms `CHANGELOG.md` has a `## v<version>` heading
- Runs the full pytest suite (must be green)
- Cleans `dist/` and `build/`
- Builds wheel + sdist via `python3 -m build`
- Runs `twine check` for metadata sanity
- Uploads via `twine upload`

Reject paths:
- Unknown args fail fast (`scripts/publish.sh --tset` exits 2 immediately)
- `--help` exits without running tests
- Any precheck failure stops before the upload step

## Per-release checklist

| Step | What |
|---|---|
| 1 | All PRs merged into `main` |
| 2 | CLI, pyproject and both `.claude-plugin` manifests match the target version |
| 3 | `tests/test_crumb.py:TestCliVersion` asserts the new version string |
| 4 | `CHANGELOG.md` has a `## vX.Y.Z` heading at the top |
| 5 | `python3 -m pytest tests/ -q` is green |
| 6 | `python3 validators/validate.py examples/*.crumb fixtures/valid/*.crumb fixtures/extensions/*.crumb` is OK on every file |
| 7 | `node validators/validate.js <files>` is OK on every file |
| 8 | `python scripts/release_check.py` exits 0 |
| 9 | Watch the selected release run and check both GitHub assets |
| 10 | Confirm PyPI serves the intended version and both matching hashes |
| 11 | Dispatch the public-install matrix and verify all three Python versions |

## Version policy

Per the 1.0.0 release commitment:

- **Wire format**: stable post-1.0. New SPEC additions must be backward-compatible (additive headers and sections per §8). Anything breaking waits for v2.0.
- **CLI surface**: evolves under semver minor bumps. Deprecation aliases get a 4-release announce window (v0.7's removal landed in v0.11).
- **Validators**: stay in lockstep with the SPEC. `SUPPORTED_VERSIONS` adds new wire-format versions; never removes.

## Troubleshooting

**`twine check` fails with `unrecognized field 'license-expression'`** — your `packaging` is too old. `pip install --upgrade 'packaging>=24.2'`.

**Duplicate filename** — inspect the existing file's SHA-256 before retrying.
[PyPI forbids filename reuse](https://docs.pypi.org/publishing/troubleshooting/),
even after deletion. Recover matching partial uploads as above. Use a new version
for different files or a previously used filename that PyPI has retired.

**TestPyPI upload succeeds but `pip install -i ...` fails to find the package** — TestPyPI sometimes lags by a minute on indexing. Wait and retry.

## Provenance

Five releases shipped this session:
- v0.7.0 — usability and simplicity pass
- v0.8.0 — guardrails bridge, MCP v1.3 surface, CI bench fix
- v0.9.0 — v1.4 deadlines impl + lint --check-deadlines
- v0.10.0 — lint --check-failure-modes + JS deadline parser
- v0.11.0 — simplification + neutral naming
- v1.0.0 — v1.4 wire format normative + stable spec

PyPI publish for any of them follows this same recipe.
