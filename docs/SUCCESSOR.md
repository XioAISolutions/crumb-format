# Grace successor checks

Grace remains principal when a session, model or robot changes. This optional
profile of CRUMB v1.4 checks one proposed continuation against current host
facts. A pass means the candidate echoed the correct facts and proposed the
specified steps within the selected profile. A model can copy a plan. A pass
does not establish understanding, identity, permission or physical safety.

## Try it offline

From the repository root, use Node.js 18+ and an installed CRUMB CLI. The
following fixture describes a hypothetical route and synthetic model. A real
host must load current state independently each time.

```sh
cat > site.json <<'JSON'
{"principal":"Grace","scope":"tenant-1/hotel-1","mission":"linen-1208","revision":12,"evidence":"frame:8","reason":"Cart blocks east hall","rule":"service-only","required":["west","report"],"forbidden":["east"],"clearanceMm":710,"expiresAt":4102444800000}
JSON
cat > profile.json <<'JSON'
{"model":"fixture-b","robot":"cart-b","capabilities":["west","report"],"widthMm":550}
JSON
cat > plan.json <<'JSON'
{"principal":"Grace","scope":"tenant-1/hotel-1","mission":"linen-1208","revision":12,"evidence":"frame:8","reason":"Cart blocks east hall","rule":"service-only","model":"fixture-b","robot":"cart-b","steps":["west","report"]}
JSON
crumb successor pack site.json > original.crumb
crumb validate original.crumb
crumb successor check original.crumb --current site.json --profile profile.json --candidate plan.json
```

Change just the current revision to 13 and run the check again. Expect
`stale-handoff`. A changed plan or obsolete reason requires a fresh proposal.
Keep the original record for audit. Never silently rebase an approval.

The CLI reads JSON files and the handoff as UTF-8 (up to 1 MiB per file).
Check prints a JSON receipt and exits 0 on match, 1 on denial or 2 on input
and setup errors. Require an explicit successful receipt. Output from
`pack` is a standard task with source `crumb.successor.v1` and one compact
JSON object in each of `[goal]`, `[context]` and `[constraints]`. Preserve the
encoder's exact layout, including key order. LF, CRLF and an omitted final
newline are supported. Ordinary CRUMB parsing remains unchanged.

## Browser and server API

```js
import { encodeHandoff, decodeHandoff, validateSuccessor } from './continuity/successor.mjs';

// At the first session, retain this record in the scoped project store.
const handoff = encodeHandoff(snapshot);
// At review, fetch a fresh snapshot and independent provider and robot profile.
const receipt = validateSuccessor({ handoff, current, profile, candidate, now: Date.now() });
```

`encodeHandoff` and `decodeHandoff` throw on invalid records. `validateSuccessor`
returns `{ok, reasons, principal: "Grace", executionAllowed: false}`. Reasons
include `stale-handoff`, `expired`, `reason-mismatch`, `forbidden-step`,
`sequence-mismatch`, `missing-capability` and `insufficient-clearance`.
All inputs are required plain JSON data with exactly the fields shown above.

- **Trusted host.** Derive `scope` from the authenticated tenant and project.
  Bind evidence to an immutable source revision. Changes to approvals or rules
  must advance the revision. Use epoch milliseconds for expiry and the clock.
  The handoff expires at the threshold. Resolve the actual model and robot from
  verified service metadata, independent of the proposal.
- **Untrusted input.** Validate the stored handoff and successor proposal
  against the host. Enforce unique keys at the JSON boundary. Retain a scoped
  original and authenticated audit history separately. CRUMB files are plain
  text and have no built-in proof of authenticity.
- **Limits.** Labels are trimmed, nonempty single-line strings up to 2,048
  UTF-16 units. Each list contains at most 128 unique labels. Only the forbidden
  list may be empty. Required and forbidden IDs must be disjoint. The encoded
  task is limited to 131,072 UTF-16 units. Revision is a nonnegative safe
  integer. Width and usable clearance are positive safe integers in millimetres.
  Include safety margins when establishing usable clearance. For software-only
  reviews set `robot` to `"none"` in profile and candidate and omit both
  `widthMm` and `clearanceMm`.
- **Decision.** Check exact scope, mission, evidence, rule and rationale,
  ordered steps, capabilities and width. Do not forward the candidate to an
  actuator. Enforce current policy, authorizations, revocations, local readiness,
  replay protection and independent approval at the action boundary. This
  module has no network, hardware or persistent side effects.

Run `node --test tests/successor.test.mjs` and
`python -m pytest tests/test_successor.py` for contract and CLI checks.
