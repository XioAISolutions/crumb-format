// Copyright (c) 2026 XIO AI Solutions. SPDX-License-Identifier: MIT
// One synchronous implementation for browsers, servers and the CRUMB CLI.
// A match is evidence of continuity for *this proposal* and grants no authority.

const GOAL = ['principal', 'scope', 'mission'];
const CONTEXT = ['revision', 'evidence', 'reason'];
const CONSTRAINTS = ['rule', 'required', 'forbidden', 'clearanceMm', 'expiresAt'];
const SOFTWARE_CONSTRAINTS = CONSTRAINTS.filter(key => key !== 'clearanceMm');
const SNAPSHOT = [...GOAL, ...CONTEXT, ...CONSTRAINTS];
const SOFTWARE_SNAPSHOT = [...GOAL, ...CONTEXT, ...SOFTWARE_CONSTRAINTS];
const ECHO = [...GOAL, ...CONTEXT, 'rule'];
const CANDIDATE = [...ECHO, 'model', 'robot', 'steps'];
const SOFTWARE_PROFILE = ['model', 'robot', 'capabilities'];
const PROFILE = [...SOFTWARE_PROFILE, 'widthMm'];
const INPUT = ['handoff', 'current', 'candidate', 'profile', 'now'];
const MAX_SIZE = 131072;

// Protocol records are plain JSON data. Avoid accepting inherited or computed
// fields, sparse lists, NaN, ambiguous whitespace, or multiline section injection.
function dataField(value, key) {
  const field = Object.getOwnPropertyDescriptor(value, key);
  return field?.enumerable && Object.hasOwn(field, 'value');
}

function record(value, keys) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return (proto === null || proto === Object.prototype)
    && Reflect.ownKeys(value).length === keys.length
    && keys.every(key => dataField(value, key));
}

function label(s) {
  return typeof s === 'string' && s.length > 0 && s.length <= 2048 && s.trim() === s
    && !/[\u0000-\u001f\u007f-\u009f\u2028\u2029\ud800-\udfff]/u.test(s);
}

function list(values, allowEmpty = false) {
  if (!Array.isArray(values) || (!allowEmpty && !values.length) || values.length > 128
      || Reflect.ownKeys(values).length !== values.length + 1) return false;
  const seen = new Set();
  for (let i = 0; i < values.length; i++) {
    if (!dataField(values, i) || !label(values[i]) || seen.has(values[i])) return false;
    seen.add(values[i]);
  }
  return true;
}

const positive = n => Number.isSafeInteger(n) && n > 0;
function identity(x) {
  return x.principal === 'Grace' && Number.isSafeInteger(x.revision) && x.revision >= 0
    && [x.scope, x.mission, x.evidence, x.rule, x.reason].every(label);
}

function snapshot(x) {
  return (record(x, SOFTWARE_SNAPSHOT) || (record(x, SNAPSHOT) && positive(x.clearanceMm)))
    && identity(x) && list(x.required) && list(x.forbidden, true)
    && !x.required.some(id => x.forbidden.includes(id))
    && positive(x.expiresAt);
}

function section(x, fields) {
  return JSON.stringify(Object.fromEntries(fields.map(key => [key, x[key]])));
}

/** Produce a canonical CRUMB v1.4 task. No transcript, credentials or commands. */
export function encodeHandoff(x) {
  if (!snapshot(x)) throw new TypeError('invalid-snapshot');
  const policy = Object.hasOwn(x, 'clearanceMm') ? CONSTRAINTS : SOFTWARE_CONSTRAINTS;
  const text = [
    'BEGIN CRUMB', 'v=1.4', 'kind=task', 'source=crumb.successor.v1', '---',
    '[goal]', section(x, GOAL), '',
    '[context]', section(x, CONTEXT), '',
    '[constraints]', section(x, policy), '', 'END CRUMB', '',
  ].join('\n');
  if (text.length > MAX_SIZE) throw new RangeError('oversized-handoff');
  return text;
}

/** Strict profile reader. CRLF and an optional final newline are interchangeable. */
export function decodeHandoff(text) {
  if (typeof text !== 'string' || text.length > MAX_SIZE + 15) throw new TypeError('invalid-handoff');
  const normalized = text.replace(/\r\n/g, '\n');
  const canonical = normalized.endsWith('\n') ? normalized : normalized + '\n';
  const lines = canonical.split('\n');
  if (lines.length !== 16) throw new TypeError('invalid-handoff');
  const x = { ...JSON.parse(lines[6]), ...JSON.parse(lines[9]), ...JSON.parse(lines[12]) };
  // Re-encode to reject duplicate keys, extra headers, or a shadow policy.
  if (encodeHandoff(x) !== canonical) throw new TypeError('invalid-handoff');
  return x;
}

function receipt(...reasons) {
  return { ok: reasons.length === 0, reasons, principal: 'Grace', executionAllowed: false };
}

/**
 * current, profile and now MUST come from trusted, independent host state.
 * Treat handoff and candidate as data. Never use this verdict to authorize action.
 */
export function validateSuccessor(input) {
  try {
    if (!record(input, INPUT)) return receipt('invalid-input');
    const { current, profile, now, candidate } = input;
    if (!snapshot(current)) return receipt('invalid-current');
    if (!Number.isSafeInteger(now) || now < 0) return receipt('invalid-clock');
    const physical = Object.hasOwn(current, 'clearanceMm');
    if (!record(profile, physical ? PROFILE : SOFTWARE_PROFILE)
        || !label(profile.model) || !label(profile.robot) || !list(profile.capabilities)
        || (physical ? profile.robot === 'none' || !positive(profile.widthMm) : profile.robot !== 'none')) {
      return receipt('invalid-profile');
    }

    let saved;
    try {
      saved = decodeHandoff(input.handoff);
    } catch {
      return receipt('invalid-handoff');
    }
    if (encodeHandoff(saved) !== encodeHandoff(current)) return receipt('stale-handoff');
    if (now >= current.expiresAt) return receipt('expired');
    if (!record(candidate, CANDIDATE) || !identity(candidate) || !label(candidate.model)
      || !label(candidate.robot) || !list(candidate.steps)) return receipt('invalid-candidate');

    const reasons = [];
    for (const key of ECHO) {
      if (candidate[key] !== current[key]) reasons.push(key + '-mismatch');
    }
    if (candidate.model !== profile.model) reasons.push('model-mismatch');
    if (candidate.robot !== profile.robot) reasons.push('robot-mismatch');
    if (candidate.steps.some(step => current.forbidden.includes(step))) reasons.push('forbidden-step');
    if (candidate.steps.length !== current.required.length ||
        current.required.some((step, i) => candidate.steps[i] !== step)) reasons.push('sequence-mismatch');
    if (current.required.some(step => !profile.capabilities.includes(step))) reasons.push('missing-capability');
    if (physical && profile.widthMm > current.clearanceMm) reasons.push('insufficient-clearance');
    return receipt(...reasons);
  } catch {
    return receipt('invalid-input');
  }
}
