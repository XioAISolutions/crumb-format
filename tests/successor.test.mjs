import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeHandoff, decodeHandoff, validateSuccessor } from '../continuity/successor.mjs';

function example(physical = true) {
  const echo = {
    principal: 'Grace', scope: 'tenant/1/hôtel', mission: 'linen:1208',
    evidence: 'frame:8', revision: 12, rule: 'service-route', reason: 'Cart blocks east hall',
  };
  const steps = ['check', 'west', 'report'];
  const current = { ...echo, expiresAt: 2000, required: [...steps], forbidden: ['east'] };
  const agent = { robot: physical ? 'A' : 'none', model: 'fixture-1' };
  const profile = { ...agent, capabilities: [...steps, 'east'] };
  if (physical) {
    profile.widthMm = 500;
    current.clearanceMm = 500;
  }
  return {
    now: 1999, current, profile, handoff: encodeHandoff(current),
    candidate: { ...echo, ...agent, steps },
  };
}

function denied(input, reason) {
  const receipt = validateSuccessor(input);
  assert.equal(receipt.ok, false);
  assert.equal(receipt.executionAllowed, false);
  assert.equal(receipt.principal, 'Grace');
  assert.ok(receipt.reasons.includes(reason), JSON.stringify(receipt));
}

test('canonical task, deterministic order, cross-platform lines, no authority', () => {
  for (const physical of [true, false]) {
    const input = example(physical);
    const { current, handoff } = input;
    assert.equal(encodeHandoff(Object.fromEntries(Object.entries(current).reverse())), handoff);
    assert.deepEqual(decodeHandoff(handoff.trimEnd()), current);
    assert.deepEqual(decodeHandoff(handoff.replaceAll('\n', '\r\n')), current);
    const before = structuredClone(input);
    assert.deepEqual(validateSuccessor(input), {
      ok: true, reasons: [], principal: 'Grace', executionAllowed: false,
    });
    assert.deepEqual(input, before);
  }
});

test('changing model and robot requires matching actual host selection', () => {
  const input = example();
  for (const model of ['fixture-1', 'fixture-2']) {
    for (const robot of ['A', 'B']) {
      Object.assign(input.profile, { model, robot });
      Object.assign(input.candidate, { model, robot });
      assert.equal(validateSuccessor(input).ok, true);
    }
  }
});

test('a new fact or changed policy invalidates the saved handoff first', () => {
  for (const [key, value] of Object.entries({
    scope: 'site2', mission: 'other', revision: 13, evidence: 'frame:9',
    rule: 'changed', reason: 'Now clear', required: ['wait'], forbidden: [],
    clearanceMm: 499, expiresAt: 2100,
  })) {
    const input = example();
    input.current[key] = value;
    denied(input, 'stale-handoff');
  }
  denied({ ...example(), now: 2000 }, 'expired');
  for (const now of [NaN, Infinity, '1', -1, 1.2]) denied({ ...example(), now }, 'invalid-clock');
});

test('an unchanged plan does not excuse lost reasoning, origin or identity', () => {
  for (const key of ['model', 'robot', 'scope', 'mission', 'revision', 'evidence', 'rule', 'reason']) {
    const input = example();
    input.candidate[key] = key === 'revision' ? 8 : 'wrong';
    denied(input, key + '-mismatch');
  }
});

test('no shortcuts, reordering, forbidden areas or capacity exceptions', () => {
  const input = example();
  input.candidate.steps = ['check', 'east', 'report'];
  denied(input, 'forbidden-step');
  for (const steps of [['west', 'check', 'report'], ['west'], ['check','west','report','other']]) {
    input.candidate.steps = steps;
    denied(input, 'sequence-mismatch');
  }
  const other = example();
  other.profile.widthMm++;
  denied(other, 'insufficient-clearance');
  other.profile.capabilities = ['check'];
  denied(other, 'missing-capability');
});

test('software and physical profiles cannot be mixed', () => {
  const physical = example(), digital = example(false);
  denied({ ...physical, profile: digital.profile }, 'invalid-profile');
  denied({ ...digital, profile: physical.profile }, 'invalid-profile');
  physical.profile.robot = 'none';
  digital.profile.robot = 'A';
  denied(physical, 'invalid-profile');
  denied(digital, 'invalid-profile');
});

test('strict records, limits, controls, collisions and malformed data fail closed', () => {
  for (const input of [null, [], {}, 0, { ...example(), extra: true }]) denied(input, 'invalid-input');
  const { current, handoff } = example();
  for (const invalid of [
    { required: ['a','a'] }, { forbidden: ['west'] }, { revision: '12' },
    { reason: ' ' }, { evidence: 'bad\n[goal]' }, { mission: 'x'.repeat(2049) },
    { rule: '\ud800' }, { reason: 'bad\u2028data' }, { clearanceMm: 0 },
    { required: Array.from({length: 129}, (_, i) => String(i)) },
    { expiresAt: Number.MAX_SAFE_INTEGER + 1 }, { required: [] }, { unknown: true },
  ]) {
    assert.throws(() => encodeHandoff({ ...current, ...invalid }));
    denied({ ...example(), current: { ...current, ...invalid } }, 'invalid-current');
  }
  for (const data of [null, '', {}, handoff + handoff, 'x'.repeat(131100),
      handoff.replace('v=1.4', 'v=1.3'), handoff.replace('"revision":12', '"revision":9,"revision":12'),
      handoff.replace('[context]', '[script]'), handoff.replace('END CRUMB', '[notes]\nEND CRUMB')]) {
    assert.throws(() => decodeHandoff(data));
    denied({ ...example(), handoff: data }, 'invalid-handoff');
  }
  for (const invalid of [{ principal: 'other' }, { steps: [, 'west'] }, { steps: ['x', 'x'] },
      { steps: [1] }, { executionAllowed: true }, { clearanceMm: 1 }]) {
    denied({ ...example(), candidate: { ...example().candidate, ...invalid } }, 'invalid-candidate');
  }
  const bad = example();
  Object.defineProperty(bad.candidate, 'rule', { get() { throw Error('must not read'); } });
  denied(bad, 'invalid-candidate');
});
