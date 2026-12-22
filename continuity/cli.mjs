// Copyright (c) 2026 XIO AI Solutions. SPDX-License-Identifier: MIT
// Internal bridge for crumb successor. The Python entry rejects duplicate JSON keys.
import { readFileSync } from 'node:fs';
import { encodeHandoff, validateSuccessor } from './successor.mjs';

try {
  const input = JSON.parse(readFileSync(0, 'utf8'));
  if (process.argv[2] === 'pack') {
    process.stdout.write(encodeHandoff(input.current));
  } else if (process.argv[2] === 'check') {
    const receipt = validateSuccessor({ ...input, now: Date.now() });
    process.stdout.write(JSON.stringify(receipt) + '\n');
    process.exitCode = receipt.ok ? 0 : 1;
  } else {
    throw new Error('unknown action');
  }
} catch {
  console.error('crumb successor: invalid input or snapshot');
  process.exitCode = 2;
}
