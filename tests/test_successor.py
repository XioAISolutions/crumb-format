"""Exercise the portable module and CRUMB's installed CLI contract."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from crumb_core import WIRE_VERSION, parse_crumb, render_crumb

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE, reason="Node.js required for successor validation")


def test_portable_contract():
    subprocess.run([NODE, '--test', 'tests/successor.test.mjs'], cwd=ROOT, check=True, timeout=30)


def test_cli_roundtrip_and_refusal(tmp_path):
    def run(*args, status=0):
        p = subprocess.run([sys.executable, str(ROOT / 'crumb_cli.py'), 'successor', *args],
                           capture_output=True, text=True, cwd=tmp_path, timeout=15)
        assert p.returncode == status, (p.stdout, p.stderr)
        return p.stdout

    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data), encoding='utf-8')

    echo = dict(principal='Grace', scope='tenant/site', mission='review', revision=2,
                rule='review-only', evidence='frame:7', reason='Plan changed')
    snapshot = dict(**echo, required=['review'], forbidden=['dispatch'], expiresAt=4102444800000)
    save('site.json', snapshot)
    save('profile.json', dict(model='fixture', robot='none', capabilities=['review']))
    save('plan.json', dict(**echo, model='fixture', robot='none', steps=['review']))
    text = run('pack', 'site.json')
    parsed = parse_crumb(text)
    assert parsed['headers']['v'] == WIRE_VERSION
    assert render_crumb(**parsed) == text
    (tmp_path / 'plan.crumb').write_text(text, encoding='utf-8')
    args = ('check', 'plan.crumb', '--current', 'site.json', '--profile', 'profile.json',
            '--candidate', 'plan.json')
    assert json.loads(run(*args)) == dict(ok=True, reasons=[], principal='Grace', executionAllowed=False)
    save('site.json', {**snapshot, 'revision': 3})
    assert json.loads(run(*args, status=1))['reasons'] == ['stale-handoff']
    for bad in ['{"a":1,"a":2}', 'malformed', ' ' * (1024 * 1024 + 1)]:
        (tmp_path / 'plan.json').write_text(bad, encoding='utf-8')
        assert not run(*args, status=2)
