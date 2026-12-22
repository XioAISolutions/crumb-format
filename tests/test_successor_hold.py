"""Exercise only the offline decision step. Never run a build or upload here."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("bash"), reason="The release job uses bash")
@pytest.mark.parametrize("event", ["branch", "tag", "dispatch"])
def test_held_successor_version_stops_before_publication(tmp_path, event):
    script = ROOT / ".github/workflows/publish-pypi.yml"
    steps = yaml.safe_load(script.read_text(encoding="utf-8"))["jobs"]["gate"]["steps"]
    command = next(row["run"] for row in steps if row.get("id") == "decide")
    command = command.replace("${{ github.ref_type }}", "tag" if event == "tag" else "branch")
    command = command.replace("${{ github.ref_name }}", "v1.6.1" if event == "tag" else "main")
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/release-hold").write_text("v1.6.1\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nversion="1.6.1"\n')
    output = tmp_path / "output"
    # The workflow runner uses Python 3.11+ for tomllib. A 3.10 test
    # runner can use the same release version literal for the branch path.
    import sys
    if sys.version_info < (3, 11):
        command = "\n".join("  VERSION=1.6.1" if line.strip().startswith("VERSION=")
                            else line for line in command.splitlines())
    env = {"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output),
           "DISPATCH_TAG": "v1.6.1" if event == "dispatch" else ""}
    subprocess.run(["bash", "-euc", command], cwd=tmp_path, env=env, check=True, timeout=10)
    assert output.read_text().splitlines() == ["tag=v1.6.1", "release=false"]
