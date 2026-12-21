"""Read-only release decision for publish-pypi.yml. Never import code from a recovery tag."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

REPO = "XioAISolutions/crumb-format"


def lookup(url):
    """Only a real 404 denotes absence. Fail closed on outages and invalid JSON."""
    try:
        with urlopen(url, timeout=20) as response:
            if response.status != 200:
                raise ValueError(f"Unexpected HTTP {response.status} from {url}")
            payload = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            return None
        raise
    if not isinstance(payload, dict):
        raise TypeError(f"Bad metadata from {url}")
    return payload


def tag_commit(tag):
    ref = f"refs/tags/{tag}"
    result = subprocess.run(["git", "show-ref", "--verify", "--quiet", ref], check=False)
    if result.returncode == 1:
        return None
    result.check_returncode()
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", ref + "^{commit}"], text=True
    ).strip()


def published_files(version, names):
    data = lookup(f"https://pypi.org/pypi/crumb-format/{version}/json")
    if data is None:
        return {}
    info = data["info"]
    if info["name"] != "crumb-format" or info["version"] != version or not data["urls"]:
        raise ValueError("Inconsistent or empty PyPI release. Inspect it before retrying.")
    files = {}
    for item in data["urls"]:
        name = item["filename"]
        digest = item["digests"]["sha256"]
        if (
            name not in names
            or name in files
            or item["yanked"] is not False
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Unexpected, duplicate or yanked PyPI file. Stop for review.")
        files[name] = digest
    return files


def decide(event, ref, head, requested, recovery, tree_version):
    """Plan a no-op, a new release or recovery of the original GitHub assets."""
    manual = event == "workflow_dispatch"
    branch = event == "push" and ref == "refs/heads/main"
    if manual:
        tag = requested
    elif branch:
        tag = f"v{tree_version}"
    elif event == "push" and ref.startswith("refs/tags/"):
        tag = ref.removeprefix("refs/tags/")
    else:
        raise ValueError("Unexpected publish event")
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Expected a release tag of the form vX.Y.Z")

    hold = Path(".github/release-hold")
    if hold.exists():
        held = hold.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", held):
            raise ValueError("Invalid .github/release-hold. Stop for review.")
        if tag == held:
            if not branch:
                raise ValueError(f"{tag} is on release hold")
            print(f"::notice::{tag} is on release hold. No release or publication.")
            return {"tag": tag, "release": "false"}

    commit = tag_commit(tag)
    version = tag[1:]
    names = (
        f"crumb_format-{version}-py3-none-any.whl",
        f"crumb_format-{version}.tar.gz",
    )
    files = published_files(version, names)
    skip = {"tag": tag, "release": "false"}
    if branch and commit:
        if len(files) != len(names):
            print(
                f"::warning::{tag} is tagged but incomplete on PyPI. "
                "Review Trusted Publishing and use the pinned recovery in docs/RELEASING.md."
            )
        else:
            print(f"{tag} already has both distributions on PyPI.")
        return skip

    if recovery:
        if (
            not manual
            or not commit
            or not re.fullmatch(r"[0-9a-f]{40} [0-9a-f]{64} [0-9a-f]{64}", recovery)
        ):
            raise ValueError("Recovery requires an existing tag, commit SHA and two SHA-256 pins")
        sha, wheel, sdist = recovery.split()
        if sha != commit:
            raise ValueError("Recovery commit does not match the tag")
        pins = dict(zip(names, (wheel, sdist)))
        if any(pins[name] != digest for name, digest in files.items()):
            raise ValueError("PyPI digest conflict. Never overwrite a release.")
        if len(files) == len(names):
            print(f"{tag} already matches both reviewed hashes on PyPI.")
            return skip
        release = lookup(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}")
        if (
            not release
            or release["tag_name"] != tag
            or release["draft"] is not False
            or release["prerelease"] is not False
            or release["target_commitish"] != commit
        ):
            raise ValueError("Expected a published GitHub release at the reviewed commit")
        return {
            "tag": tag,
            "source": commit,
            "release": "true",
            "recover": "true",
            "existing": next(iter(files), ""),
        }

    if manual and not commit and tag != f"v{tree_version}":
        raise ValueError("New release tag must match the workflow ref version")
    if files:
        if len(files) != len(names) or not commit:
            raise ValueError("PyPI already has files. Inspect the release and use pinned recovery.")
        print(f"{tag} is already on PyPI.")
        return skip
    if not branch and not manual and not commit:
        raise ValueError("Pushed tag is missing")
    # A release can outlive its tag. Never recreate it at a new main commit.
    if lookup(f"https://api.github.com/repos/{REPO}/releases/tags/{tag}") is not None:
        raise ValueError(
            "GitHub release exists. Supply reviewed recovery pins per docs/RELEASING.md."
        )
    if commit and commit != head:
        raise ValueError("Bare tag and workflow ref must point to the same commit")
    return {"tag": tag, "source": head, "release": "true", "recover": "false"}


if __name__ == "__main__":
    import tomllib  # the workflow runs the gate on Python 3.12

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    outputs = decide(
        os.environ["GITHUB_EVENT_NAME"],
        os.environ["GITHUB_REF"],
        os.environ["GITHUB_SHA"],
        os.getenv("DISPATCH_TAG", ""),
        os.getenv("RECOVERY", ""),
        project["version"],
    )
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        for key, value in outputs.items():
            print(f"{key}={value}", file=stream)
