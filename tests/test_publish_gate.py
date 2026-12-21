"""Offline regressions for the real release decision, including a two-file partial upload."""

import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import publish_gate as gate

TAG, VERSION = "v1.6.0", "1.6.0"
MAIN = "refs/heads/main"
HEAD, COMMIT = "a" * 40, "b" * 40
WHEEL, SDIST = "crumb_format-1.6.0-py3-none-any.whl", "crumb_format-1.6.0.tar.gz"
PINS = f"{COMMIT} {'c' * 64} {'d' * 64}"
PYPI = f"https://pypi.org/pypi/crumb-format/{VERSION}/json"
GITHUB = f"https://api.github.com/repos/{gate.REPO}/releases/tags/{TAG}"


def file(name, digest, yanked=False):
    return {"filename": name, "digests": {"sha256": digest * 64}, "yanked": yanked}


@pytest.fixture
def registry(monkeypatch):
    data = {
        PYPI: None,
        GITHUB: {
            "tag_name": TAG,
            "draft": False,
            "prerelease": False,
            "target_commitish": COMMIT,
        },
    }
    monkeypatch.setattr(gate, "lookup", data.__getitem__)
    monkeypatch.setattr(gate, "tag_commit", {TAG: COMMIT}.__getitem__)
    return data


def dispatch(pins=PINS, tag=TAG):
    return gate.decide("workflow_dispatch", MAIN, HEAD, tag, pins, VERSION)


def published(*files):
    return {"info": {"name": "crumb-format", "version": VERSION}, "urls": list(files)}


def test_tagged_but_missing_on_pypi_requires_deliberate_recovery(registry, capsys):
    result = gate.decide("push", MAIN, HEAD, "", "", VERSION)
    assert result["release"] == "false"
    assert "::warning::" in capsys.readouterr().out
    with pytest.raises(ValueError, match="pins"):
        dispatch("")
    assert dispatch() == {
        "tag": TAG,
        "source": COMMIT,
        "release": "true",
        "recover": "true",
        "existing": "",
    }


@pytest.mark.parametrize("existing", [file(WHEEL, "c"), file(SDIST, "d")])
def test_one_matching_distribution_is_marked_for_exclusion(registry, existing):
    registry[PYPI] = published(existing)
    assert dispatch()["existing"] == existing["filename"]


def test_both_files_present_is_a_noop(registry):
    registry[PYPI] = published(file(WHEEL, "c"), file(SDIST, "d"))
    assert dispatch()["release"] == "false"
    assert gate.decide("push", MAIN, HEAD, "", "", VERSION)["release"] == "false"


@pytest.mark.parametrize(
    "bad",
    [
        file(WHEEL, "e"),
        file(SDIST, "d", yanked=True),
        file("unexpected.whl", "c"),
    ],
)
def test_never_skip_a_conflicting_yanked_or_unknown_file(registry, bad):
    registry[PYPI] = published(bad)
    with pytest.raises(ValueError):
        dispatch()


def test_reject_missing_or_moved_tag_and_mismatched_release(registry, monkeypatch):
    registry[GITHUB]["target_commitish"] = HEAD
    with pytest.raises(ValueError, match="reviewed commit"):
        dispatch()
    for commit in (None, HEAD):
        monkeypatch.setattr(gate, "tag_commit", lambda _, sha=commit: sha)
        with pytest.raises(ValueError, match="commit"):
            dispatch()


def test_new_main_tag_push_and_dispatch_still_work(registry, monkeypatch):
    registry[GITHUB] = None
    assert gate.decide("push", f"refs/tags/{TAG}", COMMIT, "", "", VERSION)["source"] == COMMIT
    monkeypatch.setattr(gate, "tag_commit", lambda _: None)
    for result in (gate.decide("push", MAIN, HEAD, "", "", VERSION), dispatch("")):
        assert result == {"tag": TAG, "source": HEAD, "release": "true", "recover": "false"}


def test_missing_tag_cannot_recreate_an_existing_release(registry, monkeypatch):
    monkeypatch.setattr(gate, "tag_commit", lambda _: None)
    with pytest.raises(ValueError, match="GitHub release exists"):
        gate.decide("push", MAIN, HEAD, "", "", VERSION)


def test_bad_input_cannot_set_outputs_or_replace_github_release(registry):
    with pytest.raises(ValueError, match="release tag"):
        dispatch(tag=TAG + "\nrelease=true")
    with pytest.raises(ValueError, match="pins"):
        dispatch(PINS + "\nsource=main")
    with pytest.raises(ValueError, match="exists"):
        gate.decide("push", f"refs/tags/{TAG}", COMMIT, "", "", VERSION)


def test_only_404_means_missing(monkeypatch):
    def fail(url, timeout):
        raise HTTPError(url, code, "registry error", {}, None)

    monkeypatch.setattr(gate, "urlopen", fail)
    code = 404
    assert gate.lookup(PYPI) is None
    for code in (403, 429, 500):
        with pytest.raises(HTTPError):
            gate.lookup(PYPI)


def test_timeout_is_not_permission_to_publish(monkeypatch):
    def unavailable(url, timeout):
        raise TimeoutError

    monkeypatch.setattr(gate, "urlopen", unavailable)
    with pytest.raises(TimeoutError):
        gate.lookup(PYPI)


@pytest.mark.parametrize(
    "event,ref,requested",
    [
        ("push", "refs/tags/v1.6.1", ""),
        ("workflow_dispatch", MAIN, "v1.6.1"),
    ],
)
def test_explicit_release_respects_hold(tmp_path, monkeypatch, event, ref, requested):
    monkeypatch.chdir(tmp_path)
    Path(".github").mkdir()
    Path(".github/release-hold").write_text("v1.6.1\n")
    with pytest.raises(ValueError, match="on release hold"):
        gate.decide(event, ref, HEAD, requested, "", "1.6.1")


def test_main_hold_allows_only_the_reviewed_old_release(registry, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path(".github").mkdir()
    marker = Path(".github/release-hold")
    marker.write_text("v1.6.1\n")
    assert gate.decide("push", MAIN, HEAD, "", "", "1.6.1")["release"] == "false"
    old = gate.decide("workflow_dispatch", MAIN, HEAD, TAG, PINS, "1.6.1")
    assert old["source"] == COMMIT and old["recover"] == "true"
    marker.write_text("v1.6\n")
    with pytest.raises(ValueError, match="Invalid .github/release-hold"):
        gate.decide("push", MAIN, HEAD, "", "", "1.6.1")
