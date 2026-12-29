"""Exercise the release command with local stand-ins for GitHub, Git and Docker Hub."""
import json
import runpy
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "promote-nightly.py"
REVISION = "a" * 40
VARIANTS = ("full", "small", "cuda")


@pytest.fixture
def release(monkeypatch):
    namespace = runpy.run_path(str(SCRIPT))
    actions = []
    jobs = [{"name": f"publish ({name})", "id": i, "conclusion": "success"}
            for i, name in enumerate(VARIANTS, 1)]
    refs = {name: "loredcast/filewizard@sha256:" + str(i) * 64 for i, name in enumerate(VARIANTS, 1)}
    tags = {}

    def fake_run(*args):
        if args[0] == "gh":
            if args[-1].endswith("/logs"):
                job = int(args[-1].split("/")[-2])
                variant = VARIANTS[job - 1]
                tag = "nightly" if variant == "full" else f"nightly-{variant}"
                return (f"time Name: docker.io/***/filewizard:{tag}\n"
                        f"time MediaType: application/vnd.oci.image.index.v1+json\n"
                        f"time Digest: {refs[variant].split('@')[1]}")
            if args[-1].endswith("/jobs"):
                return {"jobs": jobs}
            return {"path": ".github/workflows/docker-publish.yml", "head_sha": REVISION,
                    "head_branch": "nightly", "event": "workflow_dispatch", "conclusion": "success"}
        if args[:2] == ("git", "ls-remote"):
            return "b" * 40 + "\trefs/heads/main"
        if args[:2] == ("git", "merge-base"):
            assert args[2:] == ("--is-ancestor", "b" * 40, REVISION)
            return ""
        if args[:2] == ("git", "push"):
            actions.append(args)
            return ""
        if args[3] == "create":
            actions.append(args)
            for tag in args[5:-1:2]:
                tags[tag] = args[-1]
            return ""
        assert args[3] == "inspect"
        if args[4] in tags:
            return {"digest": tags[args[4]].split("@")[1]}
        variant = next(key for key, ref in refs.items() if args[4] == ref)
        config = {"Labels": {"org.opencontainers.image.revision": REVISION},
                  "Env": [f"FILEWIZARD_VARIANT={variant}", f"FILEWIZARD_VERSION=nightly-{REVISION[:7]}"]}
        if variant == "cuda":
            return {"config": config, "os": "linux", "architecture": "amd64"}
        return {platform: {"config": config} for platform in ("linux/amd64", "linux/arm64")}

    def command(args, **kwargs):
        result = fake_run(*args)
        return result if isinstance(result, str) else json.dumps(result)

    monkeypatch.setattr(subprocess, "check_output", command)
    return namespace["promote"], jobs, actions, tags, refs


def test_preview_is_read_only(release):
    promote, _, actions, _, _ = release
    promote(123, False)
    assert not actions


def test_missing_publication_stops_before_writes(release):
    promote, jobs, actions, _, _ = release
    jobs[-1]["conclusion"] = "skipped"
    with pytest.raises(ValueError, match="cuda"):
        promote(123, True)
    assert not actions


def test_promote_pins_exact_commit_and_manifests(release):
    promote, _, actions, tags, refs = release
    promote(123, True)
    assert actions[0] == ("git", "push", "--no-follow-tags", "origin", f"{REVISION}:refs/heads/main")
    assert tags == {
        "loredcast/filewizard:latest": refs["full"], "loredcast/filewizard:small": refs["small"],
        "loredcast/filewizard:cuda": refs["cuda"], "loredcast/filewizard:latest-cuda": refs["cuda"],
    }


def test_wrong_revision_on_last_variant_blocks_all_writes(release, monkeypatch):
    promote, _, actions, _, refs = release
    original = subprocess.check_output

    def stale_image(args, **kwargs):
        output = original(args, **kwargs)
        return output.replace(REVISION, "f" * 40) if refs["cuda"] in args else output

    monkeypatch.setattr(subprocess, "check_output", stale_image)
    with pytest.raises(ValueError, match="cuda"):
        promote(123, True)
    assert not actions


@pytest.mark.parametrize("failure", ["merge-base", "push"])
def test_git_rejection_prevents_docker_writes(release, monkeypatch, failure):
    promote, _, actions, _, _ = release
    original = subprocess.check_output

    def reject_git(args, **kwargs):
        if args[:2] == ("git", failure):
            raise subprocess.CalledProcessError(1, args)
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", reject_git)
    with pytest.raises(subprocess.CalledProcessError):
        promote(123, True)
    assert not actions
