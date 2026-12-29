#!/usr/bin/env python3
"""Preview or promote the exact manifests from a successful nightly Docker workflow."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "loredcast/filewizard"
TARGETS = {"full": ("latest",), "small": ("small",), "cuda": ("cuda", "latest-cuda")}


def run(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def api(path):
    return json.loads(run("gh", "api", f"repos/{{owner}}/{{repo}}/actions/{path}"))


def published_images(run_id):
    info = api(f"runs/{run_id}")
    revision = info["head_sha"]
    if (info["path"] != ".github/workflows/docker-publish.yml" or info["event"] != "workflow_dispatch"
            or info["head_branch"] != "nightly" or info["conclusion"] != "success"
            or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Expected a successful manual Docker image run on nightly.")

    # Use the first attempt explicitly. A later re-run can build different images at the same SHA.
    jobs = api(f"runs/{run_id}/attempts/1/jobs")["jobs"]
    completed = {job["name"]: job["id"] for job in jobs if job["conclusion"] == "success"}
    images = {}
    for variant in TARGETS:
        job = completed.get(f"publish ({variant})")
        if not job:
            raise ValueError(f"Missing successful {variant} publication in the first attempt.")
        log = run("gh", "api", "--allow-escape-sequences", f"repos/{{owner}}/{{repo}}/actions/jobs/{job}/logs")
        tag = "nightly" if variant == "full" else f"nightly-{variant}"
        # The Actions log masks the Docker Hub username as ***.
        pattern = (
            rf"^\S+ Name: +docker\.io/(?:loredcast|\*{{3}})/filewizard:{tag} *\n"
            r"(?:\S+ MediaType: +\S+ *\n)?"
            r"\S+ Digest: +(sha256:[0-9a-f]{64}) *$"
        )
        matches = re.findall(pattern, log, re.MULTILINE)
        if len(matches) != 1:
            raise ValueError(f"Cannot identify a unique published digest for {tag}.")
        images[variant] = f"{IMAGE}@{matches[0]}"
    return revision, images


def inspect(ref, field):
    return json.loads(run("docker", "buildx", "imagetools", "inspect", ref, "--format", "{{json ." + field + "}}"))


def verify_image(ref, variant, revision):
    configs = inspect(ref, "Image")
    if "config" in configs:  # Buildx unwraps single-platform images.
        configs = {f"{configs['os']}/{configs['architecture']}": configs}
    expected = {"linux/amd64"} if variant == "cuda" else {"linux/amd64", "linux/arm64"}
    if set(configs) != expected:
        raise ValueError(f"Unexpected {variant} platforms: {list(configs)}")
    for platform, image in configs.items():
        config = image["config"]
        if (config["Labels"].get("org.opencontainers.image.revision") != revision
                or f"FILEWIZARD_VARIANT={variant}" not in config["Env"]
                or f"FILEWIZARD_VERSION=nightly-{revision[:7]}" not in config["Env"]):
            raise ValueError(f"Unexpected {variant} image metadata for {platform}.")


def promote(run_id, apply):
    revision, images = published_images(run_id)
    main = run("git", "ls-remote", "--exit-code", "origin", "refs/heads/main").split()[0]
    if main != revision:
        run("git", "merge-base", "--is-ancestor", main, revision)
    print(f"Tested commit {revision}")
    print(f"origin/main: {main[:7]} -> {revision[:7]}")
    for variant, ref in images.items():
        verify_image(ref, variant, revision)
        print(f"{ref} -> {', '.join(TARGETS[variant])}", flush=True)
    if not apply:
        print("Preview only. No changes made.")
        return

    if main != revision:
        # A normal push also refuses a concurrent divergent update. Never push a release tag.
        run("git", "push", "--no-follow-tags", "origin", f"{revision}:refs/heads/main")
    for variant, ref in images.items():
        tags = [f"{IMAGE}:{name}" for name in TARGETS[variant]]
        flags = [arg for tag in tags for arg in ("--tag", tag)]
        run("docker", "buildx", "imagetools", "create", *flags, ref)
        for tag in tags:
            if inspect(tag, "Manifest")["digest"] != ref.split("@")[1]:
                raise ValueError(f"Digest verification failed for {tag}.")
            print(f"Verified {tag}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int, help="GitHub Actions Docker image run ID")
    parser.add_argument("--apply", action="store_true", help="fast-forward origin/main and update stable Docker tags (default is a read-only preview)")
    args = parser.parse_args()
    try:
        promote(args.run_id, args.apply)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Promotion stopped: {error}")
