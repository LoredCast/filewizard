# Docker images

## Variants and tags

| Variant | Tags | Platforms | Contents |
|---|---|---|---|
| full | `latest`, `X.Y.Z`, `X.Y`, `X.Y-latest` | linux/amd64, linux/arm64 | All converters incl. TeX (Pandoc → PDF), Inkscape, Docling, Whisper, OCR, TTS |
| small | `small`, `X.Y.Z-small`, `X.Y-small` | linux/amd64, linux/arm64 | Without TeX, Inkscape, Docling and Kokoro TTS (keeps Piper TTS) |
| cuda | `cuda`, `latest-cuda`, `X.Y.Z-cuda`, `X.Y-cuda` | linux/amd64 | Full image that transcribes on an NVIDIA GPU |

`edge`, `edge-small` and `edge-cuda` are test builds, published only when the workflow is run manually with *push*.

## Running

Use [`docker-compose.yml`](../docker-compose.yml) as a starting point:

| Mount | Purpose |
|---|---|
| `/app/config` | `settings.yml` (created from the defaults on first start) and the generated session key |
| `/app/data` | Job history database |
| `/app/models` | Downloaded Whisper and TTS models; mounting it avoids re-downloading them after updates |
| `/app/uploads` | Uploaded files while they are processed |
| `/app/processed` | Results |

The app runs as an unprivileged user. `PUID`/`PGID` (default `1000`/`1000`, Unraid: `99`/`100`) choose its user and group; on start the container gives that user ownership of the mounted folders. You can also start the container with `--user UID:GID`, in which case the folders must already be writable for that user.

### NVIDIA GPU (`cuda` image)

Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and give the container the GPU (see the `deploy` section in `docker-compose.yml`, or `--gpus all`). The image uses the GPU for transcription when one is available and falls back to the CPU otherwise (`TRANSCRIPTION_DEVICE=auto`). It ships the CUDA 12 libraries it needs, so any driver with CUDA 12 support (version 525 or newer) works. Check the GPU is visible:

```bash
docker compose exec web python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"
```

### Qwen3-TTS

FileWizard does not contain Qwen3-TTS: its Python package needs a Transformers version that conflicts with Docling, and it wants a GPU. It can use a server with an OpenAI-style speech API instead, e.g. [vLLM-Omni](https://docs.vllm.ai/projects/vllm-omni/en/stable/serving/speech_api/):

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni --port 8091
```

Then set the address in `config/settings.yml`; the voices appear in the list after a reload:

```yaml
tts_settings:
  qwen3:
    base_url: "http://qwen-tts:8091/v1"  # as reachable from the FileWizard container
    model: "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
```

If the server wants an API key, pass it as the environment variable `QWEN3_TTS_API_KEY`. The text of the documents is sent to this server, so use one you trust.

### Unraid

Templates are in [`unraid/`](../unraid): `filewizard.xml` and `filewizard-cuda.xml` (needs the Nvidia Driver plugin).

## Pandoc to PDF

Pandoc makes PDFs with TeX, and TeX documents can read files. File Wizard therefore runs both in a sandbox that needs Landlock, a feature of the Linux kernel (5.13 or newer; Docker from September 2022 or later). Without it, Pandoc → PDF is refused; all other conversions work.

To see whether it is available, run this on the Docker host or in the container:

```sh
python3 -c "import ctypes, os; r = ctypes.CDLL(None, use_errno=True).syscall(444, None, 0, 1); print('available' if r > 0 else os.strerror(ctypes.get_errno()))"
```

- *Operation not supported*: the kernel has Landlock, but it is switched off. Add `landlock` to the kernel's list of security modules: take the output of `cat /sys/kernel/security/lsm` and boot with the parameter `lsm=landlock,<that list>`. LXC containers use the kernel of their host, so this has to be done on the Proxmox server itself.
- *Function not implemented* or *Operation not permitted*: the kernel or Docker is too old.
- If everyone who can upload is trusted, set `ALLOW_UNSANDBOXED_TEX=true` instead. Documents can then read the server's files, including its settings and other users' uploads.

## Upgrading from 0.4

Your existing `docker-compose.yml`, `settings.yml` and mounted folders keep working; `docker compose pull && docker compose up -d` is enough. Things to know:

- **Folder ownership:** 0.4 ran as root. On the first start, 0.5 hands the mounted folders to `PUID`/`PGID` (default `1000:1000`). Set them to the user that should own the files on the host (Unraid: `99`/`100`). On storage that refuses ownership changes (some NFS/SMB shares) the log shows a warning; the folders then have to be writable for that user, otherwise the container stops with an error naming the folder.
- **Job history:** 0.4 kept it inside the container, so every update lost it. Add the `/app/data` volume (and `/app/models`, so downloaded models survive updates too). To carry the current history over, copy it out of the old container *before* updating:
  ```bash
  mkdir -p data && docker compose cp web:/app/jobs.db ./data/jobs.db   # "web": the service name in docker-compose.yml
  ```
  Then add `- ./data:/app/data` and `- ./models:/app/models` under `volumes:` and update. Result files in the processed folder are kept either way.
- **Settings:** `settings.yml` is used as is; new options take their defaults. Customised conversion commands keep working but are read-only on the settings page (edit the file, or set `ALLOW_COMMAND_EDITS=true`).
- **Reverse proxy:** 0.5 rejects state-changing requests from other origins. If uploads fail with *403* behind a proxy, forward the original `Host` header, or set `app_public_url` in the settings or `CSRF_TRUSTED_ORIGINS`.
- **Login (OIDC):** `SECRET_KEY` is optional now (generated and stored in `config/.secret_key`). `allowed_users`/`allowed_domains` in `auth_settings` restrict who may log in; an account whose e-mail the provider marks as unverified (`email_verified: false`) is not treated as an admin.
- **Image tags:** `latest` (full) and `small` keep their meaning; if you pinned `0.4-latest`, switch to `0.5-latest` or `0.5`. The GPU image is `cuda` (was `0.3-cuda`). The old build targets (`full-final`, `small-final`) are gone: remove the `build:` section, or build with the `VARIANT` argument (see *Building locally*).
- **Converter versions:** the image is based on Ubuntu 24.04 LTS instead of Debian 13, so some converters are older releases (e.g. LibreOffice 24.2, Tesseract 5.3).

Going back: set the image to `loredcast/filewizard:0.4-latest`. 0.4 can still read the files and settings written by 0.5.

## Building locally

```bash
docker buildx build -t filewizard:local .                                   # full
docker buildx build --build-arg VARIANT=small -t filewizard:small .
docker buildx build --build-arg VARIANT=cuda --platform linux/amd64 -t filewizard:cuda .
docker/smoke-test.sh filewizard:local                                       # quick check
```

Or `docker compose build` with `VARIANT` set in `docker-compose.yml`.

Behind a proxy that inspects TLS, pass its CA certificate as a build secret; it is only used during the build and not stored in the image:

```bash
docker buildx build --secret id=build_ca,src=/path/to/proxy-ca.crt -t filewizard:local .
```

| Build argument | Default | Purpose |
|---|---|---|
| `VARIANT` | `full` | `full`, `small` or `cuda` |
| `TESSERACT_LANGS` | `eng deu fra spa ita por nld pol` | OCR language packs ([Tesseract codes](https://tesseract-ocr.github.io/tessdoc/Data-Files-in-different-versions.html)), or `all` (several hundred MB) |
| `UBUNTU_SNAPSHOT` | a fixed date | Ubuntu archive snapshot for amd64 packages; empty uses the current archive |
| `TORCH_INDEX_URL` | PyTorch CPU index | Where the CPU build of PyTorch (for Docling) comes from |
| `VERSION` | `dev` | Shown in `/health` and the image label |
| `SOURCE_DATE_EPOCH` | `0` | Timestamp for files created during the build; CI uses the commit time |

## Publishing to Docker Hub

Release either from your own machine with [`scripts/docker-release.sh`](../scripts/docker-release.sh) or with the GitHub workflow. Both publish the same tags; use one of them per release.

### From your machine

You need Docker with buildx (Docker Desktop, or Docker Engine with the buildx plugin), push access to the Docker Hub repository and around 40 GB of free disk space for the build cache (`docker buildx prune --builder filewizard` frees it afterwards). The script builds for amd64 and arm64. Docker Desktop can build the other architecture out of the box; on a Linux amd64 machine, install QEMU emulation first (again after a reboot):

```bash
docker run --privileged --rm tonistiigi/binfmt --install arm64
```

Building under emulation is slow: expect one to two hours for the arm64 images.

1. **Log in:** `docker login` (with a Docker Hub access token as password).
2. **Optional quick check** before the long build, for your own platform only:
   ```bash
   docker buildx build --build-arg VARIANT=small -t filewizard:small --load .
   docker/smoke-test.sh filewizard:small
   ```
3. **Build and push test images.** This builds all variants for all platforms and pushes them as `test`, `test-small` and `test-cuda`:
   ```bash
   scripts/docker-release.sh test 0.5.0
   ```
4. **Try the test images.** Pull first, so no older local copy is used:
   ```bash
   for tag in test test-small test-cuda; do
       docker pull loredcast/filewizard:$tag && docker/smoke-test.sh loredcast/filewizard:$tag
   done
   # the arm64 image, emulated:
   docker pull --platform linux/arm64 loredcast/filewizard:test-small
   DOCKER_DEFAULT_PLATFORM=linux/arm64 docker/smoke-test.sh loredcast/filewizard:test-small
   ```
   Also try them where they will run: point `image:` in your `docker-compose.yml` at `loredcast/filewizard:test` (or on Unraid, the repository field) and `docker compose pull && docker compose up -d`.
5. **Release:** give the tested images their release tags. Nothing is rebuilt, so the release is exactly what you tested; this takes seconds:
   ```bash
   scripts/docker-release.sh promote 0.5.0
   docker buildx imagetools inspect loredcast/filewizard:0.5.0
   ```
   This publishes `0.5.0`, `0.5`, `0.5-latest`, `latest`, `0.5.0-small`, `0.5-small`, `small`, `0.5.0-cuda`, `0.5-cuda`, `cuda` and `latest-cuda`. `scripts/docker-release.sh tags 0.5.0` lists them without publishing.
6. **Tag the commit and publish the GitHub release** with the notes from [CHANGELOG.md](../CHANGELOG.md):
   ```bash
   git tag 0.5.0 && git push origin 0.5.0
   ```
   The tag also starts the workflow below. Without the Docker Hub secrets in the repository it only builds and tests the images; with them, it would publish its own build under the same tags.

**A release for amd64 only** (e.g. when arm64 can't be built or tested): build with `PLATFORMS=linux/amd64` and promote with `KEEP_PLATFORMS_FROM` set to the previous release. The moving tags (`latest`, `small`, `0.5`, ...) then keep that release's arm64 images, so they don't break on arm64; the new version tag is amd64 only:

```bash
PLATFORMS=linux/amd64 TEST_TAG=nightly scripts/docker-release.sh test 0.5.2
TEST_TAG=nightly KEEP_PLATFORMS_FROM=0.5.1 scripts/docker-release.sh promote 0.5.2
```

Settings (environment variables): `IMAGE` (another repository, default `loredcast/filewizard`), `KEEP_PLATFORMS_FROM` (see above), `VARIANTS` (default `full small cuda`), `PLATFORMS` (default `linux/amd64,linux/arm64`), `BUILDER` (default `filewizard`, created if missing), `BUILD_FLAGS` (extra `docker buildx build` flags, e.g. `--no-cache` or `--secret id=build_ca,src=...`) and `TEST_TAG` (default `test`: the tag the test step pushes and promote reads; `TEST_TAG=nightly` publishes `nightly`, `nightly-small` and `nightly-cuda` and leaves the `test` images alone). For example, a quick test of the small amd64 image only: `VARIANTS=small PLATFORMS=linux/amd64 scripts/docker-release.sh test 0.5.0`. The `test` tags stay on Docker Hub until the next test build replaces them; delete them on the repository's *Tags* page if you like.

### With GitHub Actions

The workflow [`.github/workflows/docker-publish.yml`](../.github/workflows/docker-publish.yml) builds every variant on native amd64 and arm64 GitHub runners (no emulation, so it is faster), smoke-tests each image and publishes the multi-arch tags.

One-time setup:

1. On Docker Hub, create an access token with *Read & Write* scope (Account settings → Personal access tokens).
2. In the GitHub repository, add the secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` (Settings → Secrets and variables → Actions). To publish to a repository other than `loredcast/filewizard`, add the variable `DOCKERHUB_IMAGE`.

Releasing a version:

```bash
git tag 0.5.0
git push origin 0.5.0
```

`v0.5.0` and `0.5` work as tag names too. The workflow runs the `pytest` suite first, then builds and smoke-tests each image and publishes the same tags as `scripts/docker-release.sh promote`; a pre-release tag such as `0.5.4-rc1` only gets its version tags. Progress is visible in the *Actions* tab; afterwards check the result with `docker buildx imagetools inspect loredcast/filewizard:0.5.4`. *Run workflow* on the Actions page builds selected (or all) variants and optionally publishes them under a chosen tag prefix (default `edge`, giving `edge`, `edge-small` and `edge-cuda`) for testing without a tag. Pull requests that change the app or image run `pytest` and smoke-test the small image.

### Promote a tested nightly

Run **Docker image** on branch `nightly` with `push=true`, `tag=nightly` and `variants=all`. GitHub builds and publishes the images on its runners. Save the run ID from the Actions URL. After the run succeeds, preview the exact images from a checkout containing the tested commit. Replace the example ID with your run ID.

```bash
scripts/promote-nightly.py 52347755162
```

The preview prints immutable image references for `nightly`, `nightly-small` and `nightly-cuda`. Use the corresponding `loredcast/filewizard@sha256:…` reference for your production test. Keep your previous digest for rollback. The command needs Python 3, Git, an authenticated GitHub CLI with access to the run logs, and Docker Buildx. For promotion, sign in with `docker login` and use a Git account allowed to push to `origin/main`.

After testing and reviewing the separate CI audit, apply the promotion with the same run ID.

```bash
scripts/promote-nightly.py 52347755162 --apply
```

The command reads the first attempt's publication logs and checks every platform's commit and variant before writing. It fast-forwards `origin/main` to that commit, then copies the manifests by digest to `latest`, `small`, `cuda` and `latest-cuda`. Your working branch stays where it is. The images retain their `nightly-<short SHA>` version in `/health`. Numeric Docker and Git tags stay untouched. Pushing a numeric Git tag triggers a separate build.

Git and Docker Hub update separately. If a registry operation fails after the Git push, correct the issue and repeat the same command. If the run logs expire or main has diverged, the script stops before publishing.

## Reproducible builds

Rebuilding the same commit produces the same software:

- Base images are pinned by digest (`UBUNTU_IMAGE`, `BOOTSTRAP_CA_IMAGE` in the Dockerfile).
- Ubuntu packages come from a dated snapshot of the archive (`UBUNTU_SNAPSHOT`, [snapshot.ubuntu.com](https://snapshot.ubuntu.com)). This applies to amd64; Canonical offers no public snapshots of the arm64 ports archive, so arm64 builds install the package versions current at build time. If the snapshot service is unavailable (it occasionally throttles or returns 503), the build retries and then falls back to the live amd64 archive with a warning in the build log, so that release builds are not blocked.
- Python packages are installed from lock files in [`locks/`](../locks) with pinned versions and SHA-256 hashes, wheels only. PyTorch (CPU build, from the PyTorch index) is pinned by version in `locks/torch-cpu.txt`.
- Timestamps written during the build follow `SOURCE_DATE_EPOCH`, and `rewrite-timestamp=true` normalises file times in the layers.

To check, build twice without cache and compare the image digests:

```bash
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
for i in 1 2; do
    docker buildx build --no-cache --platform linux/amd64 --build-arg VARIANT=small --build-arg SOURCE_DATE_EPOCH \
        --output type=oci,dest=build-$i.tar,rewrite-timestamp=true .
done
tar -xOf build-1.tar index.json; echo; tar -xOf build-2.tar index.json
```

### Updating dependencies

[`scripts/update-deps.sh`](../scripts/update-deps.sh) does the updates on your machine; nothing is committed or pushed. It needs `uv` (`pip install uv`), and Docker for `base` and `build`.

```bash
scripts/update-deps.sh audit        # known vulnerabilities in locks/*.txt (exit code 1 if any)
scripts/update-deps.sh all          # = base + calibre + security:
#   base      newest ubuntu/alpine base image digests and today's Ubuntu snapshot (Ubuntu security fixes)
#   calibre   the latest official Calibre build, pinned with checksums in docker/versions.env
#   security  upgrades the Python packages that have advisories, then audits again
git diff --stat                     # review
scripts/update-deps.sh build        # builds small, full and cuda locally and smoke-tests each
TEST_TAG=nightly scripts/docker-release.sh test 0.5.2    # optional: publish for testing
```

The steps also run on their own:

- **Python packages:** `security` upgrades each vulnerable package to the newest release of the same major version that fixes it (a new major version only when the fix needs one, e.g. Pillow 13), plus whatever the new versions require; all other pins stay. `python pillow docling` upgrades the named packages, `python` alone upgrades everything. After editing `requirements*.txt`, run `scripts/lock-requirements.sh`, which keeps existing pins and accepts `uv pip compile` options (`-P pkg`, `--upgrade`). Locks resolve for Python 3.12 and are checked to install from wheels on amd64 and arm64.
- **Calibre:** with an empty `CALIBRE_VERSION` in [`docker/versions.env`](../docker/versions.env) the image uses Ubuntu's `calibre` package (7.6.0, with Qt WebEngine 6.4). `calibre [VERSION]` switches to the official build from Calibre's GitHub releases, which bundles a current Qt: it downloads the amd64 and arm64 archives once to record their SHA-256 checksums, and the image build refuses archives that don't match. The smoke test converts HTML to PDF with Calibre, which exercises its Qt WebEngine.
- **Ubuntu packages and base images:** `base [SNAPSHOT]` sets `UBUNTU_SNAPSHOT` (default: today) and the `UBUNTU_IMAGE`/`BOOTSTRAP_CA_IMAGE` digests in the Dockerfile. The build also upgrades the packages already in the base image from that snapshot. arm64 builds use the current ports archive (see above), so they get Ubuntu's latest fixes whenever they are built.

## Troubleshooting

- **The container exits with "… is not writable for user …"** (or permission errors in the log): set `PUID`/`PGID` to the owner of the folder on the host, or fix the ownership.
- **A converter runs out of memory:** converter processes are limited to 4 GB of memory each; raise `CHILD_MEMORY_LIMIT_MB` (`0` = no limit).
- **Behind a reverse proxy, uploads fail with 403:** forward the original `Host` header, or set `app_public_url` in the settings or `CSRF_TRUSTED_ORIGINS`.
