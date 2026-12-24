# Changelog

## 0.6.0

Pipelines, PDF tools, audiobooks, transcription of links, previews and a history that works on phones. This version also fixes a security problem: updating is recommended for everyone, and urgent if people you don't fully trust can upload files.

### Updating

`docker compose pull && docker compose up -d` works with your existing compose file, settings and job history; there is nothing to convert. The database gets a few new columns on the first start, which 0.5.4 ignores, so going back is possible.

Please check these points first:

- **You use Pandoc to make PDFs:** this now needs Landlock, a security feature of the Linux kernel (5.13 or newer, and a Docker release from September 2022 or later). It is on in most distributions, but often off on Proxmox hosts with Docker in an LXC container. Without it these conversions are refused with an explanation; LibreOffice and Calibre still make PDFs. [How to check it and switch it on](docs/docker.md#pandoc-to-pdf). `ALLOW_UNSANDBOXED_TEX=true` allows them without Landlock, if you trust everyone who can upload.
- **People you don't trust could upload files:** replace the secrets after updating. Delete `config/.secret_key` (or change `SECRET_KEY`), and change the OIDC client secret and webhook token. Everyone has to log in again.
- **You changed the Pandoc command:** give files it uses as absolute paths, such as `--reference-doc=/app/config/reference.docx`. Pandoc no longer downloads images that a document links to; they are left out or stay links.
- **You use webhooks:** allowed callback URLs now have to match in scheme, host and port, and in whole path segments (`https://n8n.example.com/hook` no longer allows `/hook-other`). Redirects are not followed.
- **You use the API:** login and API requests are limited per IP address (`RATE_LIMIT_AUTH_PER_MIN`, 30, and `RATE_LIMIT_API_PER_MIN`, 120; `0` turns a limit off). Uploads are refused with `507` when less than `MIN_FREE_DISK_MB` (512) is free. `processed_filepath` is now only the file name, not the path on the server.
- **You use Kokoro for other languages than English:** your `config/settings.yml` keeps its old command, which ignores the language. Add `--lang {lang}` to `tts_settings.kokoro.command_template`.

### Security

- **Documents converted with Pandoc could read files on the server.** A prepared document (`.rst`, `.org`, `.tex`, `.md`, ...) could copy any file the app can read into the converted file, including its settings, session key and other users' uploads. Pandoc now always runs with `--sandbox`. Pandoc and the TeX engine it uses for PDFs can also open only their own job's files (Landlock), no longer receive the app's environment variables, and can't make requests.
- **Pandoc 3.9** (was Ubuntu's 3.1.3), from the `pypandoc_binary` package.
- **Python packages** with published advisories: filelock 4.7.0, pypdf 7.4.2, soupsieve 4.1.6 and, in the full and `cuda` images, transformers 5.27.1.
- Stricter webhook addresses, request limits and a check for free disk space (see *Updating*).

### Pipelines, PDF tools and previews

- **Pipelines:** the → button in the history uses the result of a task as the input of another one. It also works while the first task is still waiting or running: the next step starts when the file is ready, and can be followed by more steps. Results that are ZIP files are processed file by file.
- **PDF tools:** merge PDFs and rearrange, rotate or remove their pages in a page editor; split, rotate or compress whole files.
- **Split text:** divides a long TXT or MD file into a number of files of about the same length, cutting at headings, paragraphs or sentences.
- **Previews:** results open in the browser: text (which can be corrected and saved), PDF pages, images, audio and video.
- **Voice samples:** the ▶ button next to the voice plays a short sentence. A voice that is used for the first time is downloaded.
- API: `POST /api/v1/jobs/{id}/next`, `POST /api/v1/pdf/edit`, `GET /api/v1/tts-voices/sample`, `GET /preview/{id}`, and the tasks `pdf` and `split_text` for chunked uploads.

### Web interface

- **Phones:** the history fits on the screen: file names and tasks take up to two lines, the status is an icon, and next to the download button a ⋮ menu has the preview, the next task and the details. The rows are half as high. Dialogs, the settings page and the line at the bottom fit small screens, too.
- Tapping a file name shows the details of a task; "Error" shows the whole error message.
- The buttons to delete and download selected tasks appear once something is selected, and stay in view while scrolling.
- **Search and filters:** find jobs by file name, status or task, and load older ones with *Load More*. API: `q`, `status`, `task_type`, `offset` and `limit` on `GET /jobs`, with `X-Has-More` in the response.
- Files dropped on the page offer the same choices as the form: OCR languages, and the model, language and timestamps of a transcription. The last choices are remembered in the browser.

### Text-to-speech

- **Audiobooks:** besides WAV, speech can be saved as MP3 or as an M4B audiobook, with chapter marks, title, author and cover.
- **EPUB and Markdown:** chapters follow the table of contents of an EPUB or the headings of a Markdown file. Footnotes, page numbers, scripts and code blocks are not read aloud, and formatting characters no longer end up in the speech. PDF files work with every engine, too. In ZIP batches, files without text are skipped.
- **Skipping:** choose characters that are not read, and chapters by number, range or title (`1-3, 7, Appendix`). Cover, table of contents, copyright page and index are skipped by default.
- **New engines:** [Phonon](https://github.com/gradium-ai/xn-ptts), a small model that runs on the CPU (in all images), and Qwen3-TTS through a server you run yourself ([docs](docs/docker.md#qwen3-tts)).
- Long texts show their progress and can be cancelled while they are being spoken.
- Fixed: the Piper settings (length scale, noise scale, noise W) had no effect with current Piper versions.
- Fixed: the Kokoro language was ignored. An existing `config/settings.yml` needs a small change (see *Updating*).
- API: `/api/v1/process` accepts `.md`, `.markdown`, `.epub` and `.pdf` for text-to-speech, and the fields `tts_format`, `skip_characters`, `skip_chapters` and `skip_front_matter`.

### Transcription

- **Links:** transcribe YouTube videos, podcast episodes or feeds (newest episode) and media files from a link, in the browser or with `POST /api/v1/transcribe-url`. Downloads can only reach public addresses, follow the upload size limit, and can be limited in length or turned off (`url_import_settings`). They connect directly, not through an `HTTPS_PROXY`.
- **Language:** choose the language of a recording instead of having it detected, in the browser or as `language` in the API.

### Login and API

- **API keys:** create and revoke personal keys (`fw_...`) on the settings page for scripts and tools such as n8n. They are sent as `Authorization: Bearer fw_...` or `X-API-Key: fw_...`, stored only as hashes, and stop working when their owner may no longer log in.
- **Test OIDC Connection** on the settings page checks the address of an identity provider before it is saved.
- The login page explains what went wrong, for example when OIDC is not set up.
- Fixed: `/api/authz/forward-auth` answers `200` with `X-Auth-User` for people who are already logged in, instead of sending them to the login again.
- Fixed: `/api/v1/tts-voices` accepts bearer tokens and API keys.
- Fixed: download links in webhooks keep the subpath of an installation, and work when `app_public_url` is empty.

### Maintenance

- The job database uses write-ahead logging, so the web app and the worker get in each other's way less. Times in the API are always valid UTC times.
- Building the images works again: Calibre is downloaded from its own server when GitHub no longer has the pinned release.
- New packages: `ptts` (Phonon), `yt-dlp` with `deno` (the JavaScript runtime YouTube needs), `markdown-it-py`. The images grow by about 150 MB (uncompressed).
- `main.py` is split up: database, webhooks and the routes for login, jobs, settings and API keys are now in `filewizard/`. More tests cover them.

## 0.5.4

### OIDC & Authentication

- **PKCE (`S256`) enabled by default** on OIDC login and forward-auth ([#33](https://github.com/LoredCast/filewizard/issues/33)), configurable via `auth_settings.oidc_pkce` (and the *Use PKCE (S256)* toggle on `/settings`). Changing OIDC settings now takes effect across workers without restarting.
- **Public OIDC clients supported:** `oidc_client_secret` is optional when PKCE is enabled (and placeholder example URLs in `settings.default.yml` are now blank by default).
- **Smaller session cookies:** only the user claims FileWizard uses (`sub`, `name`, `email`, `email_verified`) are stored in the session cookie and page config, and oversized `id_token` values are omitted instead of pushing the cookie past browser 4 KB limits. Login also falls back to `id_token` claims if a provider omits `userinfo_endpoint`.
- **`app_public_url` for OIDC callbacks:** `/login`, `/api/authz/forward-auth`, and `/logout` now use `app_settings.app_public_url` when set, fixing redirect/logout URI mismatches behind reverse proxies.
- **API bearer tokens:** `/download/batch`, `/download/zip-batch/{job_id}`, and `/api/v1/supported-formats/{file_extension}` now accept OIDC bearer tokens like the other job/download endpoints.

### Maintenance & CI/CD

- **Smaller & faster Docker images:** moved `kokoro-tts` (and 46 transitive packages including `llvmlite`, `numba`, `scipy`, `scikit-learn` and `pymupdf`) out of the `small` image (Piper TTS remains in `small`; Kokoro stays in `full` and `cuda`). Shared base apt layers across `small`/`full`/`cuda`, separated the Calibre download/install layer with retries and HTTP Range resume, skipped apt docs/manpages/non-English locales, trimmed `/opt/venv`, ran `python-deps` in parallel with system packages, and enabled BuildKit caching in GitHub Actions.
- **Automated test suite & CI:** added `pytest` tests in `tests/` (`requirements-test.txt`) covering OIDC/PKCE, CSRF/security headers, path/ZIP/command validation, and settings, run automatically on every push and PR via `.github/workflows/ci.yml` (plus weekly lockfile vulnerability audits).
- **Release workflow improvements:** `.github/workflows/docker-publish.yml` now gates Docker builds on `pytest`, runs the `small` image smoke test on app PRs too, and lets *Run workflow* choose a custom test tag and variant subset for native amd64 + arm64 builds.
- **Minimal code organization:** extracted pure security, OIDC auth, and settings validation helpers out of `main.py` into `filewizard/` (`security.py`, `auth.py`, `settings.py`).
- **Housekeeping:** updated the Dockerfile OCI license label to `GPL-3.0-only` (matching `LICENSE`), added `SECURITY.md`, and removed unused legacy `.old` / screenshot files.

## 0.5.2

A security update; upgrading is recommended for everyone. `docker compose pull && docker compose up -d` is all it takes.

The 0.5.2 images are for amd64 (x86-64) only. On arm64 (Raspberry Pi, Apple Silicon, ARM servers), `latest`, `small`, `0.5` and `0.5-latest` keep providing 0.5.1, so nothing breaks there, but those fixes are not in it yet.

### Security

- **Calibre 9.18.0** (was Ubuntu's 7.6.0): the official build with a current Qt WebEngine. The old one bundled a Brotli decoder affected by CVE-2026-111497, reachable by converting an EPUB or HTMLZ with a WOFF2 font ([#31](https://github.com/LoredCast/filewizard/issues/31)).
- **Ubuntu packages** from the archive of 2026-11-07, including the fixed system Brotli (1.1.0-2ubuntu0.1), and newer base images. Packages that came with the base image are now updated too.
- **Python packages** with published advisories: Pillow 13.0.0 (image decoding could take GBs of memory, among others), pypdf 6.21.4, Docling 2.148.0 ([#29](https://github.com/LoredCast/filewizard/pull/29), [#30](https://github.com/LoredCast/filewizard/pull/30)), Authlib 1.9.5, Werkzeug 3.1.9, filelock 4.2.9, certifi, joserfc, msgpack and setuptools. PyPDF2 is no longer installed.

### For maintainers

- `scripts/update-deps.sh` audits the lock files and applies security, Python, Calibre and base-image updates, then builds and smoke-tests the images locally. See [docs/docker.md](docs/docker.md#updating-dependencies).

## 0.5.1

### Faster

- The job history only fetches jobs that changed, polls less often while nothing changes, and pauses in background tabs.
- Jobs start within a second of being submitted (the background worker could take up to 10 s after a quiet spell).
- Image OCR runs Tesseract once per page instead of twice, and multi-page TIFFs no longer have to fit in memory. PDF OCR no longer reads the whole result to build its preview.
- Output formats for the chosen files appear instantly; with several files, only formats that work for all of them are offered.
- Up to 3 files upload at a time and the rest wait in a queue, so the first ones are processed sooner.
- Pages, scripts and job lists are compressed, and scripts and styles are cached by the browser until the next update.
- The TTS voice list no longer stalls the page (offline it could take ~90 s), is cached for all workers, and also lists voices that are already downloaded.
- "Download Selected as ZIP" streams to disk and skips re-compressing media, PDF and Office files.

### More reliable

- Jobs interrupted by a restart of the container or worker are marked as failed instead of staying "processing" forever.
- Upload chunks are retried after network errors; files that are too large, not allowed, or not valid for OCR are rejected before uploading. Uploads can be cancelled, and closing the tab mid-upload asks first.
- Webhook callbacks are retried after connection errors and 5xx responses.
- ZIP batches skip files the chosen converter does not accept instead of failing them, and big batches no longer push their own entry out of the history.
- The File Size column shows the output size as soon as a job finishes; cancelling shows immediately; "Clear History" stops running jobs.
- Leftover temporary files of interrupted uploads and conversions are cleaned up.

## 0.5.0

FileWizard 0.5 is about security, reliability and a rebuilt Docker image. The image now also runs on arm64 (Raspberry Pi 4/5, Apple Silicon, ARM servers), no longer runs as root, and the GPU image works again. Many conversions that failed in 0.4 now work. It also adds the most requested features from the issue tracker.

Upgrading is recommended for everyone, especially for instances reachable from the internet (see *Security*).

### Before you upgrade

`docker compose pull && docker compose up -d` works with your existing compose file and settings. The [upgrade notes](https://github.com/LoredCast/filewizard/blob/main/docs/docker.md#upgrading-from-04) explain the details. In short:

- **The app no longer runs as root.** On the first start, the container hands the mounted folders to `PUID`/`PGID` (default `1000`/`1000`, Unraid `99`/`100`). Set these to the user that should own the files.
- **Keep your job history:** 0.4 stored it inside the container. To take it along, copy it out *before* updating, then mount `/app/data` (and `/app/models`, so downloaded models survive updates):
  ```bash
  mkdir -p data && docker compose cp web:/app/jobs.db ./data/jobs.db
  ```
- **Behind a reverse proxy:** requests from other origins are now rejected. If uploads fail with *403*, forward the original `Host` header, or set `app_public_url` in the settings or the `CSRF_TRUSTED_ORIGINS` variable.
- **Settings page:** with OIDC login it is only available to admins (`admin_users`). Conversion commands are read-only there; edit `settings.yml` or set `ALLOW_COMMAND_EDITS=true`.
- **Using the API from a web page on another domain** now needs that origin in `ALLOWED_ORIGINS`. Scripts and tools such as curl or n8n are not affected.
- **Image tags:** `latest` and `small` keep their meaning, and `0.5-latest` follows the old `0.4-latest` naming. The GPU image is now `cuda` (was `0.3-cuda`).
- The image is based on Ubuntu 24.04 LTS instead of Debian, so some converters are older releases (e.g. LibreOffice 24.2, Pandoc 3.1.3, Tesseract 5.3) and output can differ slightly.

### New

- **arm64 images** for `latest` and `small` ([#14](https://github.com/LoredCast/filewizard/issues/14), [#18](https://github.com/LoredCast/filewizard/issues/18)).
- **Working NVIDIA GPU image** (`cuda`): transcribes on the GPU when the container has one and falls back to the CPU otherwise. It ships its own CUDA 12 libraries, so any driver from version 525 works.
- **Unraid templates** for the CPU and GPU images, see [`unraid/`](https://github.com/LoredCast/filewizard/tree/main/unraid) ([#5](https://github.com/LoredCast/filewizard/issues/5)).
- **OCR language selection** ([#26](https://github.com/LoredCast/filewizard/issues/26)): choose the language(s) per job next to *Start OCR*, and set a default in the settings. The image includes English, German, French, Spanish, Italian, Portuguese, Dutch and Polish; the `TESSERACT_LANGS` build argument adds more. The API accepts `ocr_language`.
- **Delete selected history items** ([#25](https://github.com/LoredCast/filewizard/issues/25)), including their files and, for ZIP batches, all sub-jobs. Running jobs are cancelled first.
- **Automatic cleanup:** `retention_days` deletes finished jobs and their files after the given number of days (off by default).
- **Conversion timeouts** can be changed per tool on the settings page ([#21](https://github.com/LoredCast/filewizard/issues/21)).
- **Restrict who may log in** with OIDC: `allowed_users` and `allowed_domains`.
- **SVG conversion** with rsvg-convert (to PNG, PDF, PS, EPS). cjxl (JPEG XL), cjpeg and potrace, which the settings listed but the image lacked, are now installed.
- Converters that are not installed are hidden in the UI and listed on the settings page, instead of failing when used.
- Whisper compute type `auto` (new default): picks the fastest type the CPU or GPU supports.
- Failed uploads say why (e.g. file too large) when you hover over the status.
- The web interface no longer loads anything from CDNs, so it also works without internet access.
- The container has a health check, and `/health` reports version and variant.
- New environment variables: `ALLOWED_HOSTS`, `CSRF_TRUSTED_ORIGINS`, `ALLOWED_ORIGINS`, `SESSION_COOKIE_SECURE`, `FRAME_ANCESTORS`, `ALLOW_COMMAND_EDITS`, `CHILD_CPU_LIMIT_SECONDS`, `CHILD_MEMORY_LIMIT_MB`, `STALE_UPLOAD_HOURS` (see the [README](https://github.com/LoredCast/filewizard/blob/main/README.md#security)) and `PUID`, `PGID` (see [docs/docker.md](https://github.com/LoredCast/filewizard/blob/main/docs/docker.md)).

### Security

- **With OIDC login, the settings page was reachable without logging in** and contained the OIDC client secret and the webhook token. It now requires an admin, and secrets are never sent to the browser. **If your instance was reachable by others, change the OIDC client secret at your identity provider and the webhook token.**
- Other websites could send requests to your instance through your browser (for example to change settings). Such cross-site requests are now rejected, and cross-origin API access is off unless allowed with `ALLOWED_ORIGINS`.
- File names shown in the job history could inject HTML and scripts into the page; all values are now escaped.
- Changing the programs that conversions run now needs `ALLOW_COMMAND_EDITS=true`; other settings only accept the fields the settings form has.
- Uploads: the size limit now also applies to chunked uploads (the way the web interface uploads), uploads of different users are kept apart, and ZIP files are limited in number of files and unpacked size.
- Whisper models and TTS voices are checked against the allowed ones.
- The container runs as an unprivileged user; converter processes have CPU and memory limits, and TeX shell escape is disabled.
- Security headers (Content Security Policy, frame protection, `nosniff`) and optional host name checking (`ALLOWED_HOSTS`).
- Admin rights and login restrictions ignore e-mail addresses the identity provider marks as unverified.

### Fixed

- LibreOffice conversions failed ([#16](https://github.com/LoredCast/filewizard/issues/16)).
- Conversions with a lot of console output (Calibre, ffmpeg, Docling) stalled and failed with "Conversion timed out" ([#21](https://github.com/LoredCast/filewizard/issues/21)).
- Calibre could not create PDFs in the container ([#9](https://github.com/LoredCast/filewizard/issues/9)).
- Logging out with Keycloak and other OIDC providers ([#20](https://github.com/LoredCast/filewizard/issues/20)).
- Without `SECRET_KEY`, OIDC login failed at random because every worker process made up its own session key. The key is now generated once and stored in `config/.secret_key`.
- *Cancel* now stops the running converter instead of letting it run until its timeout.
- Ghostscript PDF presets (screen, ebook, printer, prepress, PDF/A) were ignored.
- Pandoc conversions to plain text, Markdown and LaTeX failed.
- SoX "44k" presets produced 44000 Hz instead of 44100 Hz.
- Files with non-Latin names (e.g. `文件.pdf`) failed.
- ZIP batches could get stuck on "processing".
- Dropping a single file showed an empty format list; it now shows the formats available for that file type ([#23](https://github.com/LoredCast/filewizard/issues/23)).
- *Delete Processed Files* only covered the newest 100 jobs, and *Clear History* left the files behind.
- Settings changes now take effect in all worker processes right away.
- API: download links and status polling work with API tokens, webhooks fire for chunked API uploads, and tools with `_` in their id (e.g. `ghostscript_pdf`) are accepted.
- Whisper models stayed in memory for good; they are now unloaded when idle.
- `run.sh` no longer requires a `.env` file ([#13](https://github.com/LoredCast/filewizard/issues/13)).
- The app works with current Starlette releases; fresh installs failed to render pages.

### Docker image

| Image | Tags | Platforms |
|---|---|---|
| All tools | `latest`, `0.5.0`, `0.5`, `0.5-latest` | amd64, arm64 |
| Without TeX, Inkscape and Docling | `small`, `0.5.0-small`, `0.5-small` | amd64, arm64 |
| NVIDIA GPU | `cuda`, `latest-cuda`, `0.5.0-cuda`, `0.5-cuda` | amd64 |

- One Dockerfile for all variants. Builds are reproducible: base images pinned by digest, Ubuntu packages from a dated archive snapshot, Python packages from hash-pinned lock files.
- Job history, task queue and log live in `/app/data`, models in `/app/models`; both can be kept on volumes across updates.
- Building and publishing the images, from your own machine or with GitHub Actions, is described in [docs/docker.md](https://github.com/LoredCast/filewizard/blob/main/docs/docker.md).

Older releases: see the [GitHub releases](https://github.com/LoredCast/filewizard/releases).
