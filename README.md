# File Wizard

[![PayPal](https://img.shields.io/badge/PayPal-Donate-blue?logo=paypal&logoColor=white)](https://www.paypal.me/unterrikermanu)
[![Docker Pulls](https://img.shields.io/docker/pulls/loredcast/filewizard.svg)](https://hub.docker.com/r/loredcast/filewizard)
[![Docker Image Version](https://img.shields.io/docker/v/loredcast/filewizard?sort=semver)](https://hub.docker.com/r/loredcast/filewizard)

A self-hosted, browser-based utility for file conversion, OCR and audio transcription. It wraps common CLI and Python converters (FFmpeg, LibreOffice, Pandoc, ImageMagick, etc.), plus `faster-whisper` and Tesseract OCR. Supports 180+ formats out of the box, 700+ formats theoretically and much more can be configured and extended.

![Screenshot](screenshot.png)




## Features
- Convert between many file formats; extendable via `settings.yml` to add any CLI tool.
- OCR for PDFs and images (`tesseract` / `ocrmypdf`) in many languages, selectable per job.
- Audio/video transcription using Whisper models, from files or from YouTube, podcast and media links, with optional language pinning and SRT timestamps.
- Text-to-speech for text, Markdown, EPUB and PDF files with Piper, Kokoro (`latest` / `cuda`), [Phonon](https://github.com/gradium-ai/xn-ptts) or your own Qwen3-TTS server; output as WAV, MP3 or M4B audiobook with chapters and cover.
- PDF tools (merge, split, rotate, rearrange, compress) with a page editor, and splitting of long TXT/MD files.
- Pipelines: use the result of one task as the input of the next, also before it is finished.
- Simple, responsive dark UI with drag-and-drop (full conversion, OCR, Whisper, and TTS option pickers) and saved preferences.
- Background job processing with real-time status updates, searchable/paginated history, and in-browser previews of text (editable), PDF, image, audio and video results.
- `/settings` page for configuring conversion tools, testing OIDC connections, and creating revocable per-user API keys for headless automation (`n8n`, `curl`, scripts).
- Delete selected jobs, or remove finished jobs automatically after a number of days.
- CPU-only by default; a `cuda` image is available for GPU transcription. Images for amd64 and arm64.

## Security
**Warning:** in `LOCAL_ONLY` mode there is no login: everyone who can reach the port can use the app and change its settings. Keep it on a trusted network or enable OIDC authentication (`LOCAL_ONLY=False`). The converters process untrusted files, so run the container with only the volumes it needs.

Built-in protections:
- Requests that change state (uploads, settings, deletions) are only accepted from the app's own origin, so other websites you visit cannot drive your instance.
- Conversion command templates are read-only on the settings page. Edit `config/settings.yml`, or set `ALLOW_COMMAND_EDITS=true` to edit them in the browser.
- Secrets (OIDC client secret, webhook token) are never sent to the browser; leave the field empty to keep the stored value.
- OIDC login uses PKCE (`S256`) by default (`auth_settings.oidc_pkce`), supporting both confidential clients and public clients (no `oidc_client_secret` needed when PKCE is on).
- Scoped revocable API keys (`fw_...`) can be created on `/settings` for automation clients (`Authorization: Bearer fw_...` or `X-API-Key: fw_...`); only SHA-256 hashes are stored, and revoking a user's allowlist access immediately blocks their keys.
- `auth_settings.allowed_users` / `allowed_domains` restrict which accounts of your identity provider may log in (both empty = everyone the provider accepts).
- To report a security vulnerability privately, see [SECURITY.md](SECURITY.md).

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | generated, stored in `config/.secret_key` | Signs session cookies. |
| `SESSION_COOKIE_SECURE` | `false` | Set `true` when served over HTTPS. |
| `CSRF_TRUSTED_ORIGINS` | – | Extra origins (e.g. `https://files.example.com`) allowed to submit requests. Needed when a reverse proxy rewrites the `Host` header; setting `app_public_url` works too. |
| `ALLOWED_ORIGINS` | – | Origins granted CORS access (only needed for browser apps on other origins). |
| `ALLOWED_HOSTS` | – | Comma-separated host names the app answers to (protects `LOCAL_ONLY` instances against DNS rebinding). Include every name/IP you use, e.g. `localhost,127.0.0.1,nas.lan`. |
| `FRAME_ANCESTORS` | `'self'` | Who may embed the UI in a frame, e.g. `'self' https://dashboard.example.com`. |
| `ALLOW_COMMAND_EDITS` | `false` | Allow editing/adding conversion command templates on the settings page. |
| `ALLOW_UNSANDBOXED_TEX` | `false` | Allow Pandoc → PDF on hosts without Landlock (see [docs/docker.md](docs/docker.md#pandoc-to-pdf)). Uploaded documents can then read the server's files; only for instances where you trust everyone who can upload. |
| `CHILD_CPU_LIMIT_SECONDS` / `CHILD_MEMORY_LIMIT_MB` | `6000` / `4096` | Resource limits for converter processes (`0` disables the memory limit). |
| `MIN_FREE_DISK_MB` | `512` | Reject uploads with HTTP `507` when free disk space drops below this threshold (`0` disables). |
| `RATE_LIMIT_AUTH_PER_MIN` / `RATE_LIMIT_API_PER_MIN` | `30` / `120` | Per-IP sliding-window request limits per minute for auth routes and API endpoints (`0` disables). |
| `STALE_UPLOAD_HOURS` | `6` | Abandoned chunked uploads are removed after this time. |

#### Tech stack
FastAPI, vanilla HTML/JS/CSS frontend.

## Installation
### Recommended — Docker (pull from Docker Hub)
Images (linux/amd64 and linux/arm64, e.g. Raspberry Pi 4/5 and Apple Silicon):
- `loredcast/filewizard:latest` — all tools
- `loredcast/filewizard:small` — without TeX, Inkscape, Docling and Kokoro TTS (keeps Piper TTS)
- `loredcast/filewizard:cuda` — transcription on NVIDIA GPUs (amd64 only)

Copy [`docker-compose.yml`](docker-compose.yml) from the repo, adjust as needed, then:

```bash
docker compose up -d
```
FileWizard will be available at `localhost:6969`. The app runs as an unprivileged user; set `PUID`/`PGID` to the owner of the mounted folders (Unraid: 99/100, templates in [`unraid/`](unraid)).

Building the image yourself, GPU setup, publishing to Docker Hub and how the builds are kept reproducible are described in [docs/docker.md](docs/docker.md).

**Updating:** `docker compose pull && docker compose up -d` works with your existing setup, settings and job history. Look at *Updating* in the [CHANGELOG](CHANGELOG.md) first. Coming from 0.4, also read [the upgrade notes](docs/docker.md#upgrading-from-04): the app no longer runs as root, and you can keep your job history.

### Manual (no Docker)
Needs Python 3.12 and the converters you want to use on the `PATH` (LibreOffice, Pandoc, Ghostscript, Tesseract, FFmpeg, ...; see the Dockerfile for the full list).
```bash
git clone https://github.com/LoredCast/filewizard.git
cd filewizard
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt   # or requirements_small.txt
./run.sh
```
To update: `git pull`, run the `pip install` line again and restart; settings and job history are kept.

## Configuration & docs
See the project Wiki for details and examples:  
https://github.com/LoredCast/filewizard/wiki

## Usage
1. Open `http://127.0.0.1:8000`.
2. Choose files or drop them in the dashed area. Click a file chip to remove it. Dropping files elsewhere opens the action dialog.
3. Choose a tool that works with every queued file. Incompatible tools appear dimmed.
4. Track progress in History. On smaller screens, switch between Tools and History and use the tool tabs to jump straight to a task.

### Text-to-speech and audiobooks
- **Output:** *Audiobook (M4B)* and *MP3* carry chapter marks, title, author and the EPUB's cover image. Chapters come from the table of contents of an EPUB, or the headings of a Markdown file.
- **Characters not to read:** these are left out of the text, e.g. `*`, `_` or `#`. The default is `tts_settings.skip_characters`.
- **Chapters to skip:** numbers, ranges and words from the title, separated by commas: `1-3, 7, Appendix`. Numbers count from 1 in the order of the file. Cover, table of contents, copyright page and index are skipped unless you turn that off. Footnotes, page numbers and Markdown code blocks are never read.
- **Phonon** runs on the CPU (x86-64 with AVX2, or ARM64) and downloads its English model (Apache-2.0) on first use. Models for other languages can be added under `tts_settings.phonon.models` in `config/settings.yml`; they are licensed CC BY-NC 4.0 (no commercial use) and need a Hugging Face account and `HF_TOKEN`.
- **Qwen3-TTS** needs a separate server, usually with a GPU: see [docs/docker.md](docs/docker.md#qwen3-tts).

### Pipelines, PDF tools and splitting text
- **Pipelines:** → in the history uses the result of a task in another one, for example *transcribe → split → read aloud*. Steps can be added before the previous one is finished. If a step fails or is cancelled, the steps after it fail too.
- **PDF tools:** *Arrange or merge pages* opens an editor for one or more PDFs: drag pages to move them, click to select (Shift for a range), then rotate, move or remove them. PDFs added there are deleted after `STALE_UPLOAD_HOURS` (6 hours).
- **Split text:** TXT and MD files are cut at a heading, paragraph, line or sentence near each equal part, so nothing is lost and the parts are about equally long.

API: `POST /api/v1/jobs/{id}/next` takes a `task_type` (`conversion`, `ocr`, `transcription`, `tts`, `pdf`, `split_text`) with its options, such as `output_format`, `model_name`, `pdf_pages` (`"3, 1-2, 5-"`), `pdf_rotate`, `pdf_split_every`, `pdf_compress` (`high`, `medium`, `small`) or `split_parts`. `/upload/finalize` takes the same options for uploaded files.

### Transcribing links
Paste a link to a YouTube video, a podcast episode or feed (the newest episode is used), or a media file below *Start Transcription*. The audio is fetched with [yt-dlp](https://github.com/yt-dlp/yt-dlp), which supports many more sites. Links into your own network are refused, and live streams are not supported. Admins can turn this off or limit the length of recordings on the settings page. Only transcribe what you are allowed to download.

API: `POST /api/v1/transcribe-url` with `{"url": "https://…", "model_size": "base", "generate_timestamps": false}`; an optional `callback_url` works as for `/api/v1/process`. For text-to-speech, `/api/v1/process` takes `tts_format` (`wav`, `mp3`, `m4b`), `skip_characters`, `skip_chapters` and `skip_front_matter`.

Sites change often. If YouTube links stop working, update the image; a new yt-dlp release usually fixes it.

# Tools Table

| Tool | Common inputs (extensions / format names) | Common outputs (extensions / format names) | Notes |
|---|---|---|---|
| **LibreOffice (soffice)** | `.odt`, `.fodt`, `.ott`, `.doc`, `.docx`, `.docm`, `.dot`, `.dotx`, `.rtf`, `.txt`, `.html/.htm/.xhtml`, `.xml`, `.sxw`, `.wps`, `.wpd`, `.abw`, `.pdb`, `.epub`, `.fb2`, `.lit`, `.lrf`, `.pages`, `.csv`, `.tsv`, `.xls`, `.xlsx`, `.xlsm`, `.ods`, `.sxc`, `.123`, `.dbf`, `.fb2` | `.pdf`, `.pdfa`, `.odt`, `.fodt`, `.doc`, `.docx`, `.rtf`, `.txt`, `.html/.htm`, `.xhtml`, `.epub`, `.svg`, `.png`, `.jpg/.jpeg`, `.pptx`, `.ppt`, `.odp`, `.xls`, `.xlsx`, `.ods`, `.csv`, `.dbf`, `.pdb`, `.fb2` | Good for office/document conversions; fidelity varies with complex layouts. |
| **Pandoc** | Markdown flavors (`.md`, `.markdown`), `.html/.htm`, LaTeX (`.tex`), `.rst`, `.docx`, `.odt`, `.epub`, `.ipynb`, `.opml`, `.adoc`/asciidoc, `.tex`, `.bib`/citation inputs | `.html/.html5`, `.xhtml`, `.latex/.tex`, `.pdf` (via LaTeX engine), `.docx`, `.odt`, `.epub`, `.md` (flavors), `.gfm`, `.rst`, `.pptx`, `.man`, `.mediawiki`, `.docbook` | Highly configurable via templates/filters; requires LaTeX for PDF output. |
| **Ghostscript (gs)** | `.ps`, `.eps`, `.pdf`, PostScript streams | `.pdf` (various compat levels incl PDF/A), `.ps`, `.eps`, raster images (`.png`, `.jpg`, `.tiff`, `.bmp`, `.pnm`) | Useful for PDF manipulations, rasterization, and producing PDF/A. |
| **Calibre (ebook-convert)** | `.epub`, `.mobi`, `.azw3`, `.azw`, `.fb2`, `.html`, `.docx`, `.doc`, `.rtf`, `.txt`, `.pdb`, `.lit`, `.tcr`, `.cbz`, `.cbr`, `.odt`, `.pdf` (input with caveats) | `.epub`, `.mobi` (legacy), `.azw3`, `.pdf`, `.docx`, `.rtf`, `.txt`, `.fb2`, `.htmlz`, `.pdb`, `.lrf`, `.lit`, `.tcr`, `.cbz`, `.cbr` | Excellent for ebook format conversions and metadata handling; PDF input/output fidelity varies. |
| **FFmpeg** | Containers & codecs: `.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`, `.flv`, `.wmv`, `.mpg/.mpeg`, `.ts`, `.m2ts`, `.3gp`, audio: `.mp3`, `.wav`, `.aac/.m4a`, `.flac`, `.ogg`, `.opus`, image sequences (`.png`, `.jpg`, `.tiff`), HLS (`.m3u8`) | Wide set: `.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.flv`, `.mp3`, `.aac/.m4a`, `.wav`, `.flac`, `.ogg`, `.opus`, `.gif` (animated), `.ts`, elementary streams, many codec/container combos | Extremely versatile — audio/video transcoding, extraction, container changes, filters. Supported formats depend on build flags and linked libraries. |
| **libvips (vips)** | `.jpg/.jpeg`, `.png`, `.tif/.tiff`, `.webp`, `.avif`, `.heif/.heic`, `.jp2`, `.gif` (frames), `.pnm`, `.fits`, `.exr`, PDF (via poppler delegate) | `.jpg/.jpeg`, `.png`, `.tif/.tiff`, `.webp`, `.avif`, `.heif`, `.jp2`, `.pnm`, `.v` (VIPS native), `.fits`, `.exr` | Fast, memory-efficient image processing; great for large images and tiling. |
| **GraphicsMagick (gm)** | `.jpg/.jpeg`, `.png`, `.gif`, `.tif/.tiff`, `.bmp`, `.ico`, `.eps`, `.pdf` (via Ghostscript/poppler), `.dpx`, `.pnm`, `.svg` (if delegate), `.webp` (if built), `.exr` | `.jpg/.jpeg`, `.png`, `.webp` (if enabled), `.tif/.tiff`, `.gif`, `.bmp`, `.pdf` (from images), `.eps`, `.ico`, `.xpm`, `.dpx` | Similar to ImageMagick but with different performance/behavior; supported formats depend on build/delegates. |
| **ImageMagick (convert / magick)** | Same as GraphicsMagick (large set; many delegates) | Same as GraphicsMagick | Often used interchangeably; watch for security considerations when processing untrusted images. |
| **Inkscape** | `.svg/.svgz`, `.pdf`, `.eps`, `.ps`, `.ai` (legacy imports), `.dxf`, raster images (`.png`, `.jpg`, `.jpeg`, `.gif`, `.tiff`, `.bmp`) | `.svg`, `.pdf`, `.ps`, `.eps`, `.png`, `.emf`, `.wmf`, `.xaml`, `.dxf`, `.eps` | Vector editing and export; CLI useful for batch SVG → PNG/PDF conversions. |
| **libjxl (cjxl / djxl)** | Raster inputs: `.png`, `.jpg/.jpeg`, `.ppm/.pbm/.pgm`, `.gif`, etc. | `.jxl` (JPEG XL) | Encoder/decoder for JPEG XL; availability depends on build. |
| **resvg** | `.svg/.svgz` | `.png` (raster) | Fast, accurate SVG renderer — good for SVG→PNG conversion. |
| **Potrace** | Bitmaps: `.pbm`, `.pgm`, `.ppm` (PNM family), `.bmp` (via conversion) | Vector: `.svg`, `.pdf`, `.eps`, `.ps`, `.dxf`, `.geojson` | Traces bitmaps to vector paths; often used with pre-conversion steps. |
| **Potrace GUI / autotrace alternatives** | — | — | Not included but sometimes available in toolchains; behavior varies. |
| **MarkItDown / markitdown** | `.pdf`, `.docx`, `.doc`, `.pptx`, `.ppt`, `.xlsx`, `.xls`, `.html`, `.eml`, `.msg`, `.md`, `.txt`, images, `.epub` | `.md` (Markdown) | Utility to extract/produce Markdown from various formats; implementation details vary. |
| **pngquant** | `.png` (truecolor/rgba) | `.png` (quantized palette PNG) | Lossy PNG quantization for smaller PNGs. |
| **MozJPEG (cjpeg, jpegtran)** | `.ppm/.pbm/.pgm` (PNM), `.bmp`, existing `.jpg` | `.jpg/.jpeg` (MozJPEG-optimized) | Produces smaller JPEGs with improved compression; good for recompression. |
| **SoX (Sound eXchange)** | `.wav`, `.aiff`, `.mp3` (if libmp3lame), `.flac`, `.ogg/.oga`, `.raw`, `.au`, `.voc`, `.w64`, `.gsm`, `.amr`, `.m4a` (if libs present) | `.wav`, `.aiff`, `.flac`, `.mp3`, `.ogg`, `.raw`, `.w64`, `.opus`, `.amr`, `.m4a` | Audio processing, normalization, effects; exact formats depend on linked libraries. |
| **Tesseract OCR / ocrmypdf** | Image formats (`.png`, `.jpg`, `.jpeg`, `.tiff`), PDFs (image PDFs) | Plain text (`.txt`), searchable PDF (PDF with text layer), HOCR, ALTO XML | OCR engine; language/training data required for best accuracy. `ocrmypdf` is a wrapper for PDF workflows. |
| **faster-whisper / OpenAI Whisper (local)** | Audio: `.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.opus`, `.aac` | Plain text transcripts (`.txt`), `.srt`, `.vtt`, other subtitle formats | Local Whisper implementations for speech-to-text. Models and speed depend on CPU/GPU and model variant. |



Consider spending 30 seconds on the [» usage survey «](https://app.youform.com/forms/sdlb6mto) to help improve the app and suggest changes!


[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/loredcast)
---
