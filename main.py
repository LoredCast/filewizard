# main.py (merged)
import asyncio
import html
import json
import threading
import logging
import shutil
import subprocess
import traceback
import uuid
import shlex
import yaml
import os
import httpx
import glob
import secrets
import hashlib
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import resource
import fcntl
import signal
import tempfile
import gc
from threading import Semaphore
from logging.handlers import RotatingFileHandler
from urllib.parse import urljoin, urlparse, urlencode, quote
from io import BytesIO
import zipfile
import sys
import re
import importlib
import importlib.util
import collections.abc
import copy
import time
import ocrmypdf
import pypdf
import pytesseract
from fastapi.middleware.cors import CORSMiddleware
from pytesseract import TesseractNotFoundError
from PIL import Image, UnidentifiedImageError
from faster_whisper import WhisperModel
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request,
                     UploadFile, status, Body)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import GZipMiddleware
from fastapi.templating import Jinja2Templates
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from huey import SqliteHuey, crontab
from huey import signals as huey_signals
from pydantic import BaseModel, ConfigDict, field_serializer
from sqlalchemy import (Column, DateTime, Index, Integer, String, Text,
                        create_engine, delete, event, func, inspect, text)
from sqlalchemy.orm import Session, declarative_base, sessionmaker
from sqlalchemy.pool import NullPool
from sqlalchemy.exc import OperationalError
from string import Formatter
from werkzeug.utils import secure_filename
from typing import List as TypingList
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.datastructures import Headers, MutableHeaders
import warnings
import authlib.deprecate  # installs Authlib's "always show" filter, which ours has to come after
with warnings.catch_warnings():
    # Authlib 1.8 deprecates its httpx integration, which its own Starlette client still imports.
    warnings.filterwarnings("ignore", message="The httpx module is deprecated")
    from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv
from piper import PiperVoice
import wave
import io
import mimetypes
from filewizard.audiobook import (
    AUDIO_FORMATS,
    MAX_WAV_BYTES,
    SpeechRecorder,
    ffmetadata,
    ffmpeg_command,
    read_wav,
    write_wav,
)
from filewizard.auth import (
    _clean_oidc_url,
    compact_session_user,
    external_url as _external_url,
    fit_session_id_token,
    hash_api_key,
    is_api_key_token,
    is_user_admin as _is_user_admin,
    is_user_allowed as _is_user_allowed,
    merge_oidc_user_claims,
    normalized_email_set as _normalized_email_set,
    oidc_config_signature,
    oidc_pkce_enabled as _oidc_pkce_enabled,
    register_oidc_client,
    verified_email as _verified_email,
)
from filewizard.db import (
    ApiKey,
    Base,
    FinalizeUploadPayload,
    Job,
    JobCreate,
    JobSchema,
    JobSelection,
    JobStatusRequest,
    PdfEditPayload,
    SOURCE_TASK,
    TaskPayload,
    TranscribeUrlPayload,
    add_missing_columns,
    create_engine_and_session,
    create_job,
    get_active_api_key_by_hash,
    get_job,
    get_jobs,
    mark_job_as_completed,
    save_job,
    touch_api_key_last_used,
    update_job_status,
)
from filewizard.media_fetch import (
    GuardedProxy,
    build_download_command,
    download_environment,
    explain_failure,
    find_download,
    validate_media_url,
)
from filewizard.pdf_tools import (
    MAX_PDF_PAGES,
    ROTATIONS,
    compress_command,
    open_pdf,
    parse_pages,
    render_command,
    resolve_pdf_options,
    write_pdfs,
)
from filewizard.sandbox import is_pandoc, landlock_abi, pandoc_binary, sandbox_pandoc
from filewizard.security import (
    CSP_EXEMPT_PATHS,
    MAX_UPLOAD_CHUNKS,
    RateLimiter,
    SAFE_METHODS,
    UPLOAD_ID_RE,
    ZIP_JUNK_RE,
    _OCR_LANG_RE,
    build_csp,
    check_free_disk_space,
    client_ip as _client_ip,
    csrf_allowed_hosts as _csrf_allowed_hosts_for,
    ensure_path_is_safe,
    env_flag as _env_flag,
    env_int as _env_int,
    env_list as _env_list,
    get_file_extension,
    get_file_mime_type,
    host_key as _host_key,
    is_allowed_callback_url,
    is_csrf_safe as _is_csrf_safe_for,
    resolve_whisper_model,
    safe_basename,
    safe_extract_zip,
    sanitize_filename,
    sanitize_output,
    validate_and_build_command,
    validate_file_type,
    validate_tts_model_name,
    validate_whisper_language,
)
from filewizard.settings import (
    EDITABLE_SETTINGS,
    EDITABLE_TOOL_KEYS,
    POSITIVE_NUMBER_SETTINGS,
    SECRET_SETTINGS,
    deep_merge,
    drop_blank_secrets as _drop_blank_secrets,
    preprocess_settings_for_saving as _preprocess_settings_for_saving,
    validate_settings_payload as _validate_settings_payload_for,
)
from filewizard.text_split import TEXT_SPLIT_EXTENSIONS, read_text, resolve_split_parts, split_text
from filewizard.tts_engines import (
    list_phonon_voices,
    list_qwen3_voices,
    phonon_available,
    phonon_synthesizer,
    qwen3_available,
    qwen3_synthesizer,
)
from filewizard.tts_text import (
    DEFAULT_SKIP_CHARACTERS,
    MAX_SKIP_CHARACTERS,
    TTS_EXTENSIONS,
    clean_for_speech,
    load_book,
    parse_skip_chapters,
    select_chapters,
    split_for_speech,
)

from filewizard.webhooks import (
    WEBHOOK_ATTEMPTS,
    send_webhook_notification as _send_webhook_notification,
)
from filewizard.routes.files import MEDIA_TYPES, TEXT_EXTENSIONS
from filewizard.routes import (
    build_api_keys_router,
    build_auth_router,
    build_files_router,
    build_jobs_router,
    build_settings_router,
)
from filewizard.routes.jobs import (
    FINAL_JOB_STATES,
    JOB_HISTORY_LIMIT,
    MAX_CHANGED_JOBS,
    MAX_SELECTED_JOBS,
    PRECOMPRESSED_SUFFIXES,
    content_disposition as _content_disposition,
    delete_job_files as _delete_job_files_in,
    delete_jobs_and_files as _delete_jobs_and_files_in,
    parse_timestamp as _parse_timestamp,
    zip_files_response as _zip_files_response,
)

load_dotenv()

# Converters process untrusted documents. kpathsea reads texmf.cnf overrides from the
# environment, so this disables TeX's \write18 shell escape for every child process.
os.environ.setdefault("shell_escape", "f")

# --- Optional Dependency Handling for Piper TTS ---
try:
    from piper import SynthesisConfig
except ImportError:
    SynthesisConfig = None

try:
    # Download helpers of older Piper versions: some export download_voice, others
    # ensure_voice_exists/find_voice. Current ones have neither; the CLI is used instead.
    from piper.download import get_voices, ensure_voice_exists, find_voice, VoiceNotFoundError
except ImportError:
    ensure_voice_exists = None
    find_voice = None
    try:
        from piper.download import get_voices, download_voice, VoiceNotFoundError
    except ImportError:
        get_voices = None
        download_voice = None
        VoiceNotFoundError = None


# Instantiate OAuth object (was referenced in code)
oauth = OAuth()


# --------------------------------------------------------------------------------
# --- 1. CONFIGURATION & SECURITY HELPERS
# --------------------------------------------------------------------------------
# --- Path Safety ---
UPLOADS_BASE = Path(os.environ.get("UPLOADS_DIR", "/app/uploads")).resolve()
PROCESSED_BASE = Path(os.environ.get("PROCESSED_DIR", "/app/processed")).resolve()
CHUNK_TMP_BASE = Path(os.environ.get("CHUNK_TMP_DIR", str(UPLOADS_BASE / "tmp"))).resolve()


def chunk_dir_for(user: dict, upload_id: str) -> Path:
    """
    Temp directory for a chunked upload, namespaced per user so one user can neither
    write into nor finalize another user's upload. Upload ids are validated strictly:
    an id that sanitized to "" used to resolve to the shared chunk root itself.
    """
    if not isinstance(upload_id, str) or not UPLOAD_ID_RE.fullmatch(upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload_id (8-128 letters, digits, '-' or '_').")
    user_key = hashlib.sha256(str(user.get("sub", "")).encode()).hexdigest()[:16]
    path = PATHS.CHUNK_TMP_DIR / f"{user_key}_{upload_id}"
    ensure_path_is_safe(path, [PATHS.CHUNK_TMP_DIR])
    return path


# --- OCR languages ---
_ocr_languages_cache: Optional[List[str]] = None


def installed_ocr_languages() -> List[str]:
    """Tesseract languages installed on this server (cached; empty if tesseract is unavailable)."""
    global _ocr_languages_cache
    if _ocr_languages_cache is None:
        try:
            languages = pytesseract.get_languages(config="")
        except Exception as e:
            logger.warning(f"Could not list Tesseract languages: {e}")
            return []
        _ocr_languages_cache = sorted(l for l in languages if l != "osd" and _OCR_LANG_RE.fullmatch(l))
    return _ocr_languages_cache


def resolve_ocr_language(requested: Optional[str], ocr_settings: dict) -> str:
    """
    Returns a validated Tesseract language spec such as 'eng' or 'eng+spa'. Falls back to
    ocr_settings.language (default 'eng') and rejects languages that are not installed.
    """
    spec = requested or ocr_settings.get("language") or "eng"
    if isinstance(spec, (list, tuple)):
        spec = "+".join(str(part) for part in spec)
    parts = [part.strip() for part in str(spec).split("+") if part.strip()]
    if not parts or len(parts) > 8 or not all(_OCR_LANG_RE.fullmatch(part) for part in parts):
        raise ValueError(f"Invalid OCR language '{spec}'.")
    installed = installed_ocr_languages()
    missing = [part for part in parts if installed and part not in installed]
    if missing:
        raise ValueError(f"OCR language(s) not installed: {', '.join(missing)}. Installed: {', '.join(installed)}")
    return "+".join(parts)


def get_supported_output_formats_for_file(filename: str, conversion_tools_config: dict) -> list:
    """
    Get all supported output formats for a given input file based on its extension
    and the supported_input specifications in the tools configuration.
    """
    file_ext = get_file_extension(filename)
    supported_formats = []

    for tool_name, tool_config in conversion_tools_config.items():
        if not isinstance(tool_config, dict) or tool_name in UNAVAILABLE_TOOLS:
            continue
        supported_inputs_lower = [str(ext).lower() for ext in tool_config.get("supported_input") or []]

        if file_ext in supported_inputs_lower:
            # Add all available formats for this tool
            for format_key, format_label in (tool_config.get("formats") or {}).items():
                full_format_key = f"{tool_name}_{format_key}"
                supported_formats.append({
                    "value": full_format_key,
                    "label": f"{tool_config.get('name', tool_name)} - {format_label}",
                    "tool": tool_name,
                    "format": format_key
                })
    
    return supported_formats

# --- Resource Limiting ---
def _compute_child_rlimits() -> list:
    """
    Limits for converter processes, computed once in the parent and clamped to the
    current hard limits (raising a hard limit fails without privileges).
    CHILD_CPU_LIMIT_SECONDS (default 6000) and CHILD_MEMORY_LIMIT_MB (default 4096, 0 = no limit).
    The memory limit is RLIMIT_DATA (memory a process can actually write to), not RLIMIT_AS:
    Chromium-based tools such as Calibre's PDF output reserve far more address space than
    they use and fail under an address-space limit.
    """
    wanted = [(resource.RLIMIT_CPU, int(os.environ.get("CHILD_CPU_LIMIT_SECONDS", "6000")))]
    memory_mb = int(os.environ.get("CHILD_MEMORY_LIMIT_MB", "4096"))
    if memory_mb > 0:
        wanted.append((resource.RLIMIT_DATA, memory_mb * 1024 * 1024))
    limits = []
    for res, value in wanted:
        if value <= 0:
            continue
        try:
            _soft, hard = resource.getrlimit(res)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            limits.append((res, value))
        except (ValueError, OSError):
            pass
    return limits


_CHILD_RLIMITS = _compute_child_rlimits()


def _limit_resources_preexec():
    """
    Runs in the forked child before exec. The parent is multi-threaded (gunicorn/huey),
    so this must not log or take locks, which could deadlock the child.
    """
    for res, value in _CHILD_RLIMITS:
        try:
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass


def _kill_process_tree(proc: subprocess.Popen):
    """Kills a child started with start_new_session=True together with everything it spawned."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    except Exception:
        proc.kill()
    try:
        proc.wait(timeout=10)  # reap, so no zombies are left behind
    except subprocess.TimeoutExpired:
        logger.warning("Process %s did not exit after SIGKILL.", proc.pid)


def _read_tail(f, limit: int = 64 * 1024) -> str:
    """Returns the last `limit` bytes written to a temp file as text."""
    try:
        f.flush()
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - limit))
        return f.read().decode("utf-8", errors="replace")
    except Exception:
        return ""

# --- Model concurrency semaphore (lazily initialized) ---
_model_semaphore: Optional[Semaphore] = None

def get_model_semaphore() -> Semaphore:
    """Lazily initializes and returns the global model semaphore."""
    global _model_semaphore
    if _model_semaphore is None:
        # Read from app config, fall back to env var, then to a hardcoded default of 1
        model_concurrency_from_env = int(os.environ.get("MODEL_CONCURRENCY", "1"))
        model_concurrency = APP_CONFIG.get("app_settings", {}).get("model_concurrency", model_concurrency_from_env)
        _model_semaphore = Semaphore(model_concurrency)
        logger.info(f"Model concurrency semaphore initialized with limit: {model_concurrency}")
    return _model_semaphore


# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Environment Mode ---
LOCAL_ONLY_MODE = os.getenv('LOCAL_ONLY', 'True').lower() in ('true', '1', 't')
if LOCAL_ONLY_MODE:
    logger.warning("Authentication is DISABLED. Running in LOCAL_ONLY mode.")

class AppPaths(BaseModel):
    BASE_DIR: Path = Path(__file__).resolve().parent
    UPLOADS_DIR: Path = UPLOADS_BASE
    PROCESSED_DIR: Path = PROCESSED_BASE
    CHUNK_TMP_DIR: Path = CHUNK_TMP_BASE
    # Job database, task queue and log. Defaults to the app directory; the Docker image uses a volume.
    DATA_DIR: Path = Path(os.environ.get("DATA_DIR") or BASE_DIR).resolve()
    TTS_MODELS_DIR: Path = BASE_DIR / "models" / "tts"
    KOKORO_TTS_MODELS_DIR: Path = BASE_DIR / "models" / "tts" / "kokoro"
    KOKORO_MODEL_FILE: Path = KOKORO_TTS_MODELS_DIR / "kokoro-v1.0.onnx"
    KOKORO_VOICES_FILE: Path = KOKORO_TTS_MODELS_DIR / "voices-v1.0.bin"
    DATABASE_URL: str = f"sqlite:///{DATA_DIR / 'jobs.db'}"
    HUEY_DB_PATH: str = str(DATA_DIR / "huey.db")
    CONFIG_DIR: Path = BASE_DIR / "config"
    SETTINGS_FILE: Path = CONFIG_DIR / "settings.yml"
    DEFAULT_SETTINGS_FILE: Path = BASE_DIR / "settings.default.yml"

PATHS = AppPaths()
APP_CONFIG: Dict[str, Any] = {}
PATHS.UPLOADS_DIR.mkdir(exist_ok=True, parents=True)
PATHS.PROCESSED_DIR.mkdir(exist_ok=True, parents=True)
PATHS.CHUNK_TMP_DIR.mkdir(exist_ok=True, parents=True)
PATHS.CONFIG_DIR.mkdir(exist_ok=True, parents=True)
PATHS.DATA_DIR.mkdir(exist_ok=True, parents=True)
PATHS.TTS_MODELS_DIR.mkdir(exist_ok=True, parents=True)
PATHS.KOKORO_TTS_MODELS_DIR.mkdir(exist_ok=True, parents=True)

try:
    _log_handler = RotatingFileHandler(PATHS.DATA_DIR / "app.log", maxBytes=10*1024*1024, backupCount=1)
    _log_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    logging.getLogger().addHandler(_log_handler)
except OSError as e:
    logger.warning(f"File logging disabled: {e}")


def initialize_settings_file():
    """
    Ensures that config/settings.yml exists. If not, it copies it from
    settings.default.yml.
    """
    if not PATHS.SETTINGS_FILE.exists():
        logger.info(f"'{PATHS.SETTINGS_FILE}' not found. Copying from '{PATHS.DEFAULT_SETTINGS_FILE}'.")
        try:
            shutil.copy(PATHS.DEFAULT_SETTINGS_FILE, PATHS.SETTINGS_FILE)
        except FileNotFoundError:
            logger.error(f"CRITICAL: Default settings file '{PATHS.DEFAULT_SETTINGS_FILE}' not found. Cannot initialize settings.")
            PATHS.SETTINGS_FILE.touch()
        except Exception as e:
            logger.error(f"CRITICAL: Failed to copy default settings file: {e}")
            PATHS.SETTINGS_FILE.touch()

_config_mtimes: Optional[tuple] = None
# tool id -> executable that is missing on this server; such tools are hidden and rejected.
UNAVAILABLE_TOOLS: Dict[str, str] = {}


def _compute_unavailable_tools(conversion_tools: dict) -> Dict[str, str]:
    missing = {}
    for tool_id, tool_cfg in conversion_tools.items():
        if not isinstance(tool_cfg, dict):
            continue
        try:
            parts = shlex.split(str(tool_cfg.get("command_template") or ""))
        except ValueError:
            parts = []
        executable = parts[0] if parts else ""
        if not executable or shutil.which(pandoc_binary(executable)) is None:
            missing[tool_id] = executable or "(no command)"
        elif tool_id == "mozjpeg" and shutil.which("vips") is None:
            missing[tool_id] = "vips"
    return missing


def _settings_mtimes() -> tuple:
    result = []
    for settings_path in (PATHS.SETTINGS_FILE, PATHS.DEFAULT_SETTINGS_FILE):
        try:
            result.append(settings_path.stat().st_mtime_ns)
        except OSError:
            result.append(None)
    return tuple(result)


def reload_app_config_if_changed():
    """
    Each gunicorn worker (and the huey consumer) holds its own APP_CONFIG. Settings saved
    through one worker, or edited on disk, are picked up by the others on their next request.
    """
    if _settings_mtimes() == _config_mtimes:
        return
    try:
        load_app_config()
    except Exception:
        logger.exception("Could not reload settings; keeping the previous configuration.")


def load_app_config():
    """
    Loads configuration by deeply merging settings from hardcoded defaults,
    settings.default.yml, and settings.yml, then applies environment variable
    overrides.
    """
    global APP_CONFIG, UNAVAILABLE_TOOLS, _config_mtimes
    # Recorded before reading, so a write that races with this load triggers another reload.
    _config_mtimes = _settings_mtimes()

    # --- 1. Hardcoded Defaults ---
    hardcoded_defaults = {
        "app_settings": {"max_file_size_mb": 100, "allowed_all_extensions": [], "app_public_url": ""},
        "transcription_settings": {"whisper": {"allowed_models": ["tiny", "base", "small"], "compute_type": "int8", "device": "cpu"}},
        "tts_settings": {
            "piper": {"model_dir": str(PATHS.TTS_MODELS_DIR), "use_cuda": False, "synthesis_config": {"length_scale": 1.0, "noise_scale": 0.667, "noise_w": 0.8}},
            "kokoro": {"model_dir": str(PATHS.KOKORO_TTS_MODELS_DIR), "command_template": "kokoro-tts {input} {output} --model {model_path} --voices {voices_path} --lang {lang} --voice {model_name}"},
            "phonon": {"models": {"en": ""}},
            "qwen3": {
                "base_url": "", "model": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "timeout": 600,
                "languages": ["English", "German", "French", "Spanish", "Italian", "Portuguese", "Russian", "Chinese", "Japanese", "Korean"],
                "speakers": ["vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee"],
            },
            "skip_characters": DEFAULT_SKIP_CHARACTERS,
        },
        "url_import_settings": {"enabled": True, "max_duration_minutes": 360, "timeout": 3600},
        "conversion_tools": {},
        "ocr_settings": {"ocrmypdf": {"language": "eng"}},
        "auth_settings": {"oidc_client_id": "", "oidc_client_secret": "", "oidc_server_metadata_url": "", "oidc_pkce": True, "admin_users": []},
        "webhook_settings": {"enabled": False, "allow_chunked_api_uploads": False, "allowed_callback_urls": [], "callback_bearer_token": ""}
    }

    config = hardcoded_defaults

    # --- 2. Merge settings.default.yml ---
    try:
        with open(PATHS.DEFAULT_SETTINGS_FILE, 'r', encoding='utf8') as f:
            default_cfg = yaml.safe_load(f) or {}
        config = deep_merge(default_cfg, config)
    except (FileNotFoundError, yaml.YAMLError) as e:
        logger.warning(f"Could not load or parse settings.default.yml: {e}. Using hardcoded defaults.")

    # --- 3. Merge settings.yml ---
    try:
        with open(PATHS.SETTINGS_FILE, 'r', encoding='utf8') as f:
            user_cfg = yaml.safe_load(f) or {}
        config = deep_merge(user_cfg, config)
    except (FileNotFoundError, yaml.YAMLError):
        # This is not an error, just means user is using defaults
        pass

    # --- 4. Environment Variable Overrides for Transcription ---
    # Safely access nested keys
    trans_settings = config.get("transcription_settings", {}).get("whisper", {})
    transcription_device = os.environ.get("TRANSCRIPTION_DEVICE", trans_settings.get("device", "cpu"))
    default_compute_type = "float16" if transcription_device == "cuda" else "int8"
    transcription_compute_type = os.environ.get("TRANSCRIPTION_COMPUTE_TYPE", trans_settings.get("compute_type", default_compute_type))
    transcription_device_index_str = os.environ.get("TRANSCRIPTION_DEVICE_INDEX", "0")

    try:
        if ',' in transcription_device_index_str:
            transcription_device_index = [int(i.strip()) for i in transcription_device_index_str.split(',')]
        else:
            transcription_device_index = int(transcription_device_index_str)
    except ValueError:
        logger.warning(f"Invalid TRANSCRIPTION_DEVICE_INDEX value: '{transcription_device_index_str}'. Defaulting to 0.")
        transcription_device_index = 0

    config.setdefault("transcription_settings", {}).setdefault("whisper", {})
    config["transcription_settings"]["whisper"]["device"] = transcription_device
    config["transcription_settings"]["whisper"]["compute_type"] = transcription_compute_type
    config["transcription_settings"]["whisper"]["device_index"] = transcription_device_index

    # --- 5. Final Processing & Assignment ---
    app_settings = config.get("app_settings", {})
    try:
        max_mb = float(app_settings.get("max_file_size_mb", 100))
    except (TypeError, ValueError):
        logger.warning(f"Invalid max_file_size_mb {app_settings.get('max_file_size_mb')!r}; using 100.")
        max_mb = 100
    app_settings["max_file_size_bytes"] = int(max_mb * 1024 * 1024)
    allowed = app_settings.get("allowed_all_extensions", [])
    if not isinstance(allowed, (list, set)):
        allowed = []
    app_settings["allowed_all_extensions"] = set(allowed)
    config["app_settings"] = app_settings

    UNAVAILABLE_TOOLS = _compute_unavailable_tools(config.get("conversion_tools", {}) or {})
    if UNAVAILABLE_TOOLS:
        logger.info("Conversion tools hidden because their program is not installed: "
                    + ", ".join(f"{t} ({exe})" for t, exe in sorted(UNAVAILABLE_TOOLS.items())))

    APP_CONFIG = config
    logger.info("Application configuration loaded.")


# --------------------------------------------------------------------------------
# --- 2. DATABASE & Schemas
# --------------------------------------------------------------------------------
engine, SessionLocal = create_engine_and_session(PATHS.DATABASE_URL)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --------------------------------------------------------------------------------
# --- 3. CRUD OPERATIONS & WEBHOOKS
# --------------------------------------------------------------------------------
def send_webhook_notification(job_id: str, app_config: Dict[str, Any], base_url: str):
    return _send_webhook_notification(job_id, app_config, base_url, SessionLocal)


# --------------------------------------------------------------------------------
# --- 4. BACKGROUND TASK SETUP
# --------------------------------------------------------------------------------
huey = SqliteHuey(filename=PATHS.HUEY_DB_PATH)
WHISPER_MODELS_CACHE: Dict[str, WhisperModel] = {}
PIPER_VOICES_CACHE: Dict[str, "PiperVoice"] = {}
WHISPER_MODELS_LAST_USED: Dict[str, float] = {}

# --- Cache Eviction Settings ---
_cache_cleanup_thread: Optional[threading.Thread] = None
_cache_lock = threading.Lock() # Global lock for modifying cache dictionaries
_model_locks: Dict[str, threading.Lock] = {}
_global_lock = threading.Lock() # Lock for initializing model-specific locks

def _whisper_cache_cleanup_worker():
    """
    Periodically checks for and unloads Whisper models that have been inactive.
    The timeout and check interval are configured in the application settings.
    """
    while True:
        # Read settings within the loop to allow for live changes
        app_settings = APP_CONFIG.get("app_settings", {})
        check_interval = app_settings.get("cache_check_interval", 300)
        inactivity_timeout = app_settings.get("model_inactivity_timeout", 1800)

        time.sleep(check_interval)

        with _cache_lock:
            # Create a copy of items to avoid issues with modifying dict while iterating
            expired_models = []
            for model_size, last_used in WHISPER_MODELS_LAST_USED.items():
                if time.time() - last_used > inactivity_timeout:
                    expired_models.append(model_size)

            if not expired_models:
                continue

            logger.info(f"Found {len(expired_models)} inactive Whisper models to unload: {expired_models}")

            for model_size in expired_models:
                # Acquire the specific model lock before removing to prevent race conditions
                model_lock = _get_or_create_model_lock(model_size)
                with model_lock:
                    # Check if the model is still in the cache (it should be)
                    if model_size in WHISPER_MODELS_CACHE:
                        logger.info(f"Unloading inactive Whisper model: {model_size}")
                        # Remove from caches
                        model_to_unload = WHISPER_MODELS_CACHE.pop(model_size, None)
                        WHISPER_MODELS_LAST_USED.pop(model_size, None)

                        # Explicitly delete the object to encourage garbage collection
                        if model_to_unload:
                            del model_to_unload

        # Explicitly run garbage collection outside the main lock
        import gc
        gc.collect()

def get_whisper_model(model_size: str, whisper_settings: dict) -> Any:
    # Fast path: check cache. If hit, update timestamp and return.
    with _cache_lock:
        if model_size in WHISPER_MODELS_CACHE:
            logger.debug(f"Cache hit for model '{model_size}'")
            WHISPER_MODELS_LAST_USED[model_size] = time.time()
            return WHISPER_MODELS_CACHE[model_size]

    # Model not in cache, prepare for loading.
    model_lock = _get_or_create_model_lock(model_size)

    with model_lock:
        # Re-check cache inside lock in case another thread loaded it
        with _cache_lock:
            if model_size in WHISPER_MODELS_CACHE:
                WHISPER_MODELS_LAST_USED[model_size] = time.time()
                return WHISPER_MODELS_CACHE[model_size]

        logger.info(f"Loading Whisper model '{model_size}'...")
        try:
            device = whisper_settings.get("device", "cpu")
            compute_type = whisper_settings.get("compute_type", "int8")
            device_index = whisper_settings.get("device_index", 0)

            model = WhisperModel(
                model_size,
                device=device,
                device_index=device_index,
                compute_type=compute_type,
                cpu_threads=max(1, os.cpu_count() // 2),
                num_workers=1
            )

            # Add the new model to the cache under lock
            with _cache_lock:
                WHISPER_MODELS_CACHE[model_size] = model
                WHISPER_MODELS_LAST_USED[model_size] = time.time()

            logger.info(f"Model '{model_size}' loaded (device={device}, compute={compute_type})")
            return model

        except Exception as e:
            logger.error(f"Model '{model_size}' failed to load: {str(e)}", exc_info=True)
            raise RuntimeError(f"Whisper model initialization failed: {e}") from e

def _get_or_create_model_lock(model_size: str) -> threading.Lock:
    """Thread-safe lock acquisition with minimal global contention"""
    # Fast path: lock already exists
    if model_size in _model_locks:
        return _model_locks[model_size]

    # Slow path: create lock under global lock
    with _global_lock:
        return _model_locks.setdefault(model_size, threading.Lock())

def get_piper_voice(model_name: str, tts_settings: dict | None) -> "PiperVoice":
    """
    Load (or download + load) a Piper voice in a robust way:
      - Try Python API helpers (get_voices, ensure_voice_exists/find_voice, download_voice)
      - On any failure, try CLI fallback (download_voice_cli)
      - Attempt to locate model files after download (search subdirs)
      - Try re-importing piper if bindings were previously unavailable
    """
    # ----- Defensive normalization -----
    if tts_settings is None or not isinstance(tts_settings, dict):
        logger.debug("get_piper_voice: normalizing tts_settings (was %r)", tts_settings)
        tts_settings = {}

    model_dir_val = tts_settings.get("model_dir", None)
    if model_dir_val is None:
        model_dir = Path(str(PATHS.TTS_MODELS_DIR))
    else:
        try:
            model_dir = Path(model_dir_val)
        except Exception:
            logger.warning("Could not coerce tts_settings['model_dir']=%r to Path; using default.", model_dir_val)
            model_dir = Path(str(PATHS.TTS_MODELS_DIR))
    model_dir.mkdir(parents=True, exist_ok=True)

    # If PiperVoice already cached, reuse
    if model_name in PIPER_VOICES_CACHE:
        logger.info("Reusing cached Piper voice '%s'.", model_name)
        return PIPER_VOICES_CACHE[model_name]

    with get_model_semaphore():
        if model_name in PIPER_VOICES_CACHE:
            return PIPER_VOICES_CACHE[model_name]

        # If Python bindings are missing, attempt CLI download first (and try re-import)
        if PiperVoice is None:
            logger.info("Piper Python bindings missing; attempting CLI download fallback for '%s' before failing import.", model_name)
            cli_ok = False
            try:
                cli_ok = download_voice_cli(model_name, model_dir)
            except Exception as e:
                logger.warning("CLI download attempt raised: %s", e)
                cli_ok = False

            if cli_ok:
                # attempt to re-import piper package (maybe import issue was transient)
                try:
                    importlib.invalidate_caches()
                    piper_mod = importlib.import_module("piper")
                    from piper import PiperVoice as _PiperVoice  # noqa: F401
                    from piper import SynthesisConfig as _SynthesisConfig  # noqa: F401
                    globals().update({"PiperVoice": _PiperVoice, "SynthesisConfig": _SynthesisConfig})
                    logger.info("Successfully re-imported piper after CLI download.")
                except Exception:
                    logger.warning("Could not import piper after CLI download; bindings still unavailable.")
            # If bindings still absent, we cannot load models; raise helpful error
            if PiperVoice is None:
                raise RuntimeError(
                    "Piper Python bindings are not installed or failed to import. "
                    "Tried CLI download fallback but python bindings are still unavailable. "
                    "Please install 'piper-tts' in the runtime used by this process."
                )

        # Now we have Piper bindings (or they were present to begin with). Attempt Python helpers.
        onnx_path = None
        config_path = None

        # Prefer using get_voices to update the index if available
        voices_info = None
        try:
            if get_voices:
                try:
                    voices_info = get_voices(str(model_dir), update_voices=True)
                except TypeError:
                    # some versions may not support update_voices kwarg
                    voices_info = get_voices(str(model_dir))
        except Exception as e:
            logger.debug("get_voices failed or unavailable: %s", e)
            voices_info = None

        try:
            # Preferred modern helpers
            if ensure_voice_exists and find_voice:
                try:
                    ensure_voice_exists(model_name, [model_dir], model_dir, voices_info)
                    onnx_path, config_path = find_voice(model_name, [model_dir])
                except Exception as e:
                    # Could be VoiceNotFoundError or other download error
                    logger.warning("ensure/find voice failed for %s: %s", model_name, e)
                    raise
            elif download_voice:
                # older API: call download helper directly
                try:
                    download_voice(model_name, model_dir)
                    # attempt to locate files
                    onnx_path = model_dir / f"{model_name}.onnx"
                    config_path = model_dir / f"{model_name}.onnx.json"
                except Exception:
                    logger.warning("download_voice failed for %s", model_name)
                    raise
            else:
                # No python download helper available
                raise RuntimeError("No Python download helper available in installed piper package.")
        except Exception as py_exc:
            # Python helper route failed; try CLI fallback BEFORE giving up
            logger.info("Python download route failed for '%s' (%s). Trying CLI fallback...", model_name, py_exc)
            try:
                cli_ok = download_voice_cli(model_name, model_dir)
            except Exception as e:
                logger.warning("CLI fallback attempt raised: %s", e)
                cli_ok = False

            if not cli_ok:
                # If CLI also failed, re-raise the original python exception to preserve context
                logger.error("Both Python download helpers and CLI fallback failed for '%s'.", model_name)
                raise

            # CLI succeeded (or at least returned success) — try to find files on disk
            onnx_path, config_path = _find_model_files(model_name, model_dir)
            if not (onnx_path and config_path):
                # maybe CLI wrote into a nested dir or different name; try to search broadly
                logger.info("Could not find model files after CLI download in %s; attempting broader search...", model_dir)
                onnx_path, config_path = _find_model_files(model_name, model_dir)
                if not (onnx_path and config_path):
                    logger.error("Model files still missing after CLI fallback for '%s'.", model_name)
                    raise RuntimeError(f"Piper voice files for '{model_name}' missing after CLI fallback.")
            # continue to loading below

        # Final safety check and last-resort search
        if not (onnx_path and config_path):
            onnx_path, config_path = _find_model_files(model_name, model_dir)

        if not (onnx_path and config_path):
            raise RuntimeError(f"Piper voice files for '{model_name}' are missing after attempts to download.")

        # Load the PiperVoice
        try:
            use_cuda = bool(tts_settings.get("use_cuda", False))
            voice = PiperVoice.load(str(onnx_path), config_path=str(config_path), use_cuda=use_cuda)
            PIPER_VOICES_CACHE[model_name] = voice
            logger.info("Loaded Piper voice '%s' from %s", model_name, onnx_path)
            return voice
        except Exception as e:
            logger.exception("Failed to load Piper voice '%s' from files (%s, %s): %s", model_name, onnx_path, config_path, e)
            raise


def _find_model_files(model_name: str, model_dir: Path):
    """
    Try multiple strategies to find onnx and config files for a given model_name under model_dir.
    Returns (onnx_path, config_path) or (None, None).
    """
    # direct files in model_dir
    onnx = model_dir / f"{model_name}.onnx"
    cfg = model_dir / f"{model_name}.onnx.json"
    if onnx.exists() and cfg.exists():
        return onnx, cfg

    # possible alternative names or nested directories: search recursively
    matches_onnx = list(model_dir.rglob(f"{model_name}*.onnx"))
    matches_cfg = list(model_dir.rglob(f"{model_name}*.onnx.json"))
    if matches_onnx and matches_cfg:
        # prefer same directory match
        for o in matches_onnx:
            for c in matches_cfg:
                if o.parent == c.parent:
                    return o, c
        # otherwise return first matches
        return matches_onnx[0], matches_cfg[0]

    # last-resort: any onnx + any json in same subdir that contain model name token
    for o in model_dir.rglob("*.onnx"):
        if model_name in o.name:
            # try find any matching json in same dir
            cands = list(o.parent.glob("*.onnx.json"))
            if cands:
                return o, cands[0]

    return None, None


# ---------------------------
# CLI: list available voices
# ---------------------------
def list_voices_cli(timeout: int = 30, python_executables: Optional[List[str]] = None) -> List[str]:
    """
    Run `python -m piper.download_voices` (no args) and parse output into a list of voice IDs.
    Returns [] on failure.
    """
    if python_executables is None:
        python_executables = [sys.executable, "python3", "python"]

    # Regex: voice ids look like en_US-lessac-medium (letters/digits/._-)
    voice_regex = re.compile(r'^([A-Za-z0-9_\-\.]+)')

    for py in python_executables:
        cmd = [py, "-m", "piper.download_voices"]
        try:
            logger.debug("Trying Piper CLI list: %s", shlex.join(cmd))
            cp = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=timeout,
            )
            out = cp.stdout.strip()
            # If stdout empty, sometimes the script writes to stderr
            if not out:
                out = cp.stderr.strip()

            if not out:
                logger.debug("Piper CLI listed nothing (empty output) for %s", py)
                continue

            voices = []
            for line in out.splitlines():
                line = line.strip()
                if not line:
                    continue
                # Try to extract first token that matches voice id pattern
                m = voice_regex.match(line)
                if m:
                    v = m.group(1)
                    # basic sanity: avoid capturing words like 'Available' or headings
                    if re.search(r'\d', v) or '-' in v or '_' in v or '.' in v:
                        voices.append(v)
                    else:
                        # allow alphabetic tokens too (defensive)
                        voices.append(v)
                else:
                    # Also handle lines like " - en_US-lessac-medium: description"
                    parts = re.split(r'[:\s]+', line)
                    if parts:
                        candidate = parts[0].lstrip('-').strip()
                        if candidate:
                            voices.append(candidate)
            # Dedupe while preserving order
            seen = set()
            dedup = []
            for v in voices:
                if v not in seen:
                    seen.add(v)
                    dedup.append(v)
            logger.info("Piper CLI list returned %d voices via %s", len(dedup), py)
            return dedup
        except subprocess.CalledProcessError as e:
            logger.debug("Piper CLI list (%s) non-zero exit. stdout=%s stderr=%s", py, e.stdout, e.stderr)
        except FileNotFoundError:
            logger.debug("Python executable not found: %s", py)
        except subprocess.TimeoutExpired:
            logger.warning("Piper CLI list timed out for %s", py)
        except Exception as e:
            logger.exception("Unexpected error running Piper CLI list with %s: %s", py, e)

    logger.error("All Piper CLI list attempts failed.")
    return []

# ---------------------------
# CLI: download a voice
# ---------------------------
def download_voice_cli(model_name: str, model_dir: Path, python_executables: Optional[List[str]] = None, timeout: int = 300) -> bool:
    """
    Try to download a Piper voice using CLI:
      python -m piper.download_voices <model_name> --data-dir <model_dir>
    Returns True if the CLI ran and expected files exist afterwards (best effort).
    """
    if python_executables is None:
        python_executables = [sys.executable, "python3", "python"]

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    for py in python_executables:
        cmd = [py, "-m", "piper.download_voices", model_name, "--data-dir", str(model_dir)]
        try:
            logger.info("Trying Piper CLI download: %s", shlex.join(cmd))
            cp = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
                timeout=timeout,
            )
            logger.debug("Piper CLI download stdout: %s", cp.stdout)
            logger.debug("Piper CLI download stderr: %s", cp.stderr)
            # Heuristic success check
            onnx = model_dir / f"{model_name}.onnx"
            cfg = model_dir / f"{model_name}.onnx.json"
            if onnx.exists() and cfg.exists():
                logger.info("Piper CLI created expected files for %s", model_name)
                return True
            # Some versions might create nested dirs; treat non-error CLI execution as success (caller will re-check)
            return True
        except subprocess.CalledProcessError as e:
            logger.warning("Piper CLI (%s) returned non-zero exit. stdout: %s; stderr: %s", py, e.stdout, e.stderr)
        except FileNotFoundError:
            logger.debug("Python executable %s not found.", py)
        except subprocess.TimeoutExpired:
            logger.warning("Piper CLI call timed out for python %s", py)
        except Exception as e:
            logger.exception("Unexpected error running Piper CLI download with %s: %s", py, e)

    logger.error("All Piper CLI attempts failed for model %s", model_name)
    return False

# ---------------------------
# Safe get_voices wrapper
# ---------------------------
def safe_get_voices(model_dir: Path) -> List[Dict]:
    """
    Try to call the in-Python get_voices(..., update_voices=True) and return a list of dicts.
    If that fails, fall back to list_voices_cli() and return a list of simple dicts:
      [{"id": "en_US-lessac-medium", "name": "...", "local": False}, ...]
    Keeps the shape flexible so your existing endpoint can use it with minimal changes.
    """
    # Prefer Python API if available
    try:
        if get_voices:  # get_voices imported earlier in your file
            # Ensure up-to-date index (like CLI)
            raw = get_voices(str(model_dir), update_voices=True)
            # get_voices may already return the desired structure; normalise to a list of dicts
            if isinstance(raw, dict):
                # some versions return mapping id->meta
                items = []
                for vid, meta in raw.items():
                    d = {"id": vid}
                    if isinstance(meta, dict):
                        d.update(meta)
                    items.append(d)
                return items
            elif isinstance(raw, list):
                return raw
            else:
                # unknown format -> fall back to CLI
                logger.debug("get_voices returned unexpected type; falling back to CLI list.")
    except Exception as e:
        logger.warning("In-Python get_voices failed: %s. Falling back to CLI listing.", e)

    # CLI fallback: parse voice ids and create simple dicts
    cli_list = list_voices_cli()
    results = [{"id": vid, "name": vid, "local": False} for vid in cli_list]
    return results

def list_kokoro_voices_cli(timeout: int = 60) -> List[str]:
    """
    Run `kokoro-tts --help-voices` and parse the output for available models.
    Returns [] on failure.
    """
    model_path = PATHS.KOKORO_MODEL_FILE
    voices_path = PATHS.KOKORO_VOICES_FILE
    if not (model_path.exists() and voices_path.exists()):
        logger.warning("Cannot list Kokoro TTS voices because model/voices files are missing.")
        return []

    cmd = ["kokoro-tts", "--help-voices", "--model", str(model_path), "--voices", str(voices_path)]
    try:
        logger.info("Trying Kokoro TTS CLI list: %s", shlex.join(cmd))
        cp = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
            timeout=timeout,
        )
        out = cp.stdout.strip()
        if not out:
            out = cp.stderr.strip()

        if not out:
            logger.warning("Kokoro TTS CLI list returned no output.")
            return []

        voices = []
        voice_pattern = re.compile(r'^\s*\d+\.\s+([a-z]{2,3}_[a-zA-Z0-9]+)$')
        for line in out.splitlines():
            line = line.strip()
            match = voice_pattern.match(line)
            if match:
                voices.append(match.group(1))

        logger.info("Kokoro TTS CLI list returned %d voices.", len(voices))
        return sorted(list(set(voices)))
    except FileNotFoundError:
        logger.info("Kokoro TTS ('kokoro-tts' command) not found in PATH. Kokoro TTS support disabled.")
        return []
    except subprocess.CalledProcessError as e:
        logger.error("Kokoro TTS CLI list command failed. stderr: %s", e.stderr[:1000])
        logger.error("Kokoro TTS CLI list command failed. stdout: %s", e.stdout[:1000])
        return []
    except subprocess.TimeoutExpired:
        logger.warning("Kokoro TTS CLI list command timed out.")
        return []
    except Exception as e:
        logger.exception("Unexpected error running Kokoro TTS CLI list: %s", e)
        return []

def list_kokoro_languages_cli(timeout: int = 60) -> List[str]:
    """
    Run `kokoro-tts --help-languages` and parse the output for available languages.
    Returns [] on failure.
    """
    model_path = PATHS.KOKORO_MODEL_FILE
    voices_path = PATHS.KOKORO_VOICES_FILE
    if not (model_path.exists() and voices_path.exists()):
        logger.warning("Cannot list Kokoro TTS languages because model/voices files are missing.")
        return []

    cmd = ["kokoro-tts", "--help-languages", "--model", str(model_path), "--voices", str(voices_path)]
    try:
        logger.debug("Trying Kokoro TTS language list: %s", shlex.join(cmd))
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True, timeout=timeout)
        out = cp.stdout.strip()
        if not out:
            out = cp.stderr.strip()

        if not out:
            logger.warning("Kokoro TTS language list returned no output.")
            return []

        languages = []
        lang_pattern = re.compile(r'^\s*([a-z]{2,3}(?:-[a-z]{2,3})?)$')
        for line in out.splitlines():
            line = line.strip()
            if line.lower().startswith("supported languages"):
                continue
            match = lang_pattern.match(line)
            if match:
                languages.append(match.group(1))

        logger.info("Kokoro TTS language list returned %d languages.", len(languages))
        return sorted(list(set(languages)))
    except FileNotFoundError:
        logger.info("Kokoro TTS ('kokoro-tts' command) not found in PATH. Kokoro TTS support disabled.")
        return []
    except subprocess.CalledProcessError as e:
        logger.error("Kokoro TTS language list command failed. stderr: %s", e.stderr[:1000])
        logger.error("Kokoro TTS language list command failed. stdout: %s", e.stdout[:1000])
        return []
    except subprocess.TimeoutExpired:
        logger.warning("Kokoro TTS language list command timed out.")
        return []
    except Exception as e:
        logger.exception("Unexpected error running Kokoro TTS language list: %s", e)
        return []


# ---------------------------
# Voice list for the UI
# ---------------------------
PIPER_VOICES_JSON_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/voices.json?download=true"
TTS_VOICES_CACHE_FILE = PATHS.DATA_DIR / "tts_voices.json"
TTS_VOICES_TTL_SECONDS = 24 * 3600
TTS_VOICES_RETRY_SECONDS = 300  # after an incomplete listing (offline, Kokoro models still downloading, ...)
_tts_voices_memo: Optional[tuple] = None  # (expires_at, voices, cache key)
_tts_voices_lock = threading.Lock()


def installed_tts_engines() -> List[str]:
    engines = []
    if PiperVoice is not None:
        engines.append("piper")
    if shutil.which("kokoro-tts"):
        engines.append("kokoro")
    if phonon_available():
        engines.append("phonon")
    if qwen3_available(_tts_engine_settings("qwen3")):
        engines.append("qwen3")
    return engines


def _tts_engine_settings(engine_name: str) -> dict:
    settings = APP_CONFIG.get("tts_settings", {}).get(engine_name)
    return settings if isinstance(settings, dict) else {}


def _tts_voices_cache_key() -> list:
    """The cached voice list is rebuilt when the engines or the settings that shape the list change."""
    qwen3 = _tts_engine_settings("qwen3")
    return [installed_tts_engines(), _tts_engine_settings("phonon"), [qwen3.get("languages"), qwen3.get("speakers")]]


def _piper_model_dir() -> Path:
    configured = APP_CONFIG.get("tts_settings", {}).get("piper", {}).get("model_dir")
    return Path(configured) if configured else PATHS.TTS_MODELS_DIR


def _local_piper_voices(model_dir: Path) -> List[dict]:
    """Voices already downloaded into model_dir; they work without internet access."""
    try:
        return [{"id": onnx.stem, "name": onnx.stem, "local": True}
                for onnx in sorted(model_dir.glob("*.onnx")) if onnx.with_name(onnx.name + ".json").exists()]
    except OSError:
        return []


def _remote_piper_voices() -> List[dict]:
    """Piper's voice catalogue (voices.json on Hugging Face), with language names to group the voices by."""
    response = httpx.get(PIPER_VOICES_JSON_URL, follow_redirects=True, timeout=20)
    response.raise_for_status()
    voices = []
    for voice_id, meta in response.json().items():
        meta = meta if isinstance(meta, dict) else {}
        language = meta.get("language") if isinstance(meta.get("language"), dict) else {}
        language_name = language.get("name_english") or language.get("code") or voice_id.split("-")[0]
        if language.get("country_english"):
            language_name = f"{language_name} ({language['country_english']})"
        name = f"{meta['name']} ({meta['quality']})" if meta.get("name") and meta.get("quality") else voice_id
        voices.append({"id": voice_id, "name": name, "language": {"name": language_name}, "local": False})
    return voices


def list_piper_voices(model_dir: Path) -> tuple:
    """Returns (voices, complete); complete is False when only the downloaded voices could be listed."""
    complete = True
    try:
        # Older piper releases have a Python API for this; piper-tts >= 1.3 only a CLI, which fetches
        # the same catalogue without a timeout.
        remote = safe_get_voices(model_dir) if get_voices else _remote_piper_voices()
    except Exception as e:
        logger.warning("Could not fetch the Piper voice catalogue (%s); only downloaded voices are offered.", e)
        remote, complete = [], False
    voices = {v["id"]: dict(v) for v in remote if isinstance(v, dict) and v.get("id")}
    for local in _local_piper_voices(model_dir):
        voices.setdefault(local["id"], local)["local"] = True
    return list(voices.values()), complete


def _collect_tts_voices() -> tuple:
    """Returns (voices, complete) for all installed engines."""
    voices, complete = [], True
    if PiperVoice is not None:
        piper_voices, complete = list_piper_voices(_piper_model_dir())
        for voice in piper_voices:
            voice["name"] = f"Piper: {voice.get('name') or voice['id']}"
            voice["id"] = f"piper/{voice['id']}"
            voices.append(voice)
    if shutil.which("kokoro-tts"):
        kokoro_voices, kokoro_langs = list_kokoro_voices_cli(), list_kokoro_languages_cli()
        if not (kokoro_voices and kokoro_langs):
            complete = False  # e.g. the model files are still being downloaded
        for lang in kokoro_langs:
            for voice in kokoro_voices:
                voices.append({"id": f"kokoro/{lang}/{voice}", "name": f"Kokoro ({lang}): {voice}",
                               "language": {"name": f"Kokoro: {lang}"}, "local": True})
    if phonon_available():
        phonon_voices, phonon_complete = list_phonon_voices(_tts_engine_settings("phonon"))
        voices += phonon_voices
        complete = complete and phonon_complete
    if qwen3_available(_tts_engine_settings("qwen3")):
        voices += list_qwen3_voices(_tts_engine_settings("qwen3"))
    return sorted(voices, key=lambda v: v["name"]), complete


def _read_tts_voices_cache(key: list) -> Optional[tuple]:
    try:
        data = json.loads(TTS_VOICES_CACHE_FILE.read_text(encoding="utf8"))
        if data.get("key") == key and float(data["expires"]) > time.time() and isinstance(data["voices"], list):
            return float(data["expires"]), data["voices"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None


def available_tts_voices() -> List[dict]:
    """
    The voices of the installed TTS engines. Listing them is slow, so the result is kept in memory
    and in DATA_DIR, shared by all worker processes: for a day, or for a few minutes when the
    listing was incomplete. Blocking; call it from a thread.
    """
    global _tts_voices_memo
    key = json.loads(json.dumps(_tts_voices_cache_key(), default=str))  # as it is read back from the file
    memo = _tts_voices_memo
    if memo and memo[2] == key and memo[0] > time.time():
        return memo[1]
    with _tts_voices_lock:
        memo = _tts_voices_memo
        if memo and memo[2] == key and memo[0] > time.time():
            return memo[1]
        cached = _read_tts_voices_cache(key)
        if cached is None:
            with open(PATHS.DATA_DIR / ".tts_voices.lock", "w") as lock_file:
                # One process lists the voices; the others wait for its result instead of repeating the work.
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                cached = _read_tts_voices_cache(key)
                if cached is None:
                    try:
                        voices, complete = _collect_tts_voices()
                    except Exception:
                        logger.exception("Could not list TTS voices.")
                        voices, complete = [], False
                    expires = time.time() + (TTS_VOICES_TTL_SECONDS if complete and voices else TTS_VOICES_RETRY_SECONDS)
                    tmp_file = TTS_VOICES_CACHE_FILE.with_name(f"{TTS_VOICES_CACHE_FILE.name}.tmp-{os.getpid()}")
                    try:
                        tmp_file.write_text(json.dumps({"key": key, "expires": expires, "voices": voices}), encoding="utf8")
                        tmp_file.replace(TTS_VOICES_CACHE_FILE)
                    except OSError as e:
                        logger.warning(f"Could not cache the TTS voice list: {e}")
                    cached = (expires, voices)
        _tts_voices_memo = (*cached, key)
        return cached[1]


def run_command(
    argv: List[str],
    timeout: int = 300,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    """
    Executes a command with resource limits and a timeout. Output goes to temp files, not
    pipes (a chatty tool can't block on a full pipe), and on timeout the whole process
    group is killed. Returns the tail of stdout/stderr; raises Exception on failure.
    """
    printable = " ".join(shlex.quote(s) for s in argv)
    logger.debug("Executing command: %s with timeout=%ss", printable, timeout)
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        try:
            proc = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, cwd=cwd, env=env,
                preexec_fn=_limit_resources_preexec, start_new_session=True,
            )
        except FileNotFoundError:
            msg = f"Command not found: {argv[0]}"
            logger.error(msg)
            raise Exception(msg) from None
        except Exception as e:
            msg = f"Unexpected error launching command: {e}"
            logger.exception(msg)
            raise Exception(msg) from e
        try:
            returncode = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc)
            msg = f"Command timed out after {timeout}s: {printable}"
            logger.error(msg)
            raise Exception(msg) from None
        stdout, stderr = _read_tail(out_f), _read_tail(err_f)
    if returncode != 0:
        msg = f"Command failed with exit code {returncode}. Stderr: {stderr[-1000:]}"
        logger.error(msg)
        raise Exception(msg)
    logger.debug("Command completed successfully: %s", printable)
    return subprocess.CompletedProcess(args=argv, returncode=returncode, stdout=stdout, stderr=stderr)

class CommandFailed(Exception):
    """A child process ended with an error; `output` is the end of what it wrote to stdout and stderr."""

    def __init__(self, message: str, output: str):
        super().__init__(message)
        self.output = output


def run_cancellable_command(
    db: Session,
    job_id: str,
    command: List[str],
    timeout: float,
    label: str = "Conversion",
    env: Optional[dict] = None,
    cwd: Optional[Path] = None,
    max_file_bytes: int = 0,
) -> subprocess.CompletedProcess:
    """
    Runs a program for a job and polls the database for cancellation. Raises an exception on
    failure, timeout and cancellation, after killing the whole process group. `max_file_bytes`
    limits the size of every file the program writes.
    """
    output_snippet = 4000

    def limit_resources():
        _limit_resources_preexec()
        if max_file_bytes:
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))

    logger.debug("Launching subprocess: %s", " ".join(shlex.quote(c) for c in command))
    with tempfile.TemporaryFile() as out_f, tempfile.TemporaryFile() as err_f:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, env=env, cwd=cwd,
                                preexec_fn=limit_resources, start_new_session=True)
        start = time.monotonic()
        while True:
            try:
                ret = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                ret = None
            if ret is not None:
                out, err = _read_tail(out_f, output_snippet), _read_tail(err_f, output_snippet)
                if ret != 0:
                    raise CommandFailed(f"{label} command failed (rc={ret}): {err}", f"{out}\n{err}")
                return subprocess.CompletedProcess(args=command, returncode=ret, stdout=out, stderr=err)

            job_status = _current_job_status(db, job_id)
            if job_status in (None, "cancelled"):
                logger.info("Job %s was %s; terminating its process.", job_id, job_status or "deleted")
                _kill_process_tree(proc)
                raise Exception(f"{label} cancelled")
            if timeout and time.monotonic() - start > timeout:
                logger.warning("%s command timed out after %ss; terminating.", label, timeout)
                _kill_process_tree(proc)
                raise Exception(f"{label} command timed out after {timeout:g}s")


class SrtFormatter:
    def __init__(self):
        self.segment_count = 0

    def _format_time(self, seconds):
        delta = timedelta(seconds=seconds)
        hours, remainder = divmod(int(delta.total_seconds()), 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = int((delta.total_seconds() % 1) * 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"

    def format_segment(self, segment):
        self.segment_count += 1
        start_time = self._format_time(segment.start)
        end_time = self._format_time(segment.end)
        return f"{self.segment_count}\n{start_time} --> {end_time}\n{segment.text.strip()}\n\n"

# --- TASK RUNNERS ---
WHISPER_LANGUAGES = (
    ("", "Auto-detect"),
    ("en", "English (en)"),
    ("es", "Spanish (es)"),
    ("fr", "French (fr)"),
    ("de", "German (de)"),
    ("it", "Italian (it)"),
    ("pt", "Portuguese (pt)"),
    ("nl", "Dutch (nl)"),
    ("pl", "Polish (pl)"),
    ("ru", "Russian (ru)"),
    ("uk", "Ukrainian (uk)"),
    ("tr", "Turkish (tr)"),
    ("ar", "Arabic (ar)"),
    ("hi", "Hindi (hi)"),
    ("ja", "Japanese (ja)"),
    ("ko", "Korean (ko)"),
    ("zh", "Chinese (zh)"),
    ("sv", "Swedish (sv)"),
    ("no", "Norwegian (no)"),
    ("da", "Danish (da)"),
    ("fi", "Finnish (fi)"),
    ("cs", "Czech (cs)"),
    ("el", "Greek (el)"),
    ("he", "Hebrew (he)"),
    ("vi", "Vietnamese (vi)"),
    ("th", "Thai (th)"),
    ("id", "Indonesian (id)"),
)


@huey.task()
def run_transcription_task(
    job_id: str,
    input_path_str: str,
    output_path_str: str,
    model_size: str,
    whisper_settings: dict,
    app_config: dict,
    base_url: str,
    generate_timestamps: bool = False,
    language: Optional[str] = None,
):
    db = SessionLocal()
    input_path = Path(input_path_str)
    output_path = Path(output_path_str)

    # --- Constants ---
    DB_POLL_INTERVAL_SECONDS = 1

    try:
        job = get_job(db, job_id)
        if not job:
            logger.warning(f"Job {job_id} not found. Aborting task.")
            return
        if job.status == 'cancelled':
            logger.info(f"Job {job_id} was already cancelled before starting. Aborting.")
            return
        allowed_models = whisper_settings.get("allowed_models")
        if allowed_models is not None and model_size not in allowed_models:
            raise ValueError(f"Whisper model '{model_size}' is not in allowed_models.")
        validated_language = validate_whisper_language(language)

        update_job_status(db, job_id, "processing", progress=0)

        model = get_whisper_model(model_size, whisper_settings)
        logger.info(
            "Starting transcription for job %s with model '%s' (language=%s)",
            job_id,
            model_size,
            validated_language or "auto",
        )
        
        transcribe_args = {"beam_size": 5}
        if validated_language:
            transcribe_args["language"] = validated_language
        # For SRT format, we need segment timestamps which are generated by default
        # The 'word_timestamps' parameter is for even more granular word-level timestamps
        # which are not needed for basic SRT format

        segments_generator, info = model.transcribe(str(input_path), **transcribe_args)
        
        logger.info(f"Detected language: {info.language} with probability {info.language_probability:.2f} for a duration of {info.duration:.2f}s")

        last_update_time = time.time()

        update_job_status(db, job_id, "processing", progress=5)
        logger.info(f"Transcription job {job_id} started, progress at 5%")

        tmp_output_path = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")

        preview_segments = []
        PREVIEW_MAX_LENGTH = 1000
        current_preview_length = 0
        srt_formatter = SrtFormatter() if generate_timestamps else None

        with tmp_output_path.open("w", encoding="utf-8") as f:
            for segment in segments_generator:
                segment_text = segment.text.strip()
                f.write(srt_formatter.format_segment(segment) if srt_formatter else segment_text + "\n")

                if current_preview_length < PREVIEW_MAX_LENGTH:
                    preview_segments.append(segment_text)
                    current_preview_length += len(segment_text)

                current_time = time.time()
                if current_time - last_update_time > DB_POLL_INTERVAL_SECONDS:
                    last_update_time = current_time
                    # Still in use: the idle-model eviction must not unload it (the next job would
                    # then load a second copy while this one still holds the first).
                    with _cache_lock:
                        if model_size in WHISPER_MODELS_CACHE:
                            WHISPER_MODELS_LAST_USED[model_size] = current_time
                    if _current_job_status(db, job_id) in (None, 'cancelled'):
                        logger.info(f"Job {job_id} cancelled or deleted during transcription. Stopping.")
                        return
                    if info.duration > 0:
                        progress = min(99, int((segment.end / info.duration) * 100))
                        update_job_status(db, job_id, "processing", progress=progress)

        tmp_output_path.replace(output_path)

        transcript_preview = " ".join(preview_segments)
        if len(transcript_preview) > PREVIEW_MAX_LENGTH:
            transcript_preview = transcript_preview[:PREVIEW_MAX_LENGTH] + "..."

        mark_job_as_completed(db, job_id, output_filepath_str=output_path_str, preview=transcript_preview)
        logger.info(f"Transcription for job {job_id} completed successfully.")

    except Exception as e:
        logger.exception(f"An unexpected error occurred during transcription for job {job_id}")
        update_job_status(db, job_id, "failed", error=str(e))

    finally:
        # This block executes whether the task succeeded, failed, or was cancelled and returned.
        logger.debug(f"Performing cleanup for job {job_id}")

        # Clean up the temporary file if it still exists (e.g., due to cancellation)
        if 'tmp_output_path' in locals() and tmp_output_path.exists():
            try:
                tmp_output_path.unlink()
                logger.debug(f"Removed temporary file: {tmp_output_path}")
            except OSError as e:
                logger.error(f"Error removing temporary file {tmp_output_path}: {e}")

        # Clean up the original input file
        try:
            # First, ensure we are not deleting from an unexpected directory
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])
            input_path.unlink(missing_ok=True)
            logger.debug(f"Removed input file: {input_path}")
        except Exception as e:
            logger.exception(f"Failed to cleanup input file {input_path} for job {job_id}: {e}")

        if db:
            db.close()

        # If this was a sub-job, trigger a progress update for its parent.
        db_for_check = SessionLocal()
        try:
            job = get_job(db_for_check, job_id)
            if job and job.parent_job_id:
                _update_parent_zip_job_progress(job.parent_job_id)
        finally:
            db_for_check.close()

        # Send notification last, after all state has been finalized.
        send_webhook_notification(job_id, app_config, base_url)


def finish_task(job_id: str, app_config: dict, base_url: str):
    """Last step of a task: updates the batch the job belongs to and sends the webhook."""
    db = SessionLocal()
    try:
        job = get_job(db, job_id)
        parent_job_id = job.parent_job_id if job else None
    finally:
        db.close()
    if parent_job_id:
        _update_parent_zip_job_progress(parent_job_id)
    send_webhook_notification(job_id, app_config, base_url)


def _fetch_media(job_id: str, url: str, download_dir: Path, app_config: dict, output_suffix: str) -> Optional[tuple]:
    """
    Downloads the audio behind a link and turns the job into one for an uploaded file with the
    title of the recording. Returns (input path, output path), or None if there is nothing to do.
    """
    settings = app_config.get("url_import_settings", {})
    max_bytes = int(app_config.get("app_settings", {}).get("max_file_size_bytes", 100 * 1024 * 1024))
    db = SessionLocal()
    try:
        job = get_job(db, job_id)
        if not job or job.status == "cancelled":
            return None
        update_job_status(db, job_id, "processing", progress=0)
        validate_media_url(url)
        download_dir.mkdir(parents=True, exist_ok=True)
        with GuardedProxy() as proxy:
            command = build_download_command(url, download_dir, proxy.url, max_bytes, float(settings.get("max_duration_minutes") or 0))
            try:
                output = run_cancellable_command(
                    db, job_id, command, timeout=float(settings.get("timeout") or 3600), label="Download",
                    env=download_environment(download_dir), cwd=download_dir, max_file_bytes=max_bytes,
                ).stdout
            except CommandFailed as e:
                raise ValueError(explain_failure(e.output)) from e
        media_path, title = find_download(download_dir)
        if media_path is None:
            raise ValueError(explain_failure(output))
        if _current_job_status(db, job_id) in (None, "cancelled"):
            return None

        file_name = f"{title or 'recording'}{media_path.suffix}"
        output_path = PATHS.PROCESSED_DIR / f"{Path(safe_basename(file_name)).stem}_{job_id}{output_suffix}"
        job = get_job(db, job_id)
        job.original_filename = file_name
        job.input_filepath = str(media_path)
        job.input_filesize = media_path.stat().st_size
        job.processed_filepath = str(output_path)
        db.commit()
        return media_path, output_path
    except Exception as e:
        logger.exception(f"Could not fetch the audio for job {job_id}")
        update_job_status(db, job_id, "failed", error=f"Could not fetch the audio: {e}")
        return None
    finally:
        db.close()


@huey.task()
def run_url_transcription_task(job_id: str, url: str, model_size: str, whisper_settings: dict, app_config: dict, base_url: str, generate_timestamps: bool = False,
                               language: Optional[str] = None):
    """Downloads the audio behind a link (see filewizard/media_fetch.py) and transcribes it."""
    download_dir = PATHS.CHUNK_TMP_DIR / f"url_{job_id}"
    try:
        fetched = _fetch_media(job_id, url, download_dir, app_config, ".srt" if generate_timestamps else ".txt")
        if fetched:
            # Also reports the result, like the transcription of an uploaded file.
            run_transcription_task.call_local(job_id, str(fetched[0]), str(fetched[1]), model_size, whisper_settings,
                                              app_config, base_url, generate_timestamps=generate_timestamps, language=language)
        else:
            finish_task(job_id, app_config, base_url)
    finally:
        shutil.rmtree(download_dir, ignore_errors=True)


# Characters per call of a speech engine. Kokoro loads its model for every call, so it gets more at once.
TTS_CHUNK_CHARS = 500
KOKORO_CHUNK_CHARS = 4000


def _piper_synthesizer(voice_name: str, settings: dict):
    voice = get_piper_voice(voice_name, settings)
    synthesis_config = None
    params = settings.get("synthesis_config")
    if SynthesisConfig and isinstance(params, dict):
        # The settings keep the name "noise_w" that older Piper versions used.
        values = {"length_scale": params.get("length_scale"), "noise_scale": params.get("noise_scale"),
                  "noise_w_scale": params.get("noise_w_scale", params.get("noise_w"))}
        synthesis_config = SynthesisConfig(**{key: float(value) for key, value in values.items() if value is not None})

    def synthesize(text: str) -> tuple:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(voice.config.sample_rate)
            voice.synthesize_wav(text, wav_file, synthesis_config)
        buffer.seek(0)
        return read_wav(buffer)

    return synthesize


def _kokoro_synthesizer(lang: str, voice_name: str, settings: dict, run: Callable, work_dir: Path):
    command_template = settings.get("command_template")
    if not command_template:
        raise ValueError("Kokoro TTS command_template is not defined in settings.")
    text_path, wav_path = work_dir / "text.txt", work_dir / "speech.wav"
    command = validate_and_build_command(command_template, {
        "input": str(text_path), "output": str(wav_path), "lang": lang, "model_name": voice_name,
        "model_path": str(PATHS.KOKORO_MODEL_FILE), "voices_path": str(PATHS.KOKORO_VOICES_FILE),
    })

    def synthesize(text: str) -> tuple:
        text_path.write_text(text, encoding="utf-8")
        wav_path.unlink(missing_ok=True)
        run(command, float(settings.get("timeout") or 300))
        if not wav_path.exists():
            raise FileNotFoundError("Kokoro TTS command did not produce an output file.")
        return read_wav(str(wav_path))

    return synthesize


def make_synthesizer(model_name: str, tts_settings: dict, work_dir: Path, run: Callable) -> Callable:
    """
    Returns a function that speaks a text as (sample rate, 16-bit mono PCM). `run(command, timeout)`
    runs the engines that are separate programs.
    """
    engine_name, _, voice_name = model_name.partition("/")
    if not voice_name:
        engine_name, voice_name = "piper", model_name
    settings = tts_settings.get(engine_name) or {}
    if engine_name == "piper":
        return _piper_synthesizer(voice_name, settings)
    lang, voice_name = voice_name.split("/", 1)
    if engine_name == "kokoro":
        return _kokoro_synthesizer(lang, voice_name, settings, run, work_dir)
    if engine_name == "phonon":
        return phonon_synthesizer(lang, voice_name, settings)
    return qwen3_synthesizer(lang, voice_name, settings)


@huey.task()
def run_tts_task(job_id: str, input_path_str: str, output_path_str: str, model_name: str, tts_settings: dict, app_config: dict, base_url: str, options: Optional[dict] = None):
    """
    Reads a text, Markdown, EPUB or PDF file aloud. The text is synthesized in pieces, which gives
    progress, lets a cancellation take effect and marks the chapters; the suffix of the output
    path selects the format.
    """
    options = options or {}
    db = SessionLocal()
    input_path, output_path = Path(input_path_str), Path(output_path_str)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")
    work_dir = PATHS.PROCESSED_DIR / f".tmp-{job_id}"
    try:
        job = get_job(db, job_id)
        if not job or job.status == 'cancelled':
            return

        validate_tts_model_name(model_name)
        update_job_status(db, job_id, "processing")

        book = load_book(input_path)
        chapters = select_chapters(book, options.get("skip_chapters"), options.get("skip_front_matter", True))
        engine_name, _, voice_name = model_name.partition("/")
        if not voice_name:
            engine_name, voice_name = "piper", model_name
        chunk_chars = KOKORO_CHUNK_CHARS if engine_name == "kokoro" else TTS_CHUNK_CHARS
        skip_characters = options.get("skip_characters", DEFAULT_SKIP_CHARACTERS)
        script = [(chapter.title, split_for_speech(clean_for_speech(chapter.text, skip_characters), chunk_chars)) for chapter in chapters]
        script = [(title, chunks) for title, chunks in script if chunks]
        total_chars = sum(len(chunk) for _title, chunks in script for chunk in chunks)
        if not total_chars:
            raise ValueError("No readable text is left after applying the skip options.")

        logger.info(f"Starting TTS for job {job_id} with '{model_name}': {len(script)} chapters, {total_chars} characters")
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True)
        synthesize = make_synthesizer(model_name, tts_settings, work_dir,
                                      lambda command, timeout: run_cancellable_command(db, job_id, command, timeout=timeout, label="Kokoro TTS"))

        done_chars, last_check = 0, time.monotonic()
        with SpeechRecorder(work_dir / "speech.pcm") as recorder:
            for title, chunks in script:
                recorder.start_chapter(title)
                for chunk in chunks:
                    recorder.add(*synthesize(chunk))
                    done_chars += len(chunk)
                    if output_path.suffix == ".wav" and recorder.samples * 2 > MAX_WAV_BYTES:
                        raise ValueError("The recording is too long for a WAV file (4 GB); choose MP3 or M4B instead.")
                    if time.monotonic() - last_check > 1:
                        last_check = time.monotonic()
                        if _current_job_status(db, job_id) in (None, "cancelled"):
                            logger.info(f"Job {job_id} was cancelled or deleted during speech synthesis. Stopping.")
                            return
                        update_job_status(db, job_id, "processing", progress=min(95, 95 * done_chars // total_chars))
        if not recorder.samples:
            raise ValueError("The speech engine returned no audio.")

        if output_path.suffix == ".wav":
            write_wav(recorder, tmp_output)
        else:
            metadata_path, cover_path = work_dir / "metadata.txt", None
            title = book.title or Path(job.original_filename).stem
            metadata_path.write_text(ffmetadata(recorder, title, book.author), encoding="utf-8")
            if book.cover:
                cover_path = work_dir / "cover.img"
                cover_path.write_bytes(book.cover)
            command = ffmpeg_command(recorder, metadata_path, cover_path, tmp_output)
            try:
                run_cancellable_command(db, job_id, command, timeout=6 * 3600, label="Audio encoding")
            except CommandFailed:
                if cover_path is None:
                    raise
                logger.warning("Encoding with the cover image failed for job %s; trying again without it.", job_id)
                command = ffmpeg_command(recorder, metadata_path, None, tmp_output)
                run_cancellable_command(db, job_id, command, timeout=6 * 3600, label="Audio encoding")

        tmp_output.replace(output_path)
        preview = "Successfully generated audio."
        if len(book.chapters) > 1:
            read = {id(chapter) for chapter in chapters}
            preview = f"Read {len(chapters)} of {len(book.chapters)} chapters.\n" + "\n".join(
                f"{number}. {chapter.title}{'' if id(chapter) in read else ' (skipped)'}" for number, chapter in enumerate(book.chapters, 1))
        mark_job_as_completed(db, job_id, output_filepath_str=output_path_str, preview=preview)
        logger.info(f"TTS for job {job_id} completed.")

    except Exception as e:
        logger.exception(f"ERROR during TTS for job {job_id}")
        update_job_status(db, job_id, "failed", error=f"TTS failed: {e}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])
            input_path.unlink(missing_ok=True)
            tmp_output.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to clean up after TTS.")
        db.close()
        finish_task(job_id, app_config, base_url)

PREVIEW_MAX_CHARS = 2000


def _pdf_text_preview(pdf_path: str, limit: int = PREVIEW_MAX_CHARS) -> str:
    """
    Text of the first pages of a PDF, for the job preview. Stops once `limit` characters are
    collected: extracting every page of a large document took longer than the OCR itself.
    """
    parts, collected = [], 0
    try:
        for page in pypdf.PdfReader(pdf_path).pages:
            text = page.extract_text() or ""
            parts.append(text)
            collected += len(text)
            if collected >= limit:
                break
    except Exception:
        logger.warning("Could not extract a text preview from %s", pdf_path, exc_info=True)
    return "\n".join(parts)


@huey.task()
def run_pdf_ocr_task(job_id: str, input_path_str: str, output_path_str: str, ocr_settings: dict, app_config: dict, base_url: str):
    db = SessionLocal()
    input_path = Path(input_path_str)
    try:
        job = get_job(db, job_id)
        if not job or job.status == 'cancelled':
            return

        # Re-check for cancellation right before starting the heavy work
        if get_job(db, job_id).status == 'cancelled':
            logger.info(f"PDF OCR job {job_id} cancelled before starting. Aborting.")
            return
        update_job_status(db, job_id, "processing")
        logger.info(f"Starting PDF OCR for job {job_id}")
        ocrmypdf.ocr(str(input_path), str(output_path_str),
                     language=resolve_ocr_language(None, ocr_settings).split('+'),
                     deskew=ocr_settings.get('deskew', True),
                     force_ocr=ocr_settings.get('force_ocr', True),
                     clean=ocr_settings.get('clean', True),
                     optimize=ocr_settings.get('optimize', 1),
                     progress_bar=False)
        mark_job_as_completed(db, job_id, output_filepath_str=output_path_str, preview=_pdf_text_preview(output_path_str))
        logger.info(f"PDF OCR for job {job_id} completed.")
    except Exception as e:
        logger.exception(f"ERROR during PDF OCR for job {job_id}")
        update_job_status(db, job_id, "failed", error=f"PDF OCR failed: {e}")
    finally:
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR])
            input_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to cleanup input file after PDF OCR.")
        db.close()

        # If this was a sub-job, trigger a progress update for its parent.
        db_for_check = SessionLocal()
        try:
            job = get_job(db_for_check, job_id)
            if job and job.parent_job_id:
                _update_parent_zip_job_progress(job.parent_job_id)
        finally:
            db_for_check.close()

        send_webhook_notification(job_id, app_config, base_url)

@huey.task()
def run_image_ocr_task(job_id: str, input_path_str: str, output_path_str: str, app_config: dict, base_url: str, ocr_language: Optional[str] = None):
    db = SessionLocal()
    input_path = Path(input_path_str)
    out_path = Path(output_path_str)

    try:
        job = get_job(db, job_id)
        if not job or job.status == "cancelled":
            return

        # Re-check for cancellation right before starting the heavy work
        if get_job(db, job_id).status == 'cancelled':
            logger.info(f"Image OCR job {job_id} cancelled before starting. Aborting.")
            return

        update_job_status(db, job_id, "processing", progress=10)
        lang = resolve_ocr_language(ocr_language, app_config.get("ocr_settings", {}).get("ocrmypdf", {}))
        logger.info(f"Starting Image OCR for job {job_id} ({lang}) - {input_path}")

        try:
            pil_img = Image.open(str(input_path))
        except UnidentifiedImageError as e:
            raise RuntimeError(f"Cannot identify/open input image: {e}")

        writer = pypdf.PdfWriter()  # merges the pages of multi-frame images
        single_page_pdf: Optional[bytes] = None
        text_parts: List[str] = []
        with pil_img:
            n_frames = max(1, getattr(pil_img, "n_frames", 1))  # multi-page TIFFs have several
            for idx in range(n_frames):
                if idx and _current_job_status(db, job_id) in (None, "cancelled"):
                    logger.info(f"Image OCR job {job_id} cancelled or deleted. Stopping.")
                    return
                # One frame at a time: converting every page of a large TIFF up front used GBs of memory.
                pil_img.seek(idx)
                frame = pil_img.convert("RGB")
                try:
                    # A single Tesseract run produces both the searchable PDF and the plain text
                    # (running it once per output doubled the OCR time).
                    pdf_bytes, page_text = pytesseract.run_and_get_multiple_output(frame, extensions=["pdf", "txt"], lang=lang)
                except TesseractNotFoundError:
                    raise
                except Exception as e:
                    raise RuntimeError(f"Failed to run Tesseract on frame {idx}: {e}") from e
                finally:
                    frame.close()
                text_parts.append(page_text or "")
                if n_frames == 1:
                    single_page_pdf = pdf_bytes
                else:
                    writer.append(io.BytesIO(pdf_bytes))
                update_job_status(db, job_id, "processing", progress=min(80, 30 + int((idx + 1) / n_frames * 50)))

        # write out atomically
        tmp_out = out_path.with_name(f"{out_path.stem}.tmp-{uuid.uuid4().hex}{out_path.suffix or '.pdf'}")
        try:
            tmp_out.parent.mkdir(parents=True, exist_ok=True)
            with tmp_out.open("wb") as f:
                if single_page_pdf is not None:
                    f.write(single_page_pdf)
                else:
                    writer.write(f)
            tmp_out.replace(out_path)
        except Exception as e:
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"Failed writing output PDF to {out_path}: {e}") from e

        # create a preview from the recognized text (limit length)
        full_text = "\n\n".join(text_parts).strip()
        preview = full_text[:1000] + ("…" if len(full_text) > 1000 else "")

        mark_job_as_completed(db, job_id, output_filepath_str=str(out_path), preview=preview)
        logger.info(f"Image OCR for job {job_id} completed. Output: {out_path}")

    except TesseractNotFoundError:
        logger.exception(f"Tesseract not found for job {job_id}")
        update_job_status(db, job_id, "failed", error="Image OCR failed: Tesseract not found on server.")
    except Exception as e:
        logger.exception(f"ERROR during Image OCR for job {job_id}: {e}")
        update_job_status(db, job_id, "failed", error=f"Image OCR failed: {e}")
    finally:
        # cleanup input file (but only if it lives in allowed uploads dir)
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR])
            input_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to cleanup input file after Image OCR.")
        try:
            db.close()
        except Exception:
            logger.exception("Failed to close DB session after Image OCR.")

        # If this was a sub-job, trigger a progress update for its parent.
        db_for_check = SessionLocal()
        try:
            job = get_job(db_for_check, job_id)
            if job and job.parent_job_id:
                _update_parent_zip_job_progress(job.parent_job_id)
        finally:
            db_for_check.close()

        # send webhook regardless of success/failure (keeps original behavior)
        try:
            send_webhook_notification(job_id, app_config, base_url)
        except Exception:
            logger.exception("Failed to send webhook notification after Image OCR.")


# Executables of LibreOffice; each conversion gets a private profile (see run_conversion_task).
LIBREOFFICE_BINARIES = {"libreoffice", "soffice", "lowriter", "localc", "loimpress", "lodraw"}
# Output keys in the default config whose pandoc writer has a different name.
PANDOC_WRITERS = {"txt": "plain", "md": "markdown", "tex": "latex"}
GHOSTSCRIPT_PDF_PRESETS = {"screen", "ebook", "printer", "prepress", "default"}
SOX_SAMPLE_RATES = {"11k": "11025", "22k": "22050", "44k": "44100", "88k": "88200", "176k": "176400"}


def _find_tool_output(out_dir: Path, input_stem: str, output_ext: str) -> Optional[Path]:
    """Finds the result of a tool that picks its own output file name inside out_dir."""
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    exact = [p for p in files if p.name == f"{input_stem}.{output_ext}"]
    if exact:
        return exact[0]
    same_ext = [p for p in files if p.suffix.lower() == f".{output_ext}".lower()]
    if len(same_ext) == 1:
        return same_ext[0]
    if len(files) == 1:
        return files[0]
    return None


def _current_job_status(db: Session, job_id: str) -> Optional[str]:
    """
    Reads the job's status as currently committed. Ending the session's transaction first
    matters: inside one SQLite read transaction (and SQLAlchemy's identity map) a
    cancellation written by the web process would never become visible.
    """
    db.rollback()
    job = get_job(db, job_id)
    return job.status if job else None


@huey.task()
def run_conversion_task(job_id: str,
                        input_path_str: str,
                        output_path_str: str,
                        tool: str,
                        task_key: str,
                        conversion_tools_config: dict,
                        app_config: dict,
                        base_url: str):
    """
    Runs a configured conversion tool for a job.
    - The tool runs in its own process group with resource limits; cancel/timeout kill the whole group.
    - Output is written to temp files instead of pipes, so verbose tools can't block on a full pipe.
    - Tools that ignore {output} and write into {output_dir} (LibreOffice, docling) get a private
      directory whose result is moved into place.
    """
    db = SessionLocal()
    input_path = Path(input_path_str)
    output_path = Path(output_path_str)

    temp_input_file: Optional[Path] = None
    temp_output_file: Optional[Path] = None
    job_output_dir: Optional[Path] = None
    lo_profile_dir: Optional[Path] = None

    STDERR_SNIPPET = 4000

    def _parse_task_key(tool_name: str, tk: str, tool_cfg: dict, mapping: dict):
        try:
            if tool_name == "ghostscript_pdf":
                preset = ""
                if tk in GHOSTSCRIPT_PDF_PRESETS:
                    preset = f"-dPDFSETTINGS=/{tk}"
                elif tk == "pdfa":
                    preset = "-dPDFA=2"
                mapping.update({"preset": preset})
            elif tool_name.startswith("ghostscript"):
                parts = tk.split("_", 1)
                device = parts[0] if parts and parts[0] else ""
                setting = parts[1] if len(parts) > 1 else ""
                mapping.update({"device": device, "dpi": setting, "preset": setting})
            elif tool_name == "pngquant":
                parts = tk.split("_", 1)
                quality_key = parts[1] if len(parts) > 1 else (parts[0] if parts else "mq")
                quality_map = {"hq": "80-95", "mq": "65-80", "fast": "65-80"}
                speed_map = {"hq": "1", "mq": "3", "fast": "11"}
                mapping.update({"quality": quality_map.get(quality_key, "65-80"),
                                "speed": speed_map.get(quality_key, "3")})
            elif tool_name == "sox":
                parts = tk.split("_")
                if len(parts) >= 3:
                    rate_token = parts[-2]
                    depth_token = parts[-1]
                elif len(parts) == 2:
                    rate_token = parts[-1]
                    depth_token = ""
                else:
                    rate_token = ""
                    depth_token = ""
                rate_val = SOX_SAMPLE_RATES.get(rate_token) or (rate_token.replace("k", "000") if rate_token else "")
                if depth_token:
                    depth_val = ('-b' + depth_token.replace('b', '')) if 'b' in depth_token else depth_token
                else:
                    depth_val = ''
                mapping.update({"samplerate": rate_val, "bitdepth": depth_val})
            elif tool_name == "mozjpeg":
                parts = tk.split("_", 1)
                quality_token = parts[1] if len(parts) > 1 else (parts[0] if parts else "")
                quality = quality_token.replace("q", "") if quality_token else ""
                mapping.update({"quality": quality})
            elif tool_name == 'libreoffice':
                target_ext = mapping['output_ext']
                filter_val = tool_cfg.get("filters", {}).get(target_ext)
                if not filter_val:
                    filter_val = target_ext
                mapping["filter"] = filter_val
            elif tool_name == "pandoc":
                mapping["output_ext"] = PANDOC_WRITERS.get(mapping["output_ext"], mapping["output_ext"])
        except Exception:
            logger.exception("Failed to parse task_key for tool %s; continuing with defaults.", tool_name)

    try:
        job = get_job(db, job_id)
        if not job:
            logger.warning("Job %s not found; aborting conversion.", job_id)
            return
        if job.status == "cancelled":
            logger.info("Job %s already cancelled; aborting conversion.", job_id)
            return

        update_job_status(db, job_id, "processing", progress=25)
        logger.info("Starting conversion for job %s using %s with task %s", job_id, tool, task_key)

        tool_config = conversion_tools_config.get(tool)
        if not tool_config:
            raise ValueError(f"Unknown conversion tool: {tool}")

        current_input_path = input_path

        # Pre-conversion step for mozjpeg uses run_command (resource-limited)
        if tool == "mozjpeg":
            temp_input_file = input_path.with_suffix('.temp.ppm')
            logger.info("Pre-converting for MozJPEG: %s -> %s", input_path, temp_input_file)
            vips_bin = shutil.which("vips") or "vips"
            pre_conv_cmd = [vips_bin, "copy", str(input_path), str(temp_input_file)]
            try:
                run_command(pre_conv_cmd, timeout=int(tool_config.get("timeout", 300)))
            except Exception as ex:
                short_err = (str(ex) or "")[:STDERR_SNIPPET]
                logger.exception("MozJPEG pre-conversion failed: %s", short_err)
                raise Exception(f"MozJPEG pre-conversion to PPM failed: {short_err}")
            current_input_path = temp_input_file

        update_job_status(db, job_id, "processing", progress=50)

        # Prepare atomic temp output on same FS
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_output_file = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")
        # Not a hidden directory: without Landlock, TeX runs with openin_any=p and reads nothing below one.
        job_output_dir = PATHS.PROCESSED_DIR / f"tmp-{job_id}"
        shutil.rmtree(job_output_dir, ignore_errors=True)
        job_output_dir.mkdir(parents=True)

        mapping = {
            "input": str(current_input_path),
            "output": str(temp_output_file),
            "output_dir": str(job_output_dir),
            "output_ext": output_path.suffix.lstrip('.'),
        }

        _parse_task_key(tool, task_key, tool_config, mapping)

        command_template_str = tool_config.get("command_template")
        if not command_template_str:
            raise ValueError(f"Tool '{tool}' missing 'command_template' in configuration.")
        uses_pandoc = is_pandoc(shlex.split(command_template_str))
        if uses_pandoc:
            # The job's private directory is the only place the sandbox lets it write to.
            mapping["output"] = str(job_output_dir / f"{current_input_path.stem}{output_path.suffix}")
        command = validate_and_build_command(command_template_str, mapping)
        if not isinstance(command, (list, tuple)) or not command:
            raise ValueError("validate_and_build_command must return a non-empty list/tuple command.")
        command = [str(x) for x in command]
        command_env, command_cwd = None, None
        if uses_pandoc:
            command, command_env = sandbox_pandoc(command, job_output_dir, output_path,
                                                  allow_unsandboxed_tex=_env_flag("ALLOW_UNSANDBOXED_TEX"))
            command_cwd = job_output_dir

        # LibreOffice instances sharing a profile hand documents to whichever instance is already
        # running and exit without converting, so concurrent jobs silently failed.
        if Path(command[0]).name in LIBREOFFICE_BINARIES and not any(a.startswith("-env:UserInstallation=") for a in command):
            lo_profile_dir = Path(tempfile.mkdtemp(prefix="filewizard-lo-"))
            command.insert(1, f"-env:UserInstallation={lo_profile_dir.as_uri()}")

        logger.info("Executing command: %s", " ".join(shlex.quote(c) for c in command))
        run_cancellable_command(db, job_id, command, timeout=int(tool_config.get("timeout", 300)),
                                env=command_env, cwd=command_cwd)

        if not (temp_output_file.exists() and temp_output_file.stat().st_size > 0):
            produced = _find_tool_output(job_output_dir, current_input_path.stem, output_path.suffix.lstrip('.'))
            if produced:
                produced.replace(temp_output_file)
        if not temp_output_file.exists() or temp_output_file.stat().st_size == 0:
            raise Exception("Conversion failed: The tool produced an empty or missing output file.")

        temp_output_file.replace(output_path)
        mark_job_as_completed(db, job_id, output_filepath_str=str(output_path), preview="Successfully converted file.")
        logger.info("Conversion for job %s completed.", job_id)

    except Exception as e:
        logger.exception("ERROR during conversion for job %s: %s", job_id, e)
        try:
            update_job_status(db, job_id, "failed", error=f"Conversion failed: {e}")
        except Exception:
            logger.exception("Failed to update job status to failed after conversion error.")
    finally:
        # clean main input
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])
            input_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to cleanup main input file after conversion.")

        for temp_file in (temp_input_file, temp_output_file):
            if temp_file:
                try:
                    ensure_path_is_safe(Path(temp_file), [PATHS.UPLOADS_DIR, PATHS.PROCESSED_DIR])
                    Path(temp_file).unlink(missing_ok=True)
                except Exception:
                    logger.exception("Failed to cleanup temp file %s after conversion.", temp_file)

        for temp_dir in (job_output_dir, lo_profile_dir):
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)

        try:
            db.close()
        except Exception:
            logger.exception("Failed to close DB session after conversion.")

        # If this was a sub-job, trigger a progress update for its parent.
        db_for_check = SessionLocal()
        try:
            job = get_job(db_for_check, job_id)
            if job and job.parent_job_id:
                _update_parent_zip_job_progress(job.parent_job_id)
        finally:
            db_for_check.close()

        try:
            send_webhook_notification(job_id, app_config, base_url)
        except Exception:
            logger.exception("Failed to send webhook notification after conversion.")

def resolve_tts_options(options: dict, app_config: dict) -> dict:
    """Validates the text-to-speech options of a request and fills in defaults. Raises ValueError."""
    tts_format = (options.get("tts_format") or "wav").lower()
    if tts_format not in AUDIO_FORMATS:
        raise ValueError(f"Invalid tts_format '{tts_format}'. Allowed: {', '.join(AUDIO_FORMATS)}")
    skip_characters = options.get("skip_characters")
    if skip_characters is None:
        skip_characters = str(app_config.get("tts_settings", {}).get("skip_characters", DEFAULT_SKIP_CHARACTERS) or "")
    if len(skip_characters) > MAX_SKIP_CHARACTERS:
        raise ValueError(f"Too many characters to skip (at most {MAX_SKIP_CHARACTERS}).")
    parse_skip_chapters(options.get("skip_chapters"))
    return {"tts_format": tts_format, "skip_characters": skip_characters, "skip_chapters": options.get("skip_chapters") or "",
            "skip_front_matter": options.get("skip_front_matter", True)}


OCR_IMAGE_EXTENSIONS = frozenset({'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp', '.webp'})


def dispatch_single_file_job(original_filename: str, input_filepath: str, task_type: str, user: dict, db: Session, app_config: Dict, base_url: str, job_id: str | None = None, options: Dict = None, parent_job_id: str | None = None) -> Optional[str]:
    """Helper to create and dispatch a job for a single file. Returns the job id, or None if no job was created."""
    if options is None:
        options = {}

    # If no job_id is passed, generate one. This is for sub-tasks from zips.
    if job_id is None:
        job_id = uuid.uuid4().hex

    safe_filename = safe_basename(original_filename)
    final_path = Path(input_filepath)

    # Ensure the input file exists before creating a job
    if not final_path.exists():
        logger.error(f"Input file does not exist, cannot dispatch job: {input_filepath}")
        return None

    job_data = JobCreate(
        id=job_id, user_id=user['sub'], task_type=task_type,
        original_filename=original_filename, input_filepath=str(final_path),
        input_filesize=final_path.stat().st_size,
        parent_job_id=parent_job_id, callback_url=options.get("callback_url")
    )

    if task_type == 'transcription':
        whisper_settings = app_config.get("transcription_settings", {}).get("whisper", {})
        try:
            model_size = resolve_whisper_model(options.get("model_size"), whisper_settings)
            language = validate_whisper_language(options.get("language"))
        except ValueError as e:
            logger.warning(f"Not dispatching transcription for '{original_filename}': {e}")
            final_path.unlink(missing_ok=True)
            return None
        output_suffix = '.srt' if options.get('generate_timestamps', False) else '.txt'
        processed_path = PATHS.PROCESSED_DIR / f"{Path(safe_filename).stem}_{job_id[:8]}{output_suffix}"
        job_data.processed_filepath = str(processed_path)
        save_job(db=db, job=job_data)
        run_transcription_task(
            job_data.id,
            str(final_path),
            str(processed_path),
            model_size,
            whisper_settings,
            app_config,
            base_url,
            generate_timestamps=options.get('generate_timestamps', False),
            language=language,
        )
    elif task_type == "tts":
        if parent_job_id and Path(safe_filename).suffix.lower() not in TTS_EXTENSIONS:
            logger.info(f"Skipping '{original_filename}' from batch job '{parent_job_id}': text-to-speech does not accept this file type.")
            final_path.unlink(missing_ok=True)
            return None
        try:
            validate_tts_model_name(options.get("model_name"))
            tts_options = resolve_tts_options(options, app_config)
        except ValueError as e:
            logger.warning(f"Not dispatching TTS for '{original_filename}': {e}")
            final_path.unlink(missing_ok=True)
            return None
        tts_config = app_config.get("tts_settings", {})
        stem = Path(safe_filename).stem
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}.{tts_options['tts_format']}"
        job_data.processed_filepath = str(processed_path)
        save_job(db=db, job=job_data)
        run_tts_task(job_data.id, str(final_path), str(processed_path), options.get("model_name"), tts_config, app_config, base_url, options=tts_options)
    elif task_type == "ocr":
        stem, suffix = Path(safe_filename).stem, Path(safe_filename).suffix.lower()
        if suffix not in OCR_IMAGE_EXTENSIONS and suffix != '.pdf':
            logger.warning(f"Skipping unsupported file type for OCR: {original_filename}")
            # Clean up the orphaned file from the zip extraction
            final_path.unlink(missing_ok=True)
            return None
        ocr_settings = app_config.get("ocr_settings", {}).get("ocrmypdf", {})
        try:
            ocr_language = resolve_ocr_language(options.get("ocr_language"), ocr_settings)
        except ValueError as e:
            logger.warning(f"Not dispatching OCR for '{original_filename}': {e}")
            final_path.unlink(missing_ok=True)
            return None
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}.pdf"
        job_data.processed_filepath = str(processed_path)
        save_job(db=db, job=job_data)
        if suffix in OCR_IMAGE_EXTENSIONS:
            run_image_ocr_task(job_data.id, str(final_path), str(processed_path), app_config, base_url, ocr_language)
        else:
            run_pdf_ocr_task(job_data.id, str(final_path), str(processed_path), dict(ocr_settings, language=ocr_language), app_config, base_url)
    elif task_type == "conversion":
        try:
            logger.info(f"Preparing to dispatch conversion job for file '{original_filename}' with requested format '{options.get('output_format')}'")
            all_tools = app_config.get("conversion_tools", {}).keys()
            logger.info(f"Available conversion tools: {', '.join(all_tools)}")
            tool, task_key = _parse_tool_and_task_key(options.get("output_format"), all_tools)
            logger.info(f"Dispatching conversion job using tool '{tool}' with task key '{task_key}' for file '{original_filename}'")
        except (AttributeError, ValueError):
            if parent_job_id:
                logger.warning(f"Skipping file '{original_filename}' from batch job '{parent_job_id}' as it is not applicable for the selected conversion format '{options.get('output_format')}'.")
                final_path.unlink(missing_ok=True)
                return None
            else:
                logger.error(f"Invalid or missing output_format for conversion of {original_filename}")
                final_path.unlink(missing_ok=True)
                return None

        original_stem = Path(safe_filename).stem

        supported_inputs = {str(ext).lower() for ext in app_config.get("conversion_tools", {}).get(tool, {}).get("supported_input") or []}
        if parent_job_id and supported_inputs and Path(safe_filename).suffix.lower() not in supported_inputs:
            # Archives often mix file types; only the ones the chosen tool accepts become sub-jobs.
            logger.info(f"Skipping '{original_filename}' from batch job '{parent_job_id}': {tool} does not accept this file type.")
            final_path.unlink(missing_ok=True)
            return None

        if tool == 'pandoc_academic':
            processed_path = PATHS.PROCESSED_DIR / f"{original_stem}_{job_id}.pdf"
            job_data.processed_filepath = str(processed_path)
            job_data.task_type = 'academic_pandoc' # Use a more specific task type for the DB
            save_job(db=db, job=job_data)
            run_academic_pandoc_task(job_data.id, str(final_path), str(processed_path), task_key, APP_CONFIG, base_url)
        else:
            target_ext = task_key.split('_')[0]
            if tool == "ghostscript_pdf": target_ext = "pdf"
            processed_path = PATHS.PROCESSED_DIR / f"{original_stem}_{job_id}.{target_ext}"
            job_data.processed_filepath = str(processed_path)
            save_job(db=db, job=job_data)
            run_conversion_task(job_data.id, str(final_path), str(processed_path), tool, task_key, app_config.get("conversion_tools", {}), app_config, base_url)
    elif task_type in ("pdf", "split_text"):
        stem, suffix = Path(safe_filename).stem, Path(safe_filename).suffix.lower()
        if suffix not in ({".pdf"} if task_type == "pdf" else TEXT_SPLIT_EXTENSIONS):
            logger.info(f"Not dispatching {task_type} for '{original_filename}': unsupported file type.")
            final_path.unlink(missing_ok=True)
            return None
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}{output_suffix_for(task_type, options)}"
        job_data.processed_filepath = str(processed_path)
        save_job(db=db, job=job_data)
        if task_type == "pdf":
            run_pdf_task(job_id, str(final_path), str(processed_path), options, app_config, base_url)
        else:
            run_split_text_task(job_id, str(final_path), str(processed_path), int(options["split_parts"]), app_config, base_url)
    else:
        logger.error(f"Invalid task type '{task_type}' for file {original_filename}")
        final_path.unlink(missing_ok=True)
        return None
    return job_id

# --- PDF tools and text splitting ---
def _zip_parts(parts: List[tuple], destination: Path):
    """Writes (path, name in the archive) entries to a ZIP."""
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, name in parts:
            archive.write(path, arcname=name)


def _part_names(job: Job, count: int, suffix: str) -> List[str]:
    stem, digits = Path(safe_basename(job.original_filename)).stem, max(2, len(str(count)))
    return [f"{stem}_{number:0{digits}d}{suffix}" for number in range(1, count + 1)]


@huey.task()
def run_pdf_task(job_id: str, input_path_str: Optional[str], output_path_str: str, options: dict, app_config: dict, base_url: str):
    """
    Rearranges, rotates, splits and compresses a PDF. Without an input file, `options["pages"]` lists
    the pages of the result as [file, page number, rotation], from one or more earlier results.
    """
    db = SessionLocal()
    output_path = Path(output_path_str)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")
    work_dir = PATHS.PROCESSED_DIR / f".tmp-{job_id}"
    last_check = time.monotonic()

    def on_progress(done: int, total: int):
        nonlocal last_check
        if time.monotonic() - last_check > 1:
            last_check = time.monotonic()
            if _current_job_status(db, job_id) in (None, "cancelled"):
                raise InterruptedError("cancelled")
            update_job_status(db, job_id, "processing", progress=80 * done // total)

    try:
        job = get_job(db, job_id)
        if not job or job.status == "cancelled":
            return
        update_job_status(db, job_id, "processing")
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True)
        if input_path_str:
            numbers = parse_pages(options["pdf_pages"], len(open_pdf(Path(input_path_str)).pages))
            pages = [(Path(input_path_str), number, options["pdf_rotate"]) for number in numbers]
        else:
            pages = [(ensure_path_is_safe(Path(path), [PATHS.PROCESSED_DIR]), number, rotation) for path, number, rotation in options["pages"]]
        parts = write_pdfs(pages, options["pdf_split_every"], work_dir, on_progress)

        if options["pdf_compress"]:
            for number, part in enumerate(parts):
                smaller = part.with_suffix(".small.pdf")
                run_cancellable_command(db, job_id, compress_command(part, smaller, options["pdf_compress"]), timeout=1800, label="PDF compression")
                # Ghostscript can make a file that is already compact larger.
                if smaller.exists() and 0 < smaller.stat().st_size < part.stat().st_size:
                    smaller.replace(part)
                update_job_status(db, job_id, "processing", progress=80 + 15 * (number + 1) // len(parts))

        if output_path.suffix == ".zip":
            _zip_parts(list(zip(parts, _part_names(job, len(parts), ".pdf"))), tmp_output)
        else:
            shutil.move(parts[0], tmp_output)
        tmp_output.replace(output_path)
        summary = f"{len(pages)} page{'' if len(pages) == 1 else 's'}" + (f" in {len(parts)} files" if output_path.suffix == ".zip" else "")
        mark_job_as_completed(db, job_id, output_filepath_str=output_path_str, preview=f"{summary}.")
    except InterruptedError:
        logger.info(f"PDF job {job_id} was cancelled or deleted.")
    except Exception as e:
        logger.exception(f"ERROR in PDF job {job_id}")
        update_job_status(db, job_id, "failed", error=f"PDF task failed: {e}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        tmp_output.unlink(missing_ok=True)
        if input_path_str:
            try:
                ensure_path_is_safe(Path(input_path_str), [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR]).unlink(missing_ok=True)
            except Exception:
                logger.exception("Failed to clean up after a PDF task.")
        db.close()
        finish_task(job_id, app_config, base_url)


@huey.task()
def run_split_text_task(job_id: str, input_path_str: str, output_path_str: str, parts: int, app_config: dict, base_url: str):
    """Splits a text or Markdown file into a ZIP of about equally long files."""
    db = SessionLocal()
    input_path, output_path = Path(input_path_str), Path(output_path_str)
    tmp_output = output_path.with_name(f"{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}")
    try:
        job = get_job(db, job_id)
        if not job or job.status == "cancelled":
            return
        update_job_status(db, job_id, "processing")
        suffix = input_path.suffix.lower()
        pieces = split_text(read_text(input_path), parts, markdown=suffix != ".txt")
        if not pieces:
            raise ValueError("The file is empty.")
        names = _part_names(job, len(pieces), suffix)
        with zipfile.ZipFile(tmp_output, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, piece in zip(names, pieces):
                archive.writestr(name, piece)
        tmp_output.replace(output_path)
        mark_job_as_completed(db, job_id, output_filepath_str=output_path_str, preview=f"Split into {len(pieces)} files:\n" + "\n".join(
            f"{name} ({len(piece):,} characters)" for name, piece in zip(names, pieces)))
    except Exception as e:
        logger.exception(f"ERROR while splitting the text of job {job_id}")
        update_job_status(db, job_id, "failed", error=f"Splitting failed: {e}")
    finally:
        tmp_output.unlink(missing_ok=True)
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR]).unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to clean up after splitting a text.")
        db.close()
        finish_task(job_id, app_config, base_url)


# --- Pipelines: a job that takes the result of another job as its input ---
def output_suffix_for(task_type: str, options: dict) -> str:
    """Extension of the file a task will produce."""
    if task_type == "transcription":
        return ".srt" if options.get("generate_timestamps") else ".txt"
    if task_type == "tts":
        return f".{options['tts_format']}"
    if task_type == "conversion":
        tool, task_key = _parse_tool_and_task_key(options["output_format"], APP_CONFIG.get("conversion_tools", {}).keys())
        return ".pdf" if tool in ("ghostscript_pdf", "pandoc_academic") else f".{task_key.split('_')[0]}"
    if task_type == "pdf":
        return ".zip" if options.get("pdf_split_every") else ".pdf"
    return ".zip" if task_type == "split_text" else ".pdf"


def input_problem(task_type: str, options: dict, suffix: str) -> str:
    """Why a task can't use a file with this extension, or ''. ZIP files are processed file by file."""
    if suffix == ".zip":
        return ""
    if task_type == "conversion":
        tool, _task_key = _parse_tool_and_task_key(options["output_format"], APP_CONFIG.get("conversion_tools", {}).keys())
        accepted = {str(ext).lower() for ext in APP_CONFIG["conversion_tools"][tool].get("supported_input") or []}
    elif task_type == "transcription":
        guessed = mimetypes.guess_type(f"x{suffix}")[0] or ""
        accepted = {suffix} if guessed.startswith(("audio/", "video/")) or suffix in (".m4b", ".opus", ".mkv", ".flac") else set()
    else:
        accepted = {"tts": TTS_EXTENSIONS, "ocr": OCR_IMAGE_EXTENSIONS | {".pdf"}, "pdf": {".pdf"}, "split_text": TEXT_SPLIT_EXTENSIONS}[task_type]
    return "" if not accepted and task_type == "conversion" or suffix in accepted else f"This step can't use {suffix or 'this type of'} files."


def _start_step(db: Session, step: Job, source: Optional[Job]) -> None:
    """Starts a waiting step, or fails it when its input will never exist."""
    options, step_id = json.loads(step.step_options), step.id
    # Whoever clears the options starts the step: the worker and a request may both get here.
    claimed = db.query(Job).filter(Job.id == step_id, Job.step_options.isnot(None)).update({"step_options": None}, synchronize_session=False)
    db.commit()
    if claimed != 1:
        return
    db.expire_all()
    if step.status == "pending":
        try:
            if source is None:
                raise ValueError("the previous step was deleted.")
            if source.status != "completed":
                raise ValueError(f"the previous step {'was cancelled' if source.status == 'cancelled' else 'failed'}.")
            result = ensure_path_is_safe(Path(source.processed_filepath or ""), [PATHS.PROCESSED_DIR])
            if not result.is_file():
                raise ValueError("the file of the previous step no longer exists.")
            task_type, suffix = options["task_type"], result.suffix.lower()
            problem = input_problem(task_type, options, suffix)
            if problem:
                raise ValueError(problem)
            name = f"{Path(source.original_filename).stem}{suffix}"
            input_path = PATHS.UPLOADS_DIR / f"{Path(safe_basename(name)).stem}_{step_id}{suffix}"
            shutil.copyfile(result, input_path)
            user = {"sub": step.user_id}
            if step.task_type == "unzip":
                step.original_filename, step.input_filepath, step.input_filesize = name, str(input_path), input_path.stat().st_size
                db.commit()
                unzip_and_dispatch_task(step_id, str(input_path), task_type, options, user, APP_CONFIG, "")
            elif not dispatch_single_file_job(name, str(input_path), task_type, user, db, APP_CONFIG, "", job_id=step_id, options=options):
                raise ValueError("this file type is not supported for the selected task.")
            return
        except Exception as e:
            logger.warning(f"Could not start step {step_id}: {e}")
            update_job_status(db, step_id, "failed", error=f"Not started: {e}")
    start_next_steps(step_id)


def start_next_steps(source_job_id: str) -> None:
    """Starts the steps that wait for this job, once it is finished."""
    reload_app_config_if_changed()
    db = SessionLocal()
    try:
        source = get_job(db, source_job_id)
        if source and source.status not in FINAL_JOB_STATES:
            return
        for step in db.query(Job).filter(Job.source_job_id == source_job_id, Job.step_options.isnot(None)).all():
            _start_step(db, step, source)
    except Exception:
        logger.exception(f"Could not start the next steps of job {source_job_id}")
    finally:
        db.close()


@huey.signal(huey_signals.SIGNAL_COMPLETE, huey_signals.SIGNAL_ERROR)
def _after_task(_signal, task, _exc=None):
    # The first argument of every task that works on a job is the id of the job.
    if task.args and isinstance(task.args[0], str):
        start_next_steps(task.args[0])


@huey.task()
def start_next_steps_task(source_job_id: str):
    """For a step added to a finished job: copying a large file is the worker's business."""
    start_next_steps(source_job_id)


@huey.periodic_task(crontab(minute="*"))
def start_overlooked_steps():
    """Steps whose previous job was cancelled before it ran, deleted, or cut off by a restart."""
    db = SessionLocal()
    try:
        sources = {row[0] for row in db.query(Job.source_job_id).filter(Job.step_options.isnot(None)).all()}
    finally:
        db.close()
    for source_job_id in sources:
        start_next_steps(source_job_id)


# --- Voice samples ---
VOICE_SAMPLE_TEXTS = {
    "en": "Hello! This is how I sound when I read your documents aloud.",
    "de": "Hallo! So klinge ich, wenn ich deine Dokumente vorlese.",
    "fr": "Bonjour ! Voici ma voix lorsque je lis vos documents.",
    "es": "¡Hola! Así sueno cuando leo tus documentos en voz alta.",
    "it": "Ciao! Questa è la mia voce quando leggo i tuoi documenti.",
    "pt": "Olá! É assim que eu soo quando leio os seus documentos.",
    "nl": "Hallo! Zo klink ik als ik je documenten voorlees.",
    "pl": "Cześć! Tak brzmię, gdy czytam twoje dokumenty na głos.",
    "ru": "Здравствуйте! Так я звучу, когда читаю ваши документы.",
    "uk": "Вітаю! Так я звучу, коли читаю ваші документи.",
    "tr": "Merhaba! Belgelerinizi okurken sesim böyle.",
    "zh": "你好！这就是我为你朗读文档时的声音。",
    "ja": "こんにちは。文書を読み上げるときの声です。",
    "ko": "안녕하세요. 문서를 읽어 드릴 때의 목소리입니다.",
}
VOICE_LANGUAGE_NAMES = {"english": "en", "german": "de", "french": "fr", "spanish": "es", "italian": "it", "portuguese": "pt",
                        "russian": "ru", "chinese": "zh", "japanese": "ja", "korean": "ko", "cmn": "zh"}
VOICE_SAMPLE_WAIT_SECONDS = 600


def voice_sample_text(model_name: str) -> str:
    parts = model_name.split("/")
    language = re.split(r"[_-]", (parts[1] if len(parts) == 3 else parts[-1]).lower())[0]
    return VOICE_SAMPLE_TEXTS.get(VOICE_LANGUAGE_NAMES.get(language, language), VOICE_SAMPLE_TEXTS["en"])


def _voice_sample_path(model_name: str) -> Path:
    engine_name = model_name.split("/")[0] if "/" in model_name else "piper"
    # Another speaking rate or model in the settings makes another sample.
    key = json.dumps([model_name, voice_sample_text(model_name), _tts_engine_settings(engine_name)], sort_keys=True, default=str)
    return PATHS.DATA_DIR / "voice_samples" / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.wav"


@huey.task(priority=10)
def make_voice_sample_task(model_name: str, sample_path_str: str, tts_settings: dict):
    """Speaks a sentence with the voice. Runs in the worker, which keeps the voice models loaded."""
    sample_path = Path(sample_path_str)
    work_dir = Path(tempfile.mkdtemp(prefix="filewizard-voice-"))
    try:
        synthesize = make_synthesizer(model_name, tts_settings, work_dir, lambda command, timeout: run_command(command, timeout=int(timeout)))
        with SpeechRecorder(work_dir / "speech.pcm") as recorder:
            recorder.add(*synthesize(voice_sample_text(model_name)))
        if not recorder.samples:
            raise ValueError("The speech engine returned no audio.")
        tmp_path = sample_path.with_suffix(f".tmp-{uuid.uuid4().hex}")
        write_wav(recorder, tmp_path)
        tmp_path.replace(sample_path)
    except Exception as e:
        logger.exception(f"Could not make a sample of the voice {model_name}")
        sample_path.with_suffix(".error").write_text(str(e)[:500], encoding="utf-8")
    finally:
        sample_path.with_suffix(".pending").unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)


# Text files that a document in an academic ZIP can include (\input, bibliographies, CSV tables).
# TeX finds images itself.
PANDOC_INCLUDE_EXTENSIONS = frozenset({".tex", ".ltx", ".sty", ".cls", ".bib", ".md", ".txt", ".csv"})
MAX_CSL_STYLE_BYTES = 5 * 1024 * 1024


def download_csl_style(url: str, target: Path) -> Path:
    """Fetches a citation style configured in academic_settings."""
    with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response:
        response.raise_for_status()
        content = b""
        for chunk in response.iter_bytes():
            content += chunk
            if len(content) > MAX_CSL_STYLE_BYTES:
                raise ValueError(f"The citation style at {url} is too large.")
    target.write_bytes(content)
    return target


@huey.task()
def run_academic_pandoc_task(job_id: str, input_path_str: str, output_path_str: str, task_key: str, app_config: dict, base_url: str):
    """
    Runs a Pandoc conversion for a zipped academic project (e.g., markdown + bibliography).
    """
    db = SessionLocal()
    input_path = Path(input_path_str)
    output_path = Path(output_path_str)
    unzip_dir = PATHS.UPLOADS_DIR / f"unzipped_{job_id}"

    def find_first_file_with_ext(directory: Path, extensions: List[str]) -> Optional[Path]:
        for ext in extensions:
            try:
                return next(directory.rglob(f"*{ext}"))
            except StopIteration:
                continue
        return None

    try:
        job = get_job(db, job_id)
        if not job or job.status == 'cancelled':
            return

        update_job_status(db, job_id, "processing", progress=10)
        logger.info(f"Starting academic Pandoc task for job {job_id}")

        # 1. Unzip the project
        if not zipfile.is_zipfile(input_path):
            raise ValueError("Input is not a valid ZIP archive.")
        unzip_dir.mkdir()
        safe_extract_zip(input_path, unzip_dir, app_config.get("app_settings", {}))

        update_job_status(db, job_id, "processing", progress=25)

        # 2. Find required files
        main_doc = find_first_file_with_ext(unzip_dir, ['.md', '.tex', '.txt'])
        bib_file = find_first_file_with_ext(unzip_dir, ['.bib'])
        csl_file = find_first_file_with_ext(unzip_dir, ['.csl'])

        if not main_doc:
            raise FileNotFoundError("No main document (.md, .tex, .txt) found in the ZIP archive.")
        if not bib_file:
            raise FileNotFoundError("No bibliography file (.bib) found in the ZIP archive.")

        update_job_status(db, job_id, "processing", progress=40)

        # 3. Build Pandoc command
        built_pdf = unzip_dir / f"{job_id}.pdf"
        command = ['pandoc', str(main_doc), '-o', str(built_pdf)]
        command.extend(['--bibliography', str(bib_file)])
        command.append('--citeproc') # Use the citation processor

        # Handle CSL style
        style_key = task_key.split('_')[-1] # e.g., 'apa' from 'pdf_apa'
        csl_path_or_url = None

        if csl_file:
            logger.info(f"Using CSL file found in ZIP: {csl_file.name}")
            csl_path_or_url = str(csl_file)
        else:
            # Look up CSL from config
            try:
                csl_path_or_url = app_config['academic_settings']['pandoc']['csl_files'][style_key]
                logger.info(f"Using CSL style '{style_key}' from configuration.")
            except KeyError:
                logger.warning(f"No CSL style found for key '{style_key}'. Pandoc will use its default.")

        if csl_path_or_url and urlparse(str(csl_path_or_url)).scheme in ("http", "https"):
            # From the settings, never from the ZIP. Fetched here because the sandbox has no network.
            csl_path_or_url = str(download_csl_style(csl_path_or_url, unzip_dir / f"{job_id}.csl"))
        if csl_path_or_url:
            command.extend(['--csl', csl_path_or_url])

        command.extend(['--pdf-engine', 'xelatex'])
        includes = [str(p.relative_to(unzip_dir)) for p in sorted(unzip_dir.rglob("*"))
                    if p.is_file() and p.suffix.lower() in PANDOC_INCLUDE_EXTENSIONS]
        command, command_env = sandbox_pandoc(command, unzip_dir, built_pdf, includes,
                                              allow_unsandboxed_tex=_env_flag("ALLOW_UNSANDBOXED_TEX"))

        update_job_status(db, job_id, "processing", progress=50)
        logger.info(f"Executing Pandoc command for job {job_id}: {' '.join(command)}")

        # 4. Run pandoc in the unzipped directory so relative resources resolve
        try:
            run_command(command, timeout=300, cwd=unzip_dir, env=command_env)
        except Exception as e:
            raise Exception(f"Pandoc compilation failed. Please check your document for errors. {str(e)[:2000]}") from e

        # 5. Verify output
        if built_pdf.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(built_pdf, output_path)
        if not output_path.exists() or output_path.stat().st_size == 0:
            raise Exception("Pandoc conversion failed: The tool produced an empty or missing output file.")

        mark_job_as_completed(db, job_id, output_filepath_str=str(output_path), preview="Successfully created academic PDF.")
        logger.info(f"Academic Pandoc task for job {job_id} completed.")

    except Exception as e:
        logger.exception(f"ERROR during academic Pandoc task for job {job_id}")
        update_job_status(db, job_id, "failed", error=f"Pandoc task failed: {e}")
    finally:
        # 6. Cleanup
        if unzip_dir.exists():
            shutil.rmtree(unzip_dir, ignore_errors=True)
        try:
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])
            input_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to cleanup input ZIP file after Pandoc task.")

        if db:
            db.close()

        # If this was a sub-job, trigger a progress update for its parent.
        db_for_check = SessionLocal()
        try:
            job = get_job(db_for_check, job_id)
            if job and job.parent_job_id:
                _update_parent_zip_job_progress(job.parent_job_id)
        finally:
            db_for_check.close()

        send_webhook_notification(job_id, app_config, base_url)


@huey.task()
def _update_parent_zip_job_progress(parent_job_id: str):
    """Checks and updates the progress of a parent 'unzip' job."""
    db = SessionLocal()
    try:
        parent_job = get_job(db, parent_job_id)
        # The parent stays 'pending' while its sub-jobs are being dispatched; judging completion
        # before all of them exist would finish it early (or get overwritten back to 'processing').
        if not parent_job or parent_job.status != 'processing':
            return # Job is still dispatching, already finalized, or doesn't exist

        # Counted in SQL: loading every sub-job each time one finishes is quadratic for big batches.
        status_counts = dict(db.query(Job.status, func.count(Job.id))
                             .filter(Job.parent_job_id == parent_job.id)
                             .group_by(Job.status)
                             .all())
        total_children = sum(status_counts.values())

        if total_children == 0:
            return # Should not happen if dispatched correctly, but safeguard.

        finished_children = sum(status_counts.get(state, 0) for state in FINAL_JOB_STATES)
        progress = int((finished_children / total_children) * 100)

        if finished_children == total_children:
            succeeded = status_counts.get('completed', 0)
            preview = f"Batch processing complete. {succeeded}/{total_children} tasks succeeded."
            unsuccessful = [f"{status_counts[state]} {state}" for state in ('failed', 'cancelled') if status_counts.get(state)]
            if unsuccessful:
                preview += f" ({', '.join(unsuccessful)})."
            mark_job_as_completed(db, parent_job.id, preview=preview)
            logger.info(f"Batch job {parent_job.id} marked as completed.")
        else:
            if parent_job.progress != progress:
                update_job_status(db, parent_job.id, 'processing', progress=progress)

    except Exception as e:
        logger.exception(f"Error in _update_parent_zip_job_progress for parent {parent_job_id}: {e}")
    finally:
        db.close()


@huey.task()
def unzip_and_dispatch_task(job_id: str, input_path_str: str, sub_task_type: str, sub_task_options: dict, user: dict, app_config: dict, base_url: str):
    db = SessionLocal()
    input_path = Path(input_path_str)
    unzip_dir = PATHS.UPLOADS_DIR / f"unzipped_{job_id}"
    logger.info(f"Starting unzip and dispatch task for job {job_id} into {sub_task_type} jobs. ")

    try:
        if not zipfile.is_zipfile(input_path):
            raise ValueError("Uploaded file is not a valid ZIP archive.")
        unzip_dir.mkdir()
        extracted_files = safe_extract_zip(input_path, unzip_dir, app_config.get("app_settings", {}))

        created_jobs = 0
        for extracted_file_path in extracted_files:
            if dispatch_single_file_job(
                original_filename=extracted_file_path.name,
                input_filepath=str(extracted_file_path),
                task_type=sub_task_type,
                options=sub_task_options,
                user=user,
                db=db,
                app_config=app_config,
                base_url=base_url,
                parent_job_id=job_id
            ):
                created_jobs += 1
        if created_jobs > 0:
            # All sub-jobs exist now; from here on their completion drives the parent's progress.
            update_job_status(db, job_id, "processing", progress=0)
            _update_parent_zip_job_progress(job_id)
        else:
            mark_job_as_completed(db, job_id, preview="No files in the ZIP archive could be processed with the selected task.")

    except Exception as e:
        logger.exception(f"ERROR during ZIP processing for job {job_id}")
        update_job_status(db, job_id, "failed", error=f"Failed to process ZIP file: {e}")
        # If unzipping fails, clean up the directory
        if unzip_dir.exists():
            shutil.rmtree(unzip_dir)
    finally:
        try:
            # CRITICAL FIX: Only delete the original ZIP file.
            # Do NOT delete the unzip_dir here, as the sub-tasks need the files.
            ensure_path_is_safe(input_path, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])
            input_path.unlink(missing_ok=True)
        except Exception:
            logger.exception("Failed to cleanup original ZIP file.")
        db.close()



_huey_startup_lock = threading.Lock()
# Everything this process runs is marked 'processing' after this moment (set at import, before
# the consumer starts its workers).
_PROCESS_STARTED_AT = datetime.now(timezone.utc).replace(tzinfo=None)
_interrupted_jobs_recovered = False
INTERRUPTED_JOB_MESSAGE = "Interrupted: the background worker restarted while this job was running. Please submit it again."


def recover_interrupted_jobs(started_before: datetime) -> None:
    """
    huey does not re-run a task it had already taken from the queue, so jobs that were running
    when the worker stopped (container restart, crash, out of memory) stayed 'processing' forever
    and the page kept polling them. Marks them failed. Queued ('pending') jobs are left alone:
    their tasks are still in the queue.
    """
    if not inspect(engine).has_table(Job.__tablename__):
        return  # fresh install: the web server has not created the database yet
    db = SessionLocal()
    try:
        interrupted = (db.query(Job)
                       .filter(Job.status == "processing", Job.task_type != "unzip", Job.updated_at < started_before)
                       .all())
        # A batch stays 'pending' while its archive is unpacked; one that already has sub-jobs was cut off.
        has_sub_jobs = db.query(Job.parent_job_id).filter(Job.parent_job_id.isnot(None))
        cut_off_batches = (db.query(Job)
                           .filter(Job.task_type == "unzip", Job.status == "pending", Job.updated_at < started_before,
                                   Job.id.in_(has_sub_jobs))
                           .all())
        if not interrupted and not cut_off_batches:
            return
        for job in interrupted:
            job.status, job.error_message = "failed", INTERRUPTED_JOB_MESSAGE
        for job in cut_off_batches:
            job.status = "failed"
            job.error_message = ("Interrupted while unpacking the archive (the background worker restarted). "
                                 "The files unpacked before that are still processed.")
        db.commit()
        logger.warning(f"Marked {len(interrupted)} interrupted jobs and {len(cut_off_batches)} batches as failed.")

        for job in interrupted:
            try:
                ensure_path_is_safe(Path(job.input_filepath), [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR]).unlink(missing_ok=True)
            except Exception:
                logger.debug(f"Could not remove the input of interrupted job {job.id}", exc_info=True)
        for parent_id in {job.parent_job_id for job in interrupted if job.parent_job_id}:
            _update_parent_zip_job_progress.call_local(parent_id)
        for job in interrupted + cut_off_batches:
            if job.callback_url:
                send_webhook_notification(job.id, APP_CONFIG, "")
    except Exception:
        logger.exception("Could not check for jobs interrupted by a restart.")
    finally:
        db.close()


@huey.on_startup()
def _init_huey_worker():
    """
    The huey consumer is a separate process that never runs the FastAPI lifespan: load the
    settings there, fail the jobs a previous worker left unfinished, and run the Whisper cache
    eviction where the models are actually loaded. huey calls this in every worker.
    """
    global _cache_cleanup_thread, _interrupted_jobs_recovered
    with _huey_startup_lock:
        add_missing_columns(engine)  # the worker may be up before the web server
        if not APP_CONFIG:
            try:
                load_app_config()
            except Exception:
                logger.exception("Huey worker could not load settings.")
        if not _interrupted_jobs_recovered:
            _interrupted_jobs_recovered = True
            recover_interrupted_jobs(_PROCESS_STARTED_AT)
        if _cache_cleanup_thread is None:
            _cache_cleanup_thread = threading.Thread(target=_whisper_cache_cleanup_worker, daemon=True)
            _cache_cleanup_thread.start()


@huey.periodic_task(crontab(minute="15"))
def apply_retention_policy():
    """
    Deletes finished jobs (and their files) older than app_settings.retention_days.
    0 or unset keeps everything.
    """
    reload_app_config_if_changed()
    try:
        days = float(APP_CONFIG.get("app_settings", {}).get("retention_days") or 0)
    except (TypeError, ValueError):
        days = 0
    if days <= 0:
        return
    # created_at/updated_at are stored as naive UTC
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).replace(tzinfo=None)
    db = SessionLocal()
    try:
        jobs = db.query(Job).filter(Job.status.in_(FINAL_JOB_STATES), Job.updated_at < cutoff).all()
        if jobs:
            deleted_ids, files_deleted = delete_jobs_and_files(db, jobs)
            logger.info(f"Retention: deleted {len(deleted_ids)} jobs older than {days:g} days and {files_deleted} files.")
    finally:
        db.close()


STALE_UPLOAD_HOURS = float(os.environ.get("STALE_UPLOAD_HOURS", "6"))
# "<name>.tmp-<uuid hex>[.ext]": partial files written before an atomic rename. Real inputs and
# results end in "_<job id>.<ext>", so they never match.
TEMP_FILE_RE = re.compile(r"\.tmp-[0-9a-f]{32}(\.[A-Za-z0-9]{1,10})?$")


@huey.periodic_task(crontab(minute="*/30"))
def cleanup_stale_uploads():
    """
    Removes abandoned chunked uploads, ZIP extraction directories of finished batches, and
    partial files left behind by interrupted uploads and conversions.
    """
    cutoff = time.time() - STALE_UPLOAD_HOURS * 3600
    for base in (PATHS.UPLOADS_DIR, PATHS.PROCESSED_DIR):
        for entry in base.glob("*.tmp-*"):
            try:
                if TEMP_FILE_RE.search(entry.name) and entry.is_file() and not entry.is_symlink() and entry.stat().st_mtime < cutoff:
                    entry.unlink()
                    logger.info(f"Removed stale temporary file {entry.name}")
            except OSError:
                logger.exception(f"Could not remove stale temporary file {entry}")
    removed = 0
    db = SessionLocal()
    try:
        candidates = ([p for p in PATHS.CHUNK_TMP_DIR.iterdir()] + list(PATHS.UPLOADS_DIR.glob("unzipped_*"))
                      + list(PATHS.PROCESSED_DIR.glob(".tmp-*")) + list(PATHS.PROCESSED_DIR.glob("tmp-*")))
        for entry in candidates:
            try:
                if not entry.is_dir() or entry.is_symlink() or entry.stat().st_mtime >= cutoff:
                    continue
                if entry.name.startswith("unzipped_"):
                    parent = get_job(db, entry.name[len("unzipped_"):])
                    if parent and parent.status in ("pending", "processing"):
                        continue  # sub-jobs may still need their input files
                shutil.rmtree(entry)
                removed += 1
            except OSError:
                logger.exception(f"Could not remove stale upload directory {entry}")
        # PDFs uploaded for the page editor
        before = (datetime.now(timezone.utc) - timedelta(hours=STALE_UPLOAD_HOURS)).replace(tzinfo=None)
        delete_jobs_and_files(db, db.query(Job).filter(Job.task_type == SOURCE_TASK, Job.created_at < before).all())
    finally:
        db.close()
    if removed:
        logger.info(f"Removed {removed} stale upload directories.")


# --------------------------------------------------------------------------------
# --- 5. FASTAPI APPLICATION
# --------------------------------------------------------------------------------

async def download_kokoro_models_if_missing():
    """Checks for Kokoro TTS model files and downloads them if they don't exist or are empty."""
    files_to_download = {
        "model": {
            "path": PATHS.KOKORO_MODEL_FILE,
            "url": "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/kokoro-v1.0.onnx",
            "size": 325532387
        },
        "voices": {
            "path": PATHS.KOKORO_VOICES_FILE,
            "url": "https://github.com/nazdridoy/kokoro-tts/releases/download/v1.0.0/voices-v1.0.bin",
            "size": 26124436
        }
    }
    # All gunicorn workers run this at startup; only one may download, and files appear atomically.
    with open(PATHS.KOKORO_TTS_MODELS_DIR / ".download.lock", "w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("Another worker is checking/downloading the Kokoro TTS models.")
            return
        await _download_kokoro_files(files_to_download)


async def _download_kokoro_files(files_to_download: dict):
    async with httpx.AsyncClient() as client:
        for name, details in files_to_download.items():
            path, url, expected_size = details["path"], details["url"], details["size"]
            
            # Check for existence and size
            if not path.exists() or path.stat().st_size != expected_size:
                if path.exists():
                    logger.warning(f"Kokoro TTS {name} file found but has incorrect size. Expected {expected_size}, got {path.stat().st_size}. Re-downloading.")
                else:
                    logger.info(f"Kokoro TTS {name} file missing. Downloading from {url}...")

                partial_path = path.with_name(path.name + ".part")
                for attempt in range(3):
                    try:
                        with partial_path.open("wb") as f:
                            async with client.stream("GET", url, follow_redirects=True, timeout=300) as response:
                                response.raise_for_status()
                                total_downloaded = 0
                                async for chunk in response.aiter_bytes():
                                    f.write(chunk)
                                    total_downloaded += len(chunk)

                        if total_downloaded == expected_size:
                            partial_path.replace(path)
                            logger.info(f"Successfully downloaded Kokoro TTS {name} file to {path}.")
                            break
                        else:
                            logger.warning(f"Kokoro TTS {name} download incomplete. Expected {expected_size}, got {total_downloaded}. Retrying...")
                    except Exception as e:
                        logger.error(f"Failed to download Kokoro TTS {name} file (attempt {attempt + 1}): {e}")
                        partial_path.unlink(missing_ok=True)
                        await asyncio.sleep(5)
                else:
                    logger.critical(f"Failed to download Kokoro TTS {name} file after 3 attempts. TTS will not be available.")

            else:
                logger.info(f"Found existing and valid Kokoro TTS {name} file at {path}.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application starting up...")
    # Base.metadata.create_all(bind=engine)

    create_attempts = 3
    for attempt in range(1, create_attempts + 1):
        try:
            add_missing_columns(engine)
            # use engine.begin() to ensure the DDL runs in a connection/transaction context
            with engine.begin() as conn:
                Base.metadata.create_all(bind=conn)
                # create_all() skips tables that already exist, including their new indexes.
                for table in (Job.__table__, ApiKey.__table__):
                    for index in table.indexes:
                        index.create(bind=conn, checkfirst=True)
            logger.info("Database tables ensured (create_all succeeded).")
            break
        except OperationalError as oe:
            # Some SQLite drivers raise an OperationalError when two processes try to create the same table at once.
            msg = str(oe).lower()
            # If we see "already exists" we treat this as a race and retry briefly.
            if "already exists" in msg or ("table" in msg and "already exists" in msg):
                logger.warning(
                    "Database table creation race detected (attempt %d/%d): %s. Retrying...",
                    attempt,
                    create_attempts,
                    oe,
                )
                time.sleep(0.5)
                continue
            else:
                logger.exception("Database initialization failed with OperationalError.")
                raise
        except Exception:
            logger.exception("Unexpected error during DB initialization.")
            raise

    initialize_settings_file()
    load_app_config()

    # Start the cache cleanup thread
    global _cache_cleanup_thread
    if _cache_cleanup_thread is None:
        _cache_cleanup_thread = threading.Thread(target=_whisper_cache_cleanup_worker, daemon=True)
        _cache_cleanup_thread.start()
        logger.info("Whisper model cache cleanup thread started.")

    # Download required models on startup
    DOWNLOAD_KOKORO_ON_STARTUP = os.environ.get('DOWNLOAD_KOKORO_ON_STARTUP', 'false').lower() == 'true'
    if shutil.which("kokoro-tts") and DOWNLOAD_KOKORO_ON_STARTUP:
        logger.info("Checking for Kokoro TTS Models (async)")
        app.state.download_kokoro_task = asyncio.create_task(download_kokoro_models_if_missing())

    if PiperVoice is None:
        logger.warning("piper-tts is not installed. Piper TTS features will be disabled. Install with: pip install piper-tts")
    if not shutil.which("kokoro-tts"):
        logger.warning("kokoro-tts command not found in PATH. Kokoro TTS features will be disabled.")

    if not landlock_abi():
        logger.warning("Landlock is not available, so Pandoc can't make PDFs%s. See 'Pandoc to PDF' in docs/docker.md.",
                       " in a sandbox (ALLOW_UNSANDBOXED_TEX is set)" if _env_flag("ALLOW_UNSANDBOXED_TEX") else "")

    ENV = os.environ.get('ENV', 'dev').lower()
    ALLOW_LOCAL_ONLY = os.environ.get('ALLOW_LOCAL_ONLY', 'false').lower() == 'true'
    if LOCAL_ONLY_MODE and ENV != 'dev' and not ALLOW_LOCAL_ONLY:
        raise RuntimeError('LOCAL_ONLY_MODE may only be enabled in dev or when ALLOW_LOCAL_ONLY=true is set.')
    _configure_oidc()

    yield

    if hasattr(app.state, 'download_kokoro_task'):
        app.state.download_kokoro_task.cancel()
        try:
            await app.state.download_kokoro_task
        except asyncio.CancelledError:
            logger.info("Kokoro download task cancelled.")
            pass

    logger.info('Application shutting down...')

_registered_oidc_config: Optional[tuple] = None


def _configure_oidc() -> None:
    """Registers or updates the Authlib OIDC client from APP_CONFIG."""
    global _registered_oidc_config
    if LOCAL_ONLY_MODE:
        return
    oidc_cfg = APP_CONFIG.get("auth_settings", {}) or {}
    config_key = oidc_config_signature(oidc_cfg)
    if config_key == _registered_oidc_config:
        return
    app.state.oidc_registration_failed = not register_oidc_client(oauth, oidc_cfg)
    _registered_oidc_config = config_key


app = FastAPI(lifespan=lifespan)
ENV = os.environ.get('ENV', 'dev').lower()


def _load_or_create_secret_key() -> str:
    """
    Returns a session signing key shared by all workers. A key generated per process
    would differ between the gunicorn workers, so a login started on one worker would
    fail its OAuth state check on another. The generated key is persisted next to
    settings.yml (mode 0600) so sessions also survive restarts.
    """
    key_file = PATHS.CONFIG_DIR / ".secret_key"
    try:
        existing = key_file.read_text(encoding="utf8").strip()
        if existing:
            return existing
    except FileNotFoundError:
        pass
    except OSError as e:
        logger.warning(f"Could not read {key_file}: {e}")

    new_key = secrets.token_hex(32)
    try:
        fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf8") as f:
            f.write(new_key)
        logger.info(f"SECRET_KEY is not set; generated a persistent session key in {key_file}.")
        return new_key
    except FileExistsError:
        # Another worker is creating the file right now; wait for its content.
        for _ in range(50):
            existing = key_file.read_text(encoding="utf8").strip()
            if existing:
                return existing
            time.sleep(0.1)
    except OSError as e:
        logger.warning(f"Could not persist a session key to {key_file}: {e}")
    logger.warning("Using a temporary per-process session key. Set SECRET_KEY so logins work across workers and restarts.")
    return new_key


SECRET_KEY = os.environ.get('SECRET_KEY')
if not SECRET_KEY and not LOCAL_ONLY_MODE and ENV != 'dev':
    raise RuntimeError('SECRET_KEY must be set in production when authentication is enabled.')
if not SECRET_KEY:
    SECRET_KEY = _load_or_create_secret_key()

app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    # Set SESSION_COOKIE_SECURE=true when the app is served over HTTPS (e.g. behind a TLS reverse proxy).
    https_only=_env_flag('SESSION_COOKIE_SECURE', False),
    same_site='lax',
    max_age=14 * 24 * 60 * 60  # 14 days
)

# CORS: the UI is served from the same origin and API clients (curl, n8n, ...) do not need CORS,
# so no cross-origin access is granted unless origins are listed explicitly.
CORS_ALLOWED_ORIGINS = [o for o in _env_list('ALLOWED_ORIGINS') if o != '*']
if '*' in _env_list('ALLOWED_ORIGINS'):
    logger.warning("ALLOWED_ORIGINS='*' is ignored: credentialed CORS must list explicit origins.")
if CORS_ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

# Optional Host header allowlist (protects LOCAL_ONLY instances against DNS rebinding).
ALLOWED_HOSTS = _env_list('ALLOWED_HOSTS')
if ALLOWED_HOSTS:
    # Loopback names stay allowed for health checks; a rebinding attack arrives with its own host name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS + ["localhost", "127.0.0.1", "::1"])

# --- CSRF protection & security headers ---
CSRF_TRUSTED_ORIGINS = _env_list('CSRF_TRUSTED_ORIGINS') + CORS_ALLOWED_ORIGINS
# Who may embed the UI in a frame (e.g. a dashboard such as Homarr/Organizr): CSP frame-ancestors syntax.
FRAME_ANCESTORS = os.environ.get('FRAME_ANCESTORS', "'self'").strip() or "'self'"
CONTENT_SECURITY_POLICY = build_csp(FRAME_ANCESTORS)


def _csrf_allowed_hosts(headers: Headers) -> set:
    return _csrf_allowed_hosts_for(headers, APP_CONFIG.get("app_settings", {}).get("app_public_url"), CSRF_TRUSTED_ORIGINS)


def _is_csrf_safe(method: str, headers: Headers) -> bool:
    return _is_csrf_safe_for(method, headers, APP_CONFIG.get("app_settings", {}).get("app_public_url"), CSRF_TRUSTED_ORIGINS)


class SecurityMiddleware:
    """Pure ASGI middleware: CSRF origin check and security response headers."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        reload_app_config_if_changed()
        _configure_oidc()
        headers = Headers(scope=scope)
        if not _is_csrf_safe(scope["method"], headers):
            logger.warning(
                "Blocked cross-origin %s %s (origin=%r, referer=%r, host=%r).",
                scope["method"], scope.get("path"), headers.get("origin"), headers.get("referer"), headers.get("host"),
            )
            response = JSONResponse(
                {"detail": "Cross-origin request blocked. If FileWizard runs behind a reverse proxy, "
                           "forward the original Host header, or set app_public_url / CSRF_TRUSTED_ORIGINS."},
                status_code=403,
            )
            await response(scope, receive, send)
            return

        path = scope.get("path", "")

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers.setdefault("X-Content-Type-Options", "nosniff")
                response_headers.setdefault("Referrer-Policy", "same-origin")
                if FRAME_ANCESTORS == "'self'":
                    response_headers.setdefault("X-Frame-Options", "SAMEORIGIN")
                elif FRAME_ANCESTORS == "'none'":
                    response_headers.setdefault("X-Frame-Options", "DENY")
                if not path.startswith(CSP_EXEMPT_PATHS):
                    response_headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(SecurityMiddleware)

# File downloads are served as they are: compressing them on the fly costs CPU (most outputs are
# compressed already) and drops Content-Length, so browsers could not show download progress.
UNCOMPRESSED_PATHS = ("/download", "/preview")


class CompressionMiddleware:
    """gzip for pages, scripts, styles and API responses."""

    def __init__(self, app):
        self.app = app
        self.gzip_app = GZipMiddleware(app, minimum_size=1024, compresslevel=6)

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not scope.get("path", "").startswith(UNCOMPRESSED_PATHS):
            await self.gzip_app(scope, receive, send)
        else:
            await self.app(scope, receive, send)


app.add_middleware(CompressionMiddleware)


class VersionedStaticFiles(StaticFiles):
    """
    The templates request static files with ?v=<hash of all static files>, so those responses can be
    cached for good and an upgrade still reaches every browser at once. Other requests revalidate.
    """

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if response.status_code in (200, 304):
            versioned = b"v=" in scope.get("query_string", b"")
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable" if versioned else "no-cache"
        return response


def _static_files_version(static_dir: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(p for p in static_dir.rglob("*") if p.is_file()):
        digest.update(str(file_path.relative_to(static_dir)).encode())
        digest.update(file_path.read_bytes())
    return digest.hexdigest()[:12]


# Static / templates
app.mount("/static", VersionedStaticFiles(directory=str(PATHS.BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(PATHS.BASE_DIR / "templates"))
templates.env.globals["static_version"] = _static_files_version(PATHS.BASE_DIR / "static")

# --- AUTH & USER HELPERS ---
http_bearer = HTTPBearer(auto_error=False)

LOCAL_USER = {'sub': 'local_user', 'email': 'local@user.com', 'name': 'Local User'}


def is_user_allowed(user: dict | None) -> bool:
    return _is_user_allowed(user, APP_CONFIG.get("auth_settings", {}), LOCAL_ONLY_MODE)


def get_current_user(request: Request):
    if LOCAL_ONLY_MODE:
        return LOCAL_USER
    user = request.session.get('user')
    # Re-checked on every request so removing someone from the allowlist takes effect immediately.
    if user and not is_user_allowed(user):
        return None
    return user


def _user_from_api_key(raw_key: str) -> dict:
    db = SessionLocal()
    try:
        row = get_active_api_key_by_hash(db, hash_api_key(raw_key))
        if not row:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or revoked API key.")
        user = {"sub": row.user_id, "name": row.user_email or row.user_id}
        if row.user_email:
            user["email"] = row.user_email
            user["email_verified"] = True
        if not is_user_allowed(user):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="This account is not allowed to use this service.",
            )
        try:
            touch_api_key_last_used(db, row)
        except Exception:
            db.rollback()
            logger.debug("Could not update last_used_at for API key %s", row.id, exc_info=True)
        return user
    finally:
        db.close()


async def _user_from_bearer_token(token: str) -> dict:
    if is_api_key_token(token):
        return _user_from_api_key(token)
    if not check_oidc_availability():
        logger.warning("OIDC not available for API authentication")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication system is not properly configured")
    try:
        user = dict(await oauth.oidc.userinfo(token={'access_token': token}))
    except Exception as e:
        logger.error(f"API token validation failed: {e}")
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    if not user.get('sub') or not is_user_allowed(user):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This account is not allowed to use this service.")
    return user


async def require_api_user(request: Request, creds: Optional[HTTPAuthorizationCredentials] = Depends(http_bearer)):
    """Dependency for API routes accepting a scoped API key (X-API-Key / Bearer fw_...) or OIDC bearer token."""
    if LOCAL_ONLY_MODE:
        # Same identity as the UI, so API jobs show up in the history and their downloads work.
        return LOCAL_USER
    x_api_key = (request.headers.get("x-api-key") or "").strip()
    if x_api_key:
        return _user_from_api_key(x_api_key)
    if not creds or not creds.credentials.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return await _user_from_bearer_token(creds.credentials.strip())


async def require_user_or_api(request: Request):
    """Accepts a browser session, an X-API-Key header, or an Authorization Bearer API key / OIDC token."""
    user = get_current_user(request)
    if user:
        return user
    x_api_key = (request.headers.get("x-api-key") or "").strip()
    if x_api_key:
        return _user_from_api_key(x_api_key)
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return await _user_from_bearer_token(token.strip())
    raise HTTPException(status_code=401, detail="Not authenticated")


def is_admin(request: Request) -> bool:
    return _is_user_admin(get_current_user(request), APP_CONFIG.get("auth_settings", {}), LOCAL_ONLY_MODE)

def require_user(request: Request):
    user = get_current_user(request)
    if not user: raise HTTPException(status_code=401, detail="Not authenticated")
    return user

def require_admin(request: Request):
    if not is_admin(request): raise HTTPException(status_code=403, detail="Administrator privileges required.")
    return True

def check_oidc_availability():
    """Check if OIDC is properly configured and registered"""
    if LOCAL_ONLY_MODE:
        return True  # No OIDC needed in local mode
    # In non-local mode, check if registration failed
    return not getattr(app.state, 'oidc_registration_failed', True)

# --- FILE SAVING UTILITY ---
MIN_FREE_DISK_MB = _env_int("MIN_FREE_DISK_MB", 512)
RATE_LIMIT_AUTH_PER_MIN = _env_int("RATE_LIMIT_AUTH_PER_MIN", 30)
RATE_LIMIT_API_PER_MIN = _env_int("RATE_LIMIT_API_PER_MIN", 120)
_auth_rate_limiter = RateLimiter(RATE_LIMIT_AUTH_PER_MIN, window_seconds=60)
_api_rate_limiter = RateLimiter(RATE_LIMIT_API_PER_MIN, window_seconds=60)


def _enforce_disk_space() -> None:
    try:
        check_free_disk_space([PATHS.UPLOADS_DIR, PATHS.PROCESSED_DIR], MIN_FREE_DISK_MB)
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_507_INSUFFICIENT_STORAGE, detail=str(e))


def _enforce_rate_limit(limiter: RateLimiter, request: Request) -> None:
    allowed, retry_after = limiter.check(_client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please try again shortly.",
            headers={"Retry-After": str(retry_after)},
        )


async def save_upload_file(upload_file: UploadFile, destination: Path) -> int:
    """
    Saves an uploaded file to a destination, handling size limits and validating file type.
    This function is used by both the simple API and the legacy direct-upload routes.
    """
    _enforce_disk_space()
    max_size = APP_CONFIG.get("app_settings", {}).get("max_file_size_bytes", 100 * 1024 * 1024)
    
    # Validate file type before processing
    allowed_extensions = APP_CONFIG.get("app_settings", {}).get("allowed_all_extensions", set())
    if not validate_file_type(upload_file.filename, allowed_extensions):
        raise HTTPException(status_code=400, detail=f"File type '{Path(upload_file.filename).suffix}' not allowed.")
    
    tmp_path = destination.with_name(f"{destination.stem}.tmp-{uuid.uuid4().hex}{destination.suffix}")
    size = 0
    try:
        with tmp_path.open("wb") as buffer:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_size:
                    raise HTTPException(status_code=413, detail=f"File exceeds {max_size / 1024 / 1024} MB limit")
                buffer.write(chunk)
        tmp_path.replace(destination)
        return size
    except HTTPException:
        raise  # Re-raise HTTP exceptions
    except Exception as e:
        logger.exception(f"Error saving upload file: {e}")
        # Ensure temp file is cleaned up on error
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            logger.exception("Failed to remove temp upload file after error.")
        raise HTTPException(status_code=500, 
                            detail="Failed to save uploaded file due to server error")
    finally:
        try:
            await upload_file.close()
        except Exception:
            pass  # Don't let close failure mask other errors

def is_allowed_file(filename: str, allowed_extensions: set) -> bool:
    if not allowed_extensions: # If set is empty, allow all
        return True
    return Path(filename).suffix.lower() in allowed_extensions

# --- CHUNKED UPLOADS (for UI) ---
def _max_upload_bytes() -> int:
    return int(APP_CONFIG.get("app_settings", {}).get("max_file_size_bytes", 100 * 1024 * 1024))


@app.post("/upload/chunk")
async def upload_chunk(
    chunk: UploadFile = File(...),
    upload_id: str = Form(...),
    chunk_number: int = Form(...),
    user: dict = Depends(require_user)
):
    temp_dir = chunk_dir_for(user, upload_id)
    if not 0 <= chunk_number < MAX_UPLOAD_CHUNKS:
        raise HTTPException(status_code=400, detail="Invalid chunk_number.")
    _enforce_disk_space()
    chunk_path = temp_dir / f"{chunk_number}.chunk"
    max_size = _max_upload_bytes()

    def save_chunk_sync():
        temp_dir.mkdir(parents=True, exist_ok=True)
        # The size limit applies to the whole file, i.e. all chunks received so far.
        received = sum(p.stat().st_size for p in temp_dir.glob("*.chunk") if p.name != chunk_path.name)
        partial_path = temp_dir / f"{chunk_number}.part"
        try:
            with open(partial_path, "wb") as buffer:
                while True:
                    block = chunk.file.read(1024 * 1024)
                    if not block:
                        break
                    received += len(block)
                    if received > max_size:
                        raise HTTPException(status_code=413, detail=f"File exceeds {max_size / 1024 / 1024:.0f} MB limit")
                    buffer.write(block)
            partial_path.replace(chunk_path)  # only complete chunks are ever stitched
        except HTTPException:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        finally:
            chunk.file.close()
            partial_path.unlink(missing_ok=True)

    await run_in_threadpool(save_chunk_sync)

    return JSONResponse({"message": f"Chunk {chunk_number} for {upload_id} uploaded."})


async def _stitch_chunks(temp_dir: Path, final_path: Path, total_chunks: int):
    """Stitches chunks together memory-efficiently and cleans up."""
    ensure_path_is_safe(temp_dir, [PATHS.CHUNK_TMP_DIR])
    ensure_path_is_safe(final_path, [PATHS.UPLOADS_DIR])
    max_size = _max_upload_bytes()

    # This is a blocking function that will be run in a threadpool
    def do_stitch():
        chunk_paths = [temp_dir / f"{i}.chunk" for i in range(total_chunks)]
        for i, chunk_path in enumerate(chunk_paths):
            if not chunk_path.exists():
                # Raise an exception that can be caught and handled
                raise FileNotFoundError(f"Upload failed: missing chunk {i}")
        if sum(p.stat().st_size for p in chunk_paths) > max_size:
            raise HTTPException(status_code=413, detail=f"File exceeds {max_size / 1024 / 1024:.0f} MB limit")
        # The first chunk becomes the file and the others are appended, so a single-chunk upload
        # (anything up to the browser's 5 MB chunk size) is moved instead of copied.
        try:
            os.replace(chunk_paths[0], final_path)
            remaining = chunk_paths[1:]
        except OSError:  # e.g. CHUNK_TMP_DIR on another file system
            remaining = chunk_paths
        with open(final_path, "ab" if len(remaining) < len(chunk_paths) else "wb") as final_file:
            for chunk_path in remaining:
                with open(chunk_path, "rb") as chunk_file:
                    shutil.copyfileobj(chunk_file, final_file, 1024 * 1024)

    try:
        await run_in_threadpool(do_stitch)
    except FileNotFoundError as e:
        # If a chunk was missing, clean up and re-raise as HTTPException
        final_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        final_path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


UPLOAD_TASK_TYPES = {"conversion", "ocr", "transcription", "tts", "pdf", "split_text"}


def _require_tool_available(tool: str):
    if tool in UNAVAILABLE_TOOLS:
        name = APP_CONFIG.get("conversion_tools", {}).get(tool, {}).get("name", tool)
        raise HTTPException(status_code=400, detail=f"{name} is not installed on this server ('{UNAVAILABLE_TOOLS[tool]}' not found).")


def _validate_task_options(task_type: str, options: dict, is_zip: bool) -> Optional[tuple]:
    """
    Validates a processing request before any file is written. Returns (tool, task_key)
    for conversions. Raises HTTPException(400) for invalid input.
    """
    if task_type not in UPLOAD_TASK_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid task_type: '{task_type}'")
    try:
        if task_type == "transcription":
            whisper_settings = APP_CONFIG.get("transcription_settings", {}).get("whisper", {})
            options["model_size"] = resolve_whisper_model(options.get("model_size"), whisper_settings)
            options["language"] = validate_whisper_language(options.get("language"))
        elif task_type == "tts":
            validate_tts_model_name(options.get("model_name"))
            options.update(resolve_tts_options(options, APP_CONFIG))
        elif task_type == "ocr":
            ocr_settings = APP_CONFIG.get("ocr_settings", {}).get("ocrmypdf", {})
            options["ocr_language"] = resolve_ocr_language(options.get("ocr_language"), ocr_settings)
        elif task_type == "pdf":
            options.update(resolve_pdf_options(options))
        elif task_type == "split_text":
            options["split_parts"] = resolve_split_parts(options.get("split_parts"))
        elif task_type == "conversion":
            all_tools = APP_CONFIG.get("conversion_tools", {}).keys()
            tool, task_key = _parse_tool_and_task_key(options.get("output_format") or "", all_tools)
            _require_tool_available(tool)
            return tool, task_key
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return None


def _parse_tool_and_task_key(output_format: str, all_tool_keys: list) -> (str, str):
    """Robustly parses an output_format string to find the matching tool and task key."""
    # Sort keys by length descending to match longest prefix first (e.g., 'ghostscript_image' before 'ghostscript')
    for tool_key in sorted(all_tool_keys, key=len, reverse=True):
        if output_format.startswith(tool_key + '_'):
            task_key = output_format[len(tool_key) + 1:]
            return tool_key, task_key
    raise ValueError(f"Could not determine tool from output_format: {output_format}")

@app.post("/upload/finalize", response_model=JobSchema, status_code=status.HTTP_202_ACCEPTED)
async def finalize_upload(request: Request, payload: FinalizeUploadPayload, user: dict = Depends(require_user), db: Session = Depends(get_db)):
    temp_dir = chunk_dir_for(user, payload.upload_id)
    if not temp_dir.is_dir():
        raise HTTPException(status_code=404, detail="Upload session not found or already finalized.")

    # Validate everything before stitching, so a rejected request leaves no files behind.
    try:
        if not 1 <= payload.total_chunks <= MAX_UPLOAD_CHUNKS:
            raise HTTPException(status_code=400, detail="Invalid total_chunks.")

        webhook_config = APP_CONFIG.get("webhook_settings", {})
        if payload.callback_url and not is_allowed_callback_url(payload.callback_url, webhook_config.get("allowed_callback_urls", [])):
            raise HTTPException(status_code=400, detail="Provided callback_url is not allowed.")

        # Validate file type before processing
        allowed_extensions = APP_CONFIG.get("app_settings", {}).get("allowed_all_extensions", set())
        if not validate_file_type(payload.original_filename, allowed_extensions):
            raise HTTPException(status_code=400, detail=f"File type '{Path(payload.original_filename).suffix}' not allowed.")

        safe_filename = safe_basename(payload.original_filename)
        is_zip = Path(safe_filename).suffix == '.zip'
        options = payload.model_dump(exclude={"task_type", "upload_id", "original_filename", "total_chunks"})
        is_source = payload.task_type == SOURCE_TASK
        if is_source and Path(safe_filename).suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="The page editor only takes PDF files.")
        tool, task_key = (None if is_source else _validate_task_options(payload.task_type, options, is_zip)) or (None, None)
    except HTTPException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    job_id = uuid.uuid4().hex
    final_path = PATHS.UPLOADS_DIR / f"{Path(safe_filename).stem}_{job_id}{Path(safe_filename).suffix}"
    await _stitch_chunks(temp_dir, final_path, payload.total_chunks)

    base_url = str(request.base_url)

    if is_source:
        # A PDF for the page editor: kept like a result, so its pages can be shown and used.
        stored_path = PATHS.PROCESSED_DIR / final_path.name
        await run_in_threadpool(shutil.move, final_path, stored_path)
        create_job(db=db, job=JobCreate(
            id=job_id, user_id=user['sub'], task_type=SOURCE_TASK, original_filename=payload.original_filename,
            input_filepath="", input_filesize=stored_path.stat().st_size, processed_filepath=str(stored_path),
        ))
        mark_job_as_completed(db, job_id, output_filepath_str=str(stored_path))
    elif tool == 'pandoc_academic':
        # This is a single job that processes a ZIP file as a project.
        dispatch_single_file_job(payload.original_filename, str(final_path), "conversion", user, db, APP_CONFIG, base_url, job_id=job_id, options=options)

    elif is_zip:
        # Batch processing: every file in the archive becomes a sub-job.
        job_data = JobCreate(
            id=job_id, user_id=user['sub'], task_type="unzip",
            original_filename=payload.original_filename, input_filepath=str(final_path),
            input_filesize=final_path.stat().st_size, callback_url=payload.callback_url
        )
        create_job(db=db, job=job_data)
        unzip_and_dispatch_task(job_id, str(final_path), payload.task_type, options, user, APP_CONFIG, base_url)
    else:
        # This is the logic for all other single-file uploads.
        dispatch_single_file_job(payload.original_filename, str(final_path), payload.task_type, user, db, APP_CONFIG, base_url, job_id=job_id, options=options)

    # Return the full job so the frontend can render its row immediately.
    db.expire_all()
    db_job = get_job(db, job_id)
    if not db_job:
        raise HTTPException(status_code=400, detail="This file type is not supported for the selected task.")
    return db_job


# --- LEGACY DIRECT-UPLOAD ROUTES (kept for compatibility) ---
@app.post("/transcribe-audio", status_code=status.HTTP_202_ACCEPTED)
async def submit_audio_transcription(
    request: Request, file: UploadFile = File(...), model_size: str = Form("base"),
    generate_timestamps: bool = Form(False),
    language: Optional[str] = Form(None),
    db: Session = Depends(get_db), user: dict = Depends(require_user)
):
    allowed_audio_exts = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus"}
    if not is_allowed_file(file.filename, allowed_audio_exts):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid audio file type.")

    whisper_config = APP_CONFIG.get("transcription_settings", {}).get("whisper", {})
    if model_size not in whisper_config.get("allowed_models", []):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid model size: {model_size}.")
    try:
        validated_language = validate_whisper_language(language)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    job_id, safe_name = uuid.uuid4().hex, safe_basename(file.filename)
    stem, suffix = Path(safe_name).stem, Path(safe_name).suffix
    upload_path = PATHS.UPLOADS_DIR / f"{stem}_{job_id}{suffix}"
    output_suffix = '.srt' if generate_timestamps else '.txt'
    processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}{output_suffix}"
    input_size = await save_upload_file(file, upload_path)
    base_url = str(request.base_url)

    job_data = JobCreate(id=job_id, user_id=user['sub'], task_type="transcription", original_filename=file.filename,
                         input_filepath=str(upload_path), input_filesize=input_size, processed_filepath=str(processed_path))
    new_job = create_job(db=db, job=job_data)
    run_transcription_task(
        new_job.id,
        str(upload_path),
        str(processed_path),
        model_size,
        whisper_settings=whisper_config,
        app_config=APP_CONFIG,
        base_url=base_url,
        generate_timestamps=generate_timestamps,
        language=validated_language,
    )
    return {"job_id": new_job.id, "status": new_job.status, "status_url": f"/job/{new_job.id}"}

@app.post("/convert-file", status_code=status.HTTP_202_ACCEPTED)
async def submit_file_conversion(request: Request, file: UploadFile = File(...), output_format: str = Form(...), db: Session = Depends(get_db), user: dict = Depends(require_user)):
    allowed_exts = APP_CONFIG.get("app_settings", {}).get("allowed_all_extensions", set())
    if not is_allowed_file(file.filename, allowed_exts):
        raise HTTPException(status_code=400, detail=f"File type '{Path(file.filename).suffix}' not allowed.")
    conversion_tools = APP_CONFIG.get("conversion_tools", {})
    try:
        # Tool ids may contain '_' (ghostscript_pdf, ffmpeg_audio, ...), so match against the known ids.
        tool, task_key = _parse_tool_and_task_key(output_format, conversion_tools.keys())
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid output format selected.")
    _require_tool_available(tool)

    job_id, safe_name = uuid.uuid4().hex, safe_basename(file.filename)
    original_stem = Path(safe_name).stem
    target_ext = task_key.split('_')[0]
    if tool == "ghostscript_pdf": target_ext = "pdf"
    upload_path = PATHS.UPLOADS_DIR / f"{original_stem}_{job_id}{Path(safe_name).suffix}"
    processed_path = PATHS.PROCESSED_DIR / f"{original_stem}_{job_id}.{target_ext}"
    input_size = await save_upload_file(file, upload_path)
    base_url = str(request.base_url)

    job_data = JobCreate(id=job_id, user_id=user['sub'], task_type="conversion", original_filename=file.filename,
                         input_filepath=str(upload_path), input_filesize=input_size, processed_filepath=str(processed_path))
    new_job = create_job(db=db, job=job_data)
    run_conversion_task(new_job.id, str(upload_path), str(processed_path), tool, task_key, conversion_tools, APP_CONFIG, base_url)
    return {"job_id": new_job.id, "status": new_job.status, "status_url": f"/job/{new_job.id}"}

@app.post("/ocr-pdf", status_code=status.HTTP_202_ACCEPTED)
async def submit_pdf_ocr(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db), user: dict = Depends(require_user)):
    if not is_allowed_file(file.filename, {".pdf"}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file type. Please upload a PDF.")
    job_id, safe_name = uuid.uuid4().hex, safe_basename(file.filename)
    unique_filename = f"{Path(safe_name).stem}_{job_id}{Path(safe_name).suffix}"
    upload_path = PATHS.UPLOADS_DIR / unique_filename
    processed_path = PATHS.PROCESSED_DIR / unique_filename
    input_size = await save_upload_file(file, upload_path)
    base_url = str(request.base_url)

    job_data = JobCreate(id=job_id, user_id=user['sub'], task_type="ocr", original_filename=file.filename,
                         input_filepath=str(upload_path), input_filesize=input_size, processed_filepath=str(processed_path))
    new_job = create_job(db=db, job=job_data)
    ocr_settings = APP_CONFIG.get("ocr_settings", {}).get("ocrmypdf", {})
    run_pdf_ocr_task(new_job.id, str(upload_path), str(processed_path), ocr_settings, APP_CONFIG, base_url)
    return {"job_id": new_job.id, "status": new_job.status, "status_url": f"/job/{new_job.id}"}

@app.post("/ocr-image", status_code=status.HTTP_202_ACCEPTED)
async def submit_image_ocr(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db), user: dict = Depends(require_user)):
    allowed_exts = {".png", ".jpg", ".jpeg", ".tiff", ".tif"}
    if not is_allowed_file(file.filename, allowed_exts):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file type. Please upload a PNG, JPG, or TIFF.")
    job_id, safe_name = uuid.uuid4().hex, safe_basename(file.filename)
    file_ext = Path(safe_name).suffix
    unique_filename = f"{Path(safe_name).stem}_{job_id}{file_ext}"
    upload_path = PATHS.UPLOADS_DIR / unique_filename
    processed_path = PATHS.PROCESSED_DIR / f"{Path(safe_name).stem}_{job_id}.pdf"
    input_size = await save_upload_file(file, upload_path)
    base_url = str(request.base_url)

    job_data = JobCreate(id=job_id, user_id=user['sub'], task_type="ocr-image", original_filename=file.filename,
                         input_filepath=str(upload_path), input_filesize=input_size, processed_filepath=str(processed_path))
    new_job = create_job(db=db, job=job_data)
    run_image_ocr_task(new_job.id, str(upload_path), str(processed_path), APP_CONFIG, base_url)
    return {"job_id": new_job.id, "status": new_job.status, "status_url": f"/job/{new_job.id}"}

# --------------------------------------------------------------------------------
# --- API V1 ROUTES (for programmatic access)
# --------------------------------------------------------------------------------
@app.get("/api/v1/ocr-languages")
async def get_ocr_languages(user: dict = Depends(require_user_or_api)):
    """Installed Tesseract languages and the configured default."""
    languages = await run_in_threadpool(installed_ocr_languages)
    default = APP_CONFIG.get("ocr_settings", {}).get("ocrmypdf", {}).get("language") or "eng"
    return {"languages": languages, "default": default}


@app.get("/api/v1/tts-voices")
async def get_tts_voices_list(user: dict = Depends(require_user_or_api)):
    if not installed_tts_engines():
        return JSONResponse(content={"error": "TTS feature not configured on server (no TTS engines found)."}, status_code=501)
    # Listing can take a while (network, kokoro-tts runs); it must not block the event loop.
    return await run_in_threadpool(available_tts_voices)

# --- Standard API endpoint (non-chunked) ---
@app.post("/api/v1/process", status_code=status.HTTP_202_ACCEPTED, tags=["Webhook API"])
async def api_process_file(
    request: Request, file: UploadFile = File(...), task_type: str = Form(...), callback_url: str = Form(...),
    model_size: Optional[str] = Form("base"), model_name: Optional[str] = Form(None),
    output_format: Optional[str] = Form(None),
    generate_timestamps: bool = Form(False),
    language: Optional[str] = Form(None),
    ocr_language: Optional[str] = Form(None),
    tts_format: str = Form("wav"), skip_characters: Optional[str] = Form(None),
    skip_chapters: str = Form(""), skip_front_matter: bool = Form(True),
    db: Session = Depends(get_db), user: dict = Depends(require_api_user)
):
    """
    Programmatically submit a file for processing via a single HTTP request.
    This is the recommended endpoint for services like n8n.
    Requires bearer token authentication unless in LOCAL_ONLY_MODE.
    """
    webhook_config = APP_CONFIG.get("webhook_settings", {})
    _enforce_rate_limit(_api_rate_limiter, request)
    if not webhook_config.get("enabled", False):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Webhook processing is disabled on the server.")

    if not is_allowed_callback_url(callback_url, webhook_config.get("allowed_callback_urls", [])):
        logger.warning(f"Rejected webhook from user '{user.get('email')}' with disallowed callback URL: {callback_url}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provided callback_url is not in the list of allowed URLs.")

    # Validate the request before anything is written to disk.
    job_id = uuid.uuid4().hex
    safe_name = safe_basename(file.filename)
    stem, suffix = Path(safe_name).stem, Path(safe_name).suffix
    validated_language = None
    if task_type == "transcription":
        whisper_config = APP_CONFIG.get("transcription_settings", {}).get("whisper", {})
        try:
            model_size = resolve_whisper_model(model_size, whisper_config)
            validated_language = validate_whisper_language(language)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}{'.srt' if generate_timestamps else '.txt'}"
    elif task_type == "tts":
        if not is_allowed_file(file.filename, TTS_EXTENSIONS):
            raise HTTPException(status_code=400, detail=f"Invalid file type for TTS, requires one of {', '.join(sorted(TTS_EXTENSIONS))}")
        try:
            validate_tts_model_name(model_name)
            tts_options = resolve_tts_options({"tts_format": tts_format, "skip_characters": skip_characters, "skip_chapters": skip_chapters,
                                               "skip_front_matter": skip_front_matter}, APP_CONFIG)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}.{tts_options['tts_format']}"
    elif task_type == "conversion":
        if not output_format:
            raise HTTPException(status_code=400, detail="output_format is required for conversion task.")
        conversion_tools = APP_CONFIG.get("conversion_tools", {})
        try:
            tool, task_key = _parse_tool_and_task_key(output_format, conversion_tools.keys())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid output_format selected.")
        _require_tool_available(tool)
        target_ext = task_key.split('_')[0]
        if tool == "ghostscript_pdf": target_ext = "pdf"
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}.{target_ext}"
    elif task_type in ("ocr", "ocr-image"):
        if task_type == "ocr" and not is_allowed_file(file.filename, {".pdf"}):
            raise HTTPException(status_code=400, detail="Invalid file type for ocr, requires .pdf")
        if task_type == "ocr-image" and not is_allowed_file(file.filename, {".png", ".jpg", ".jpeg", ".tiff", ".tif"}):
            raise HTTPException(status_code=400, detail="Invalid file type for ocr-image.")
        ocr_settings = APP_CONFIG.get("ocr_settings", {}).get("ocrmypdf", {})
        try:
            ocr_language = resolve_ocr_language(ocr_language, ocr_settings)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        # Both produce a searchable PDF.
        processed_path = PATHS.PROCESSED_DIR / f"{stem}_{job_id}.pdf"
    else:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid task_type: '{task_type}'")

    upload_path = PATHS.UPLOADS_DIR / f"{stem}_{job_id}{suffix}"
    try:
        input_size = await save_upload_file(file, upload_path)
    except HTTPException as e:
        raise e # Re-raise exceptions from save_upload_file (e.g., file too large)
    except Exception as e:
        logger.exception("Failed to save uploaded file for webhook processing.")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to save file: {e}")

    base_url = str(request.base_url)
    create_job(db=db, job=JobCreate(
        id=job_id, user_id=user['sub'], original_filename=file.filename,
        input_filepath=str(upload_path), input_filesize=input_size,
        callback_url=callback_url, task_type=task_type, processed_filepath=str(processed_path),
    ))

    # --- API Task Dispatching Logic ---
    if task_type == "transcription":
        run_transcription_task(
            job_id,
            str(upload_path),
            str(processed_path),
            model_size,
            whisper_config,
            APP_CONFIG,
            base_url,
            generate_timestamps=generate_timestamps,
            language=validated_language,
        )
    elif task_type == "tts":
        run_tts_task(job_id, str(upload_path), str(processed_path), model_name, APP_CONFIG.get("tts_settings", {}), APP_CONFIG, base_url, options=tts_options)
    elif task_type == "conversion":
        run_conversion_task(job_id, str(upload_path), str(processed_path), tool, task_key, conversion_tools, APP_CONFIG, base_url)
    elif task_type == "ocr":
        run_pdf_ocr_task(job_id, str(upload_path), str(processed_path), dict(ocr_settings, language=ocr_language), APP_CONFIG, base_url)
    elif task_type == "ocr-image":
        run_image_ocr_task(job_id, str(upload_path), str(processed_path), APP_CONFIG, base_url, ocr_language)

    return {"job_id": job_id, "status": "pending"}


def url_import_enabled() -> bool:
    return bool(APP_CONFIG.get("url_import_settings", {}).get("enabled", True)) and importlib.util.find_spec("yt_dlp") is not None


@app.post("/api/v1/transcribe-url", response_model=JobSchema, status_code=status.HTTP_202_ACCEPTED)
async def transcribe_url(request: Request, payload: TranscribeUrlPayload, user: dict = Depends(require_user_or_api), db: Session = Depends(get_db)):
    """Transcribes the audio behind a link: a YouTube video, a podcast episode or feed (newest episode), or a media file."""
    _enforce_rate_limit(_api_rate_limiter, request)
    if not url_import_enabled():
        raise HTTPException(status_code=403, detail="Transcribing links is disabled on this server.")
    webhook_config = APP_CONFIG.get("webhook_settings", {})
    if payload.callback_url and not is_allowed_callback_url(payload.callback_url, webhook_config.get("allowed_callback_urls", [])):
        raise HTTPException(status_code=400, detail="Provided callback_url is not allowed.")
    whisper_settings = APP_CONFIG.get("transcription_settings", {}).get("whisper", {})
    try:
        url = validate_media_url(payload.url)
        model_size = resolve_whisper_model(payload.model_size, whisper_settings)
        language = validate_whisper_language(payload.language)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _enforce_disk_space()

    job_id = uuid.uuid4().hex
    job = create_job(db=db, job=JobCreate(
        id=job_id, user_id=user['sub'], task_type="transcription",
        original_filename=url,  # replaced by the title once the recording is downloaded
        input_filepath=str(PATHS.CHUNK_TMP_DIR / f"url_{job_id}" / "media"), callback_url=payload.callback_url,
    ))
    run_url_transcription_task(job_id, url, model_size, whisper_settings, APP_CONFIG, str(request.base_url),
                               generate_timestamps=payload.generate_timestamps, language=language)
    return job


@app.post("/api/v1/jobs/{job_id}/next", response_model=JobSchema, status_code=status.HTTP_202_ACCEPTED)
async def add_next_step(job_id: str, request: Request, payload: TaskPayload, user: dict = Depends(require_user_or_api), db: Session = Depends(get_db)):
    """
    Pipelines: runs a task on the result of a job. If the job is not finished yet, the new job
    waits for it; it can have next steps of its own. A result that is a ZIP is processed file by file.
    """
    _enforce_rate_limit(_api_rate_limiter, request)
    source = get_job(db, job_id)
    if not source or source.user_id != user["sub"]:
        raise HTTPException(status_code=404, detail="Job not found.")
    if source.status in ("failed", "cancelled"):
        raise HTTPException(status_code=400, detail="This job has no result to continue with.")
    if source.task_type == "unzip":
        raise HTTPException(status_code=400, detail="A batch can't be continued as a whole. Continue with the files in it.")
    options = payload.model_dump(exclude={"task_type"})
    _validate_task_options(payload.task_type, options, False)
    suffix = Path(source.processed_filepath).suffix.lower() if source.processed_filepath else None  # None: a link that is still downloading
    problem = input_problem(payload.task_type, options, suffix) if suffix is not None else ""
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    _enforce_disk_space()

    step_id = uuid.uuid4().hex
    is_batch = suffix == ".zip" and not options["output_format"].startswith("pandoc_academic_")
    stem = Path(source.original_filename).stem if suffix else source.original_filename
    name = f"{stem}{suffix or ''}"
    step = create_job(db=db, job=JobCreate(
        id=step_id, user_id=user["sub"], task_type="unzip" if is_batch else payload.task_type, original_filename=name, input_filepath="",
        # Not there yet, but its extension tells which steps can follow.
        processed_filepath=None if is_batch else str(PATHS.PROCESSED_DIR / f"{Path(safe_basename(name)).stem}_{step_id}{output_suffix_for(payload.task_type, options)}"),
        source_job_id=job_id, step_options=json.dumps({**options, "task_type": payload.task_type}),
    ))
    db.refresh(source)
    if source.status in FINAL_JOB_STATES:
        start_next_steps_task(job_id)
        db.expire_all()
    return step


@app.post("/api/v1/pdf/edit", response_model=JobSchema, status_code=status.HTTP_202_ACCEPTED)
async def edit_pdf(request: Request, payload: PdfEditPayload, user: dict = Depends(require_user_or_api), db: Session = Depends(get_db)):
    """Builds a PDF from pages of one or more PDF results, in the given order: merging, rearranging, rotating, removing pages."""
    _enforce_rate_limit(_api_rate_limiter, request)
    try:
        options = resolve_pdf_options({"pdf_split_every": payload.split_every, "pdf_compress": payload.compress})
        if not 1 <= len(payload.pages) <= MAX_PDF_PAGES:
            raise ValueError(f"Choose between 1 and {MAX_PDF_PAGES} pages.")
        if any(page.page < 1 or page.rotate not in ROTATIONS for page in payload.pages):
            raise ValueError("Invalid page number or rotation.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    paths = {}
    for source_id in {page.job_id for page in payload.pages}:
        source = get_job(db, source_id)
        if not source or source.user_id != user["sub"] or source.status != "completed" or not source.processed_filepath:
            raise HTTPException(status_code=404, detail="One of the PDFs no longer exists. Please add it again.")
        path = ensure_path_is_safe(Path(source.processed_filepath), [PATHS.PROCESSED_DIR])
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise HTTPException(status_code=404, detail="One of the PDFs no longer exists. Please add it again.")
        paths[source_id] = str(path)
    _enforce_disk_space()

    options["pages"] = [[paths[page.job_id], page.page, page.rotate] for page in payload.pages]
    job_id = uuid.uuid4().hex
    name = f"{Path(payload.name or get_job(db, payload.pages[0].job_id).original_filename).stem[:200]}.pdf"
    output_path = PATHS.PROCESSED_DIR / f"{Path(safe_basename(name)).stem}_{job_id}{output_suffix_for('pdf', options)}"
    job = create_job(db=db, job=JobCreate(
        id=job_id, user_id=user["sub"], task_type="pdf", original_filename=name, input_filepath="",
        input_filesize=sum(Path(path).stat().st_size for path in paths.values()), processed_filepath=str(output_path),
    ))
    run_pdf_task(job_id, None, str(output_path), options, APP_CONFIG, str(request.base_url))
    db.refresh(job)
    return job


@app.get("/api/v1/tts-voices/sample")
def get_voice_sample(request: Request, voice: str, user: dict = Depends(require_user_or_api)):
    """
    A short WAV with the voice. The first request for a voice starts making it and returns 202;
    ask again until the sample is there. Samples are kept.
    """
    try:
        validate_tts_model_name(voice)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not any(known["id"] == voice for known in available_tts_voices()):
        raise HTTPException(status_code=404, detail="Unknown voice.")
    sample_path = _voice_sample_path(voice)
    if sample_path.is_file():
        return FileResponse(sample_path, media_type="audio/wav", headers={"Cache-Control": "private, no-cache"})
    error_path, pending_path = sample_path.with_suffix(".error"), sample_path.with_suffix(".pending")
    if error_path.is_file():
        message = error_path.read_text(encoding="utf-8")
        error_path.unlink(missing_ok=True)  # the next request tries again
        raise HTTPException(status_code=502, detail=f"This voice could not be loaded: {message}")
    if not pending_path.is_file() or pending_path.stat().st_mtime < time.time() - VOICE_SAMPLE_WAIT_SECONDS:
        _enforce_rate_limit(_api_rate_limiter, request)
        _enforce_disk_space()
        sample_path.parent.mkdir(exist_ok=True)
        pending_path.touch()
        make_voice_sample_task(voice, str(sample_path), APP_CONFIG.get("tts_settings", {}))
    return JSONResponse({"status": "pending"}, status_code=202)


# --- Chunked API endpoints (optional) ---
@app.post("/api/v1/upload/chunk", tags=["Webhook API"])
async def api_upload_chunk(
    chunk: UploadFile = File(...), upload_id: str = Form(...), chunk_number: int = Form(...),
    user: dict = Depends(require_api_user)
):
    """API endpoint for uploading a single file chunk."""
    webhook_config = APP_CONFIG.get("webhook_settings", {})
    if not webhook_config.get("enabled", False) or not webhook_config.get("allow_chunked_api_uploads", False):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Chunked API uploads are disabled.")

    return await upload_chunk(chunk, upload_id, chunk_number, user)

@app.post("/api/v1/upload/finalize", status_code=status.HTTP_202_ACCEPTED, tags=["Webhook API"])
async def api_finalize_upload(
    request: Request, payload: FinalizeUploadPayload, user: dict = Depends(require_api_user), db: Session = Depends(get_db)
):
    """API endpoint to finalize a chunked upload and start a processing job."""
    webhook_config = APP_CONFIG.get("webhook_settings", {})
    if not webhook_config.get("enabled", False) or not webhook_config.get("allow_chunked_api_uploads", False):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Chunked API uploads are disabled.")

    # Validate callback URL if provided for a webhook job
    if payload.callback_url and not is_allowed_callback_url(payload.callback_url, webhook_config.get("allowed_callback_urls", [])):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provided callback_url is not allowed.")

    # Re-use the main finalization logic, but with API user context
    return await finalize_upload(request, payload, user, db)


# --------------------------------------------------------------------------------
# --- AUTH, PAGE, SETTINGS & JOB ROUTES
# --------------------------------------------------------------------------------
app.include_router(
    build_auth_router(
        local_only_mode=LOCAL_ONLY_MODE,
        oauth=oauth,
        get_app_config=lambda: APP_CONFIG,
        check_oidc_availability=check_oidc_availability,
        get_current_user=get_current_user,
        is_user_allowed=is_user_allowed,
        enforce_auth_rate_limit=lambda request: _enforce_rate_limit(_auth_rate_limiter, request),
    )
)


@app.get("/")
async def get_index(request: Request):
    user = get_current_user(request)
    admin_status = is_admin(request)
    whisper_models = APP_CONFIG.get("transcription_settings", {}).get("whisper", {}).get("allowed_models", [])
    # The browser only needs names, inputs and output formats; command templates stay server-side.
    conversion_tools = {
        tool_id: {"name": tool.get("name", tool_id), "formats": tool.get("formats") or {},
                  "supported_input": sorted({str(ext).lower() for ext in tool.get("supported_input") or []})}
        for tool_id, tool in APP_CONFIG.get("conversion_tools", {}).items()
        if isinstance(tool, dict) and tool_id not in UNAVAILABLE_TOOLS
    }
    app_settings = APP_CONFIG.get("app_settings", {})
    # Lets the page reject files the server would refuse before uploading them.
    upload_limits = {
        "max_file_size_bytes": _max_upload_bytes(),
        "allowed_extensions": sorted(str(ext).lower() for ext in app_settings.get("allowed_all_extensions") or []),
        "ocr_extensions": sorted(OCR_IMAGE_EXTENSIONS | {".pdf"}),
        "tts_extensions": sorted(TTS_EXTENSIONS),
    }
    return templates.TemplateResponse(request, "index.html", {
        "user": user, "is_admin": admin_status,
        "whisper_models": sorted(list(whisper_models)),
        "whisper_languages": WHISPER_LANGUAGES,
        "conversion_tools": conversion_tools, "upload_limits": upload_limits, "local_only_mode": LOCAL_ONLY_MODE,
        "url_import_enabled": url_import_enabled(),
        "preview_extensions": sorted(TEXT_EXTENSIONS | MEDIA_TYPES.keys() | {".pdf"}),
        "skip_characters": APP_CONFIG.get("tts_settings", {}).get("skip_characters") or "",
    })


# --- Settings page & API ---
# Editing a command template from the browser decides which programs the server executes, so it
# is off unless explicitly enabled. Templates can always be changed in config/settings.yml.
ALLOW_COMMAND_EDITS = _env_flag("ALLOW_COMMAND_EDITS", False)


def _validate_settings_payload(payload: dict) -> List[str]:
    return _validate_settings_payload_for(
        payload,
        current_tools=APP_CONFIG.get("conversion_tools", {}),
        allow_command_edits=ALLOW_COMMAND_EDITS,
        ocr_language_validator=resolve_ocr_language,
        command_validator=validate_and_build_command,
    )


app.include_router(
    build_settings_router(
        templates=templates,
        local_only_mode=LOCAL_ONLY_MODE,
        allow_command_edits=ALLOW_COMMAND_EDITS,
        get_app_config=lambda: APP_CONFIG,
        get_paths=lambda: PATHS,
        get_unavailable_tools=lambda: UNAVAILABLE_TOOLS,
        get_current_user=get_current_user,
        is_admin=is_admin,
        require_admin=require_admin,
        installed_ocr_languages=installed_ocr_languages,
        validate_settings_payload=_validate_settings_payload,
        load_app_config=load_app_config,
        configure_oidc=_configure_oidc,
    )
)


def _delete_job_files(jobs) -> tuple[int, list]:
    return _delete_job_files_in(jobs, PATHS.PROCESSED_DIR)


def delete_jobs_and_files(db: Session, jobs: list) -> tuple[list, int]:
    return _delete_jobs_and_files_in(db, jobs, PATHS.PROCESSED_DIR, [PATHS.UPLOADS_DIR, PATHS.CHUNK_TMP_DIR])


app.include_router(
    build_jobs_router(
        get_db=get_db,
        require_user=require_user,
        require_user_or_api=require_user_or_api,
        get_paths=lambda: PATHS,
    )
)


def render_pdf_page(path: Path, page: int, size: int) -> bytes:
    with tempfile.TemporaryDirectory(prefix="filewizard-page-") as work_dir:
        target = Path(work_dir) / "page"
        run_command(render_command(path, page, size, target), timeout=30)
        return target.with_suffix(".jpg").read_bytes()


app.include_router(
    build_files_router(
        get_db=get_db,
        require_user_or_api=require_user_or_api,
        get_paths=lambda: PATHS,
        render_page=render_pdf_page,
    )
)

app.include_router(
    build_api_keys_router(
        get_db=get_db,
        require_user=require_user,
        enforce_api_rate_limit=lambda request: _enforce_rate_limit(_api_rate_limiter, request),
    )
)

@app.get("/api/v1/supported-formats/{file_extension}")
async def get_supported_formats_for_file_type(file_extension: str, user: dict = Depends(require_user_or_api)):
    """
    Get supported output formats for a given file extension.
    The file_extension should include the dot (e.g., '.pdf', '.docx').
    """
    if not file_extension.startswith('.'):
        file_extension = '.' + file_extension
    supported_formats = get_supported_output_formats_for_file(f"file{file_extension}", APP_CONFIG.get("conversion_tools", {}))
    return {"formats": supported_formats}


@app.get("/api/formats/count")
async def get_formats_count():
    """
    Returns the number of supported input and output formats of the installed tools.
    """
    input_formats = set()
    output_formats = set()
    for tool, config in APP_CONFIG.get('conversion_tools', {}).items():
        if not isinstance(config, dict) or tool in UNAVAILABLE_TOOLS:
            continue
        input_formats.update(config.get('supported_input') or [])
        output_formats.update((config.get('formats') or {}).keys())
    return {
        "input_formats_count": len(input_formats),
        "output_formats_count": len(output_formats)
    }

@app.get("/health")
async def health():
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception:
        logger.exception("Health check failed")
        return JSONResponse({"ok": False}, status_code=500)
    return {"ok": True, "version": os.environ.get("FILEWIZARD_VERSION", "dev"),
            "variant": os.environ.get("FILEWIZARD_VARIANT", "")}

@app.get('/favicon.ico', include_in_schema=False)
async def favicon():
    return FileResponse(str(PATHS.BASE_DIR / 'static' / 'favicon.png'))

