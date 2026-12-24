"""Phonon (in-process) and Qwen3-TTS (over HTTP) speech engines. Piper and Kokoro live in main.py."""

import importlib.util
import io
import logging
import os
import platform
import re
import threading
from functools import lru_cache
from typing import Dict, List

import httpx

from filewizard.audiobook import read_wav
from filewizard.security import validate_tts_model_name

logger = logging.getLogger(__name__)

# --- Phonon (https://github.com/gradium-ai/xn-ptts, package "ptts") -------------------------------
_PHONON_CPU_FLAGS = {"avx2", "fma", "f16c"}  # the x86-64 wheels crash without these
_PHONON_LANGUAGES = {
    "en": "English", "fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese", "ar": "Arabic", "hi": "Hindi",
    "ko": "Korean", "pl": "Polish", "sv": "Swedish", "fi": "Finnish", "no": "Norwegian", "it": "Italian", "nl": "Dutch",
    "ja": "Japanese",
}
_PHONON_MODEL_RE = re.compile(r"hf://[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(@[A-Za-z0-9._-]+)?")
_phonon_models: Dict[tuple, object] = {}
_phonon_lock = threading.Lock()


@lru_cache(maxsize=1)
def phonon_available() -> bool:
    if importlib.util.find_spec("ptts") is None:
        return False
    if platform.machine().lower() in ("x86_64", "amd64"):
        try:
            with open("/proc/cpuinfo", encoding="utf8", errors="replace") as f:
                flags = next((set(line.split(":", 1)[1].split()) for line in f if line.startswith("flags")), set())
        except OSError:
            return True  # not Linux
        if not _PHONON_CPU_FLAGS <= flags:
            logger.warning("Phonon TTS is disabled: this CPU has no AVX2/FMA support.")
            return False
    return True


def phonon_models(settings: dict) -> Dict[str, str]:
    """Language code -> model from tts_settings.phonon.models; an empty value is the package's default model."""
    models = settings.get("models")
    if not isinstance(models, dict):
        return {"en": ""}
    # Unquoted "no:" (Norwegian) is the boolean false in YAML.
    models = {"no" if lang is False else str(lang): str(model or "") for lang, model in models.items()}
    return {lang: model for lang, model in models.items() if lang in _PHONON_LANGUAGES}


def _usable(voices: List[dict]) -> List[dict]:
    """Leaves out voices whose id would be refused when a job is submitted."""
    usable = []
    for voice in voices:
        try:
            validate_tts_model_name(voice["id"])
            usable.append(voice)
        except ValueError:
            logger.warning("Ignoring the voice %r: unsupported characters in its name.", voice["id"])
    return usable


def list_phonon_voices(settings: dict) -> tuple:
    """Returns (voices, complete); complete is False when the voice catalogue could not be fetched."""
    import ptts

    models = phonon_models(settings)
    voices = [{"id": f"phonon/{lang}/default", "name": f"Phonon ({lang}): default voice",
               "language": {"name": f"Phonon: {_PHONON_LANGUAGES[lang]}"}, "local": False} for lang in models]
    codes = {name.lower(): code for code, name in _PHONON_LANGUAGES.items()}
    try:
        catalog = ptts.catalog_voices()
    except Exception as e:
        logger.warning("Could not fetch the Phonon voice catalogue (%s); only the default voice is offered.", e)
        return voices, False
    for voice in catalog:
        language = str(voice.get("language") or "").lower()
        lang = codes.get(language, re.split(r"[-_]", language)[0])
        voice_id = voice.get("voice_id") or voice.get("name")
        if lang in models and voice_id:
            voices.append({"id": f"phonon/{lang}/{voice_id}", "name": f"Phonon ({lang}): {voice.get('name') or voice_id}",
                           "language": {"name": f"Phonon: {_PHONON_LANGUAGES[lang]}"}, "local": False})
    return _usable(voices), True


def phonon_synthesizer(lang: str, voice: str, settings: dict):
    """Returns a function text -> (sample rate, PCM). Models are downloaded on first use and stay loaded (~100 MB)."""
    import numpy as np
    import ptts

    models = phonon_models(settings)
    if lang not in models:
        raise ValueError(f"No Phonon model is configured for '{lang}' (tts_settings.phonon.models).")
    model_name = models[lang]
    if model_name and not _PHONON_MODEL_RE.fullmatch(model_name):
        raise ValueError(f"Invalid Phonon model '{model_name}'; expected hf://owner/name or hf://owner/name@revision.")
    with _phonon_lock:
        model = _phonon_models.get((lang, model_name))
        if model is None:
            ptts.set_num_threads(min(4, os.cpu_count() or 1))
            logger.info("Loading Phonon model %s for '%s'.", model_name or ptts.DEFAULT_MODEL, lang)
            model = _phonon_models[(lang, model_name)] = ptts.TTS(model_name or None, lang=lang)

    def synthesize(text: str) -> tuple:
        with _phonon_lock:
            samples = model.synth(text, voice=None if voice == "default" else voice)
        return model.sample_rate, (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()

    return synthesize


# --- Qwen3-TTS (a server with an OpenAI-style /v1/audio/speech API, such as vLLM-Omni) -----------
def qwen3_available(settings: dict) -> bool:
    return bool(settings.get("base_url"))


def list_qwen3_voices(settings: dict) -> List[dict]:
    return _usable([{"id": f"qwen3/{language}/{speaker}", "name": f"Qwen3 ({language}): {speaker}",
                     "language": {"name": f"Qwen3: {language}"}, "local": False}
                    for language in settings.get("languages") or [] for speaker in settings.get("speakers") or []])


def qwen3_synthesizer(language: str, speaker: str, settings: dict):
    """Returns a function text -> (sample rate, PCM) that asks the configured Qwen3-TTS server."""
    if not qwen3_available(settings):
        raise ValueError("Qwen3-TTS is not configured (tts_settings.qwen3.base_url).")
    url = f"{str(settings['base_url']).rstrip('/')}/audio/speech"
    headers = {}
    if os.environ.get("QWEN3_TTS_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['QWEN3_TTS_API_KEY']}"

    def synthesize(text: str) -> tuple:
        payload = {"model": settings.get("model"), "input": text, "voice": speaker, "language": language,
                   "task_type": "CustomVoice", "response_format": "wav"}
        try:
            response = httpx.post(url, json=payload, headers=headers, timeout=float(settings.get("timeout") or 600))
        except httpx.RequestError as e:
            raise RuntimeError(f"The Qwen3-TTS server is not reachable: {e}") from e
        if response.is_error:
            raise RuntimeError(f"The Qwen3-TTS server answered with HTTP {response.status_code}: {response.text[:300]}")
        return read_wav(io.BytesIO(response.content))

    return synthesize
