# -*- coding: utf-8 -*-
"""Озвучка: edge-tts (нейро, онлайн+кэш), Silero (нейро, офлайн), SAPI (офлайн)."""
import asyncio
import hashlib
import os
import threading
import time
import traceback

import numpy as np
import sounddevice as sd

try:
    import edge_tts
except Exception:
    edge_tts = None
try:
    import av
except Exception:
    av = None
try:
    import pyttsx3
except Exception:
    pyttsx3 = None

EDGE_VOICES = {
    "male": ["ru-RU-DmitryNeural", "en-US-AndrewMultilingualNeural",
             "en-US-BrianMultilingualNeural"],
    "female": ["ru-RU-SvetlanaNeural", "en-US-AvaMultilingualNeural",
               "en-US-EmmaMultilingualNeural"],
}
SILERO_SPEAKERS = {"male": "aidar", "female": "baya"}
SILERO_SR = 24000

_silero_model = None
_silero_lock = threading.Lock()
_silero_broken = False
_sapi_engine = None
_sapi_lock = threading.Lock()
_edge_broken = False
_voice_fail = set()
_voice_good = {}

def _rate_str(settings):
    rate = int(settings.get("rate", 165))
    return f"{int(round((rate - 165) / 165 * 100)):+d}%"


def _cache_path(base, voice, rate_str, text):
    key = hashlib.md5(f"{voice}|{rate_str}|{text}".encode("utf-8")).hexdigest()
    return os.path.join(base, "tts_cache", key + ".mp3")


def _try_download(text, voice, rs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"

    async def gen():
        await edge_tts.Communicate(text, voice, rate=rs).save(tmp)
    try:
        asyncio.run(gen())
        if not os.path.exists(tmp) or os.path.getsize(tmp) < 1000:
            raise RuntimeError("edge-tts вернул пустой аудиофайл")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass


def _download_edge(text, voices, rs, base):
    """Рабочий голос запоминается, сбойные не retry-ятся на каждой фразе."""
    key = tuple(voices)
    good = _voice_good.get(key)
    order = ([good] if good else []) + \
            [v for v in voices if v != good and v not in _voice_fail]
    if not order:
        _voice_fail.clear()
        order = list(voices)
    last = None
    for voice in order:
        path = _cache_path(base, voice, rs, text)
        if os.path.exists(path) and os.path.getsize(path) >= 1000:
            _voice_good[key] = voice
            return path
        if os.path.exists(path):
            os.remove(path)
        try:
            _try_download(text, voice, rs, path)
            _voice_good[key] = voice
            _voice_fail.discard(voice)
            return path
        except Exception as ex:
            last = ex
            _voice_fail.add(voice)
            print(f"[tts] голос {voice} молчит, пробую следующий")
            time.sleep(0.3)
    raise last or RuntimeError("edge-tts недоступен")


def _play_mp3(path):
    if av is None:
        raise RuntimeError("Библиотека av не установлена — нечем проиграть mp3.")
    container = av.open(path)
    chunks, sr = [], None
    for frame in container.decode(audio=0):
        sr = frame.sample_rate
        arr = frame.to_ndarray()
        if arr.ndim == 2:
            arr = arr.T
        chunks.append(arr.astype(np.float32))
    container.close()
    if not chunks:
        raise RuntimeError("Пустой аудиофайл кэша.")
    data = np.concatenate(chunks, axis=0)
    if data.ndim == 1:
        data = data[:, None]
    sd.play(data, samplerate=sr)
    sd.wait()


def _speak_edge(text, settings, base):
    global _edge_broken
    if _edge_broken:
        raise RuntimeError("edge-tts недоступен в этом запуске")
    voices = EDGE_VOICES[settings.get("gender", "male")]
    rs = _rate_str(settings)
    try:
        path = _download_edge(text, voices, rs, base)
    except Exception:
        _edge_broken = True
        raise
    try:
        _play_mp3(path)
    except Exception:
        try:
            os.remove(path)
        except Exception:
            pass
        raise


def _get_silero():
    global _silero_model, _silero_broken
    if _silero_broken:
        raise RuntimeError("Silero недоступен в этом запуске (см. лог)")
    with _silero_lock:
        if _silero_model is None:
            try:
                import torch
                import omegaconf
                torch.set_num_threads(4)
                model, _ = torch.hub.load("snakers4/silero-models", "silero_tts",
                                          language="ru", speaker="v3_1_ru", trust_repo=True)
                _silero_model = model
            except Exception:
                _silero_broken = True
                raise
    return _silero_model


def _speak_silero(text, settings):
    model = _get_silero()
    speaker = SILERO_SPEAKERS[settings.get("gender", "male")]
    audio = model.apply_tts(text=text, speaker=speaker, sample_rate=SILERO_SR,
                            put_accent=True, put_yo=True)
    sd.play(audio.numpy(), samplerate=SILERO_SR)
    sd.wait()


def _speak_sapi(text, settings):
    global _sapi_engine
    with _sapi_lock:
        if _sapi_engine is None:
            _sapi_engine = pyttsx3.init()
        eng = _sapi_engine
        vid = settings.get("voice_id")
        if vid:
            eng.setProperty("voice", vid)
        eng.setProperty("rate", int(settings.get("rate", 165)))
        eng.setProperty("volume", 1.0)
        eng.say(text)
        eng.runAndWait()


def speak(text, settings, base, status=None):
    chosen = settings.get("engine", "edge")
    order = [chosen] + [e for e in ("silero", "sapi") if e != chosen]
    last = None
    for e in order:
        if e == "edge" and _edge_broken:
            continue
        if e == "silero" and _silero_broken:
            continue
        try:
            if e == "edge":
                if edge_tts is None:
                    raise RuntimeError("edge-tts не установлен")
                _speak_edge(text, settings, base)
            elif e == "silero":
                _speak_silero(text, settings)
            else:
                if pyttsx3 is None:
                    raise RuntimeError("pyttsx3 не установлен")
                _speak_sapi(text, settings)
            if status and e != chosen:
                status(f"Озвучка: запасной движок ({e}).")
            return e
        except Exception as ex:
            last = ex
            print(f"[tts] движок {e} не сработал: {type(ex).__name__}: {ex}")
    raise last or RuntimeError("Нет доступного движка озвучки.")


def precache(scenarios, settings, base, progress=None):
    if edge_tts is None or _edge_broken:
        return
    voices = EDGE_VOICES[settings.get("gender", "male")]
    rs = _rate_str(settings)
    texts = list(dict.fromkeys(line["text"] for s in scenarios for line in s["dialogue"]))
    done = 0
    for t in texts:
        try:
            _download_edge(t, voices, rs, base)
        except Exception as ex:
            print(f"[tts] precache остановлен: {type(ex).__name__}: {ex}")
            return
        done += 1
        if progress:
            progress(done, len(texts))
        time.sleep(0.4)  # пауза против троттлинга сервиса