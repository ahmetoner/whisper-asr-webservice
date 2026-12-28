import logging
from types import SimpleNamespace

import numpy as np
import pytest

from app.asr_models import asr_model
from app.asr_models import mbain_whisperx_engine as wx
from app.config import CONFIG
from tests.conftest import FakeASRModel

AUDIO = np.zeros(16000, dtype=np.float32)


def test_release_model_is_idempotent():
    model = FakeASRModel()
    model.load_model()
    model.release_model()
    model.release_model()
    assert model.model is None


def test_release_model_trims_malloc_after_garbage_collection(monkeypatch):
    model = FakeASRModel()
    model.load_model()
    calls = []
    libc = SimpleNamespace(malloc_trim=lambda pad: calls.append(("malloc_trim", pad)))
    monkeypatch.setattr(asr_model, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(asr_model, "ctypes", SimpleNamespace(CDLL=lambda name: libc))
    monkeypatch.setattr(asr_model, "gc", SimpleNamespace(collect=lambda: calls.append(("gc", model.model))))
    model.release_model()
    model.release_model()
    assert calls == [("gc", None), ("malloc_trim", 0)]


def _missing_libc(name):
    raise OSError(f"{name}: cannot open shared object file")


@pytest.mark.parametrize("cdll", [_missing_libc, lambda name: SimpleNamespace()])
def test_trim_malloc_ignores_non_glibc_platforms(monkeypatch, cdll):
    loaded = []

    def load(name):
        loaded.append(name)
        return cdll(name)

    monkeypatch.setattr(asr_model, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(asr_model, "ctypes", SimpleNamespace(CDLL=load))
    model = FakeASRModel()
    model.load_model()
    model.release_model()
    assert loaded == ["libc.so.6"]
    assert model.model is None


def test_trim_malloc_is_skipped_outside_linux(monkeypatch):
    loaded = []
    monkeypatch.setattr(asr_model, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(asr_model, "ctypes", SimpleNamespace(CDLL=lambda name: loaded.append(name)))
    asr_model._trim_malloc()
    assert loaded == []


def test_whisperx_reloads_after_idle_release(monkeypatch):
    monkeypatch.setattr(wx.whisperx, "load_model", lambda *args, **kwargs: "pipeline")
    monkeypatch.setattr(wx.CONFIG, "HF_TOKEN", "")
    model = wx.WhisperXASR()
    model.load_model()
    model.release_model()
    assert model.model is None
    model.load_model()
    assert model.model == {"whisperx": "pipeline", "diarize_model": None, "align_model": {}}


def test_whisperx_applies_initial_prompt_for_one_request(monkeypatch):
    from dataclasses import dataclass

    @dataclass
    class Options:
        initial_prompt: str = None

    class Pipeline:
        options = Options()

        def transcribe(self, audio, **kwargs):
            self.seen_prompt = self.options.initial_prompt
            return {"language": "en", "segments": []}

    pipeline = Pipeline()
    monkeypatch.setattr(wx.whisperx, "load_align_model", lambda **kwargs: (None, None))
    monkeypatch.setattr(wx.whisperx, "align", lambda *args, **kwargs: {"segments": []})
    model = wx.WhisperXASR()
    model.model = {"whisperx": pipeline, "diarize_model": None, "align_model": {}}
    model.transcribe(AUDIO, "transcribe", None, "Kennedy", None, None, {})
    assert pipeline.seen_prompt == "Kennedy"
    assert pipeline.options.initial_prompt is None


def test_whisperx_passes_speaker_limits_by_keyword(monkeypatch):
    class Pipeline:
        options = None

        def transcribe(self, audio, **kwargs):
            return {"language": "en", "segments": []}

    calls = []
    monkeypatch.setattr(wx.whisperx, "load_align_model", lambda **kwargs: (None, None))
    monkeypatch.setattr(wx.whisperx, "align", lambda *args, **kwargs: {"segments": []})
    monkeypatch.setattr(wx.whisperx, "assign_word_speakers", lambda diarization, result: result)
    model = wx.WhisperXASR()
    model.model = {
        "whisperx": Pipeline(),
        "diarize_model": lambda audio, **kwargs: calls.append(kwargs),
        "align_model": {},
    }
    options = {"diarize": True, "min_speakers": 2, "max_speakers": 4}
    model.transcribe(AUDIO, "transcribe", None, None, None, None, options)
    assert calls == [{"min_speakers": 2, "max_speakers": 4}]


def test_load_model_logs_start_and_finish(caplog):
    caplog.set_level(logging.INFO, logger="app")
    FakeASRModel().load_model()
    assert "Loading the" in caplog.text
    assert "Model loaded in" in caplog.text


def test_requests_reload_the_model_after_it_was_released():
    model = FakeASRModel()
    model.load_model()
    model.release_model()
    assert model.transcribe(AUDIO, "transcribe", None, None, None, None, {})["text"] == "hello world"
    assert model.model == "loaded"
    model.release_model()
    assert model.language_detection(None) == ("en", 0.99)
    assert model.model == "loaded"


def test_engines_do_not_share_state():
    first, second = FakeASRModel(), FakeASRModel()
    first.load_model()
    assert second.model is None
    assert first.model_lock is not second.model_lock


def test_model_is_unloaded_after_each_request_when_configured(monkeypatch):
    monkeypatch.setattr(CONFIG, "MODEL_UNLOAD_AFTER_REQUEST", True)
    model = FakeASRModel()
    assert model.transcribe(AUDIO, "transcribe", None, None, None, None, {})["text"] == "hello world"
    assert model.model is None
    assert model.language_detection(None) == ("en", 0.99)
    assert model.model is None


def test_faster_whisper_language_detection_uses_vad_settings(monkeypatch):
    from app.asr_models import faster_whisper_engine as fw

    seen = {}

    class Model:
        def detect_language(self, audio, vad_filter, vad_parameters):
            seen.update(vad_filter=vad_filter, vad_parameters=vad_parameters)
            return "en", 0.9, []

    monkeypatch.setattr(CONFIG, "VAD_THRESHOLD", 0.6)
    engine = fw.FasterWhisperASR()
    engine.model = Model()
    assert engine._detect_language(AUDIO, True) == ("en", 0.9)
    assert seen["vad_filter"] is True
    assert isinstance(seen["vad_parameters"], fw.VadOptions) and seen["vad_parameters"].threshold == 0.6


def test_cpu_threads_setting(monkeypatch):
    from app.asr_models import faster_whisper_engine as fw

    captured = {}
    monkeypatch.setattr(fw, "WhisperModel", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(CONFIG, "CPU_THREADS", 12)
    fw.FasterWhisperASR()._load_model()
    assert captured["cpu_threads"] == 12


def test_condition_on_previous_text_setting(monkeypatch):
    from app.asr_models import faster_whisper_engine as fw

    class Info:
        language, language_probability = "en", 0.9

    captured = {}

    class Model:
        def transcribe(self, audio, **kwargs):
            captured.update(kwargs)
            return iter([]), Info()

    monkeypatch.setattr(CONFIG, "CONDITION_ON_PREVIOUS_TEXT", False)
    engine = fw.FasterWhisperASR()
    engine.model = Model()
    engine.transcribe(AUDIO, "transcribe", None, None, None, None, {})
    assert captured["condition_on_previous_text"] is False


def test_models_are_always_loaded_in_the_same_long_lived_thread():
    import threading

    threads = []

    class Model(FakeASRModel):
        def _load_model(self):
            threads.append(threading.current_thread())
            return "loaded"

    model = Model()
    model.load_model()
    model.release_model()
    reload = threading.Thread(target=model.load_model)
    reload.start()
    reload.join()
    assert threads[0] is threads[1] and threads[0].is_alive()
