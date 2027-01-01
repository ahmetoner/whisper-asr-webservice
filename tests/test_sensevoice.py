from unittest.mock import Mock

import numpy as np
import pytest

from app import service
from app.asr_models import sensevoice_engine
from app.config import CONFIG


@pytest.fixture
def engine(monkeypatch):
    instance = sensevoice_engine.SenseVoiceASR()
    instance.model = Mock()
    monkeypatch.setattr(service, "asr_model", instance)
    monkeypatch.setattr(CONFIG, "ASR_ENGINE", "sensevoice")
    return instance


def test_srt_uses_original_vad_offsets(client, engine, monkeypatch, pcm_bytes):
    spans = [{"start": 3200, "end": 12800}, {"start": 19200, "end": 25600}]
    vad = Mock(return_value=spans)
    monkeypatch.setattr(sensevoice_engine, "get_speech_timestamps", vad)
    engine.model.generate.side_effect = [
        [{"text": "<|zh|><|NEUTRAL|><|Speech|><|withitn|>你好。"}],
        [{"text": "<|zh|>世界。"}],
    ]
    response = client.post(
        "/asr?encode=false&output=srt&language=zh&vad_filter=true",
        files={"audio_file": ("tone.pcm", pcm_bytes * 2)},
    )
    assert response.status_code == 200
    assert "00:00:00,200 --> 00:00:00,800\n你好。" in response.text
    assert "00:00:01,200 --> 00:00:01,600\n世界。" in response.text
    assert engine.model.generate.call_args.kwargs["language"] == "zh"


def test_bounded_windows_and_detected_language(engine):
    engine.model.generate.side_effect = [[{"text": "<|en|>Hello"}], [{"text": "<|en|>world"}]]
    audio = np.ones(31 * 16000, dtype=np.float32)
    result = engine.transcribe(audio, "transcribe", None, None, False, False, {})
    assert result["language"] == "en"
    assert result["text"] == "Hello world"
    assert [(s["start"], s["end"]) for s in result["segments"]] == [(0, 30), (30, 31)]
    assert [len(c.kwargs["input"]) for c in engine.model.generate.call_args_list] == [480000, 16000]


def test_no_speech(engine):
    engine.model.generate.return_value = [{"text": "<|nospeech|><|NEUTRAL|><|BGM|><|woitn|>"}]
    audio = np.ones(16000, dtype=np.float32)
    assert not engine.transcribe(audio, "transcribe", None, None, False, False, {})["segments"]
    engine.model.generate.reset_mock()
    assert not engine.transcribe(audio * 0, "transcribe", None, None, False, False, {})["segments"]
    engine.model.generate.assert_not_called()


@pytest.mark.parametrize("params", ["task=translate", "language=de", "word_timestamps=true", "initial_prompt=test", "diarize=true"])
def test_unsupported_asr_options(client, engine, pcm_bytes, params):
    response = client.post(f"/asr?encode=false&{params}", files={"audio_file": ("tone.pcm", pcm_bytes)})
    assert response.status_code == 400
    engine.model.generate.assert_not_called()


def test_invalid_stream_rejected_before_headers(client, engine):
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "whisper-1", "stream": "true", "language": "de"},
        files={"file": ("tone.wav", b"unused")},
    )
    assert response.status_code == 400
    assert "SenseVoice" in response.json()["error"]["message"]
    engine.model.generate.assert_not_called()


def test_short_tail_is_not_sent_as_a_single_sample(engine):
    engine.model.generate.return_value = [{"text": "<|ja|>はい"}]
    audio = np.ones(30 * 16000 + 1, dtype=np.float32)
    result = engine.transcribe(audio, "transcribe", None, None, False, False, {})
    assert result["text"] == "はい"
    assert result["duration"] == len(audio) / 16000
    assert not engine.transcribe(audio[:1], "transcribe", None, None, False, False, {})["segments"]
    engine.model.generate.assert_called_once()


def test_model_ids_are_retrievable_without_exposing_a_local_path(client, engine, monkeypatch):
    monkeypatch.setattr(CONFIG, "MODEL_NAME", "/models/local")
    ids = [item["id"] for item in client.get("/v1/models").json()["data"]]
    assert ids == ["whisper-1", "sensevoice"]
    for name in ids:
        assert client.get(f"/v1/models/{name}").json()["id"] == name
