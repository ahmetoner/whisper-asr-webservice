import re
from itertools import chain

from fastapi import HTTPException
from faster_whisper.vad import VadOptions, get_speech_timestamps

from app.asr_models.asr_model import ASRModel
from app.config import CONFIG

LANGUAGES = {"zh", "yue", "en", "ja", "ko"}
TAG = re.compile(r"<\|([^|]+)\|>")
WINDOW_SECONDS = 30


class SenseVoiceASR(ASRModel):
    def _load_model(self):
        if CONFIG.SAMPLE_RATE != 16000:
            raise ValueError("SenseVoice requires SAMPLE_RATE=16000")
        try:
            from funasr import AutoModel
        except ModuleNotFoundError as exc:
            if exc.name != "funasr":
                raise
            raise RuntimeError("ASR_ENGINE=sensevoice requires FunASR. Start with uv run --with funasr whisper-asr-webservice") from exc

        return AutoModel(
            model=CONFIG.MODEL_NAME,
            device=CONFIG.DEVICE,
            ncpu=CONFIG.CPU_THREADS or 4,
            disable_update=True,
            disable_pbar=True,
            trust_remote_code=False,
        )

    def validate_request(self, task, language, prompt, word_timestamps, options):
        if language and language not in LANGUAGES:
            raise HTTPException(400, "SenseVoice supports zh, yue, en, ja and ko. Omit language for automatic detection.")
        speakers = options.get("diarize") or options.get("min_speakers") or options.get("max_speakers")
        if task == "translate" or prompt or word_timestamps or speakers or options.get("temperature"):
            raise HTTPException(400, "SenseVoice supports transcription without prompts, word timestamps, diarization or sampling.")

    def _detect_language(self, audio, vad_filter=False):
        raise HTTPException(400, "SenseVoice has no language confidence score. Transcribe without a language instead.")

    def _segments(self, audio, language, vad_filter, options):
        # Preserve source offsets even when VAD removes long stretches of silence.
        if vad_filter:
            params = {**self._vad_parameters(), **(options.get("vad") or {})}
            spans = get_speech_timestamps(audio, VadOptions(max_speech_duration_s=WINDOW_SECONDS, **params))
        else:
            spans = [{"start": 0, "end": len(audio)}]

        rate = CONFIG.SAMPLE_RATE
        limit = WINDOW_SECONDS * rate
        for span in spans:
            for start in range(span["start"], span["end"], limit):
                end = min(start + limit, span["end"])
                clip = audio[start:end]
                # A tiny remainder at a window boundary may not even contain a 25 ms feature frame.
                if len(clip) < rate // 40 or not clip.any():
                    continue
                result = self.model.generate(input=clip, language=language or "auto", use_itn=True)
                if not result:
                    continue
                raw = result[0]["text"]
                tags = TAG.findall(raw)
                text = TAG.sub("", raw).strip()
                if text and "nospeech" not in tags:
                    detected = next((tag for tag in tags if tag in LANGUAGES), "und")
                    yield detected, {"start": start / rate, "end": end / rate, "text": text}

    def _transcribe(self, audio, task, language, initial_prompt, vad_filter, word_timestamps, options):
        # Peek only at the first speech segment so SSE can send it immediately.
        segments = self._segments(audio, language, vad_filter, options or {})
        detected, first = next(segments, ("und", None))
        return {
            "language": language or detected,
            "segments": chain([first], (segment for _, segment in segments)) if first else [],
        }
