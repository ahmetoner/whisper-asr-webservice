# Development

## Requirements

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/)
- For GPU support, an NVIDIA driver that supports CUDA 12.8 or newer

## Request Flow

![Request flow](assets/images/request-flow.svg)

The diagram source is [`request-flow.excalidraw`](assets/images/request-flow.excalidraw), which can be opened and
edited at [excalidraw.com](https://excalidraw.com).

## Project Structure

| Path                                 | Responsibility                                                       |
|--------------------------------------|----------------------------------------------------------------------|
| `app/webservice.py`                  | FastAPI application, endpoints, API key check and CLI entry point    |
| `app/config.py`                      | Reads the environment variables                                      |
| `app/utils.py`                       | Audio decoding with PyAV and the output format writers               |
| `app/factory/asr_model_factory.py`   | Creates the engine selected by `ASR_ENGINE`                          |
| `app/asr_models/asr_model.py`        | Engine base class: model lock, lazy loading and idle unloading       |
| `app/asr_models/*_engine.py`         | `openai_whisper`, `faster_whisper` and `whisperx` implementations    |
| `tests/`                             | API and audio decoding tests                                         |

## Install

```shell
uv sync                                # CPU build of PyTorch
uv sync --no-group cpu --group cuda    # PyTorch for CUDA 12.8 (CUDA 12.9 on ARM64)
```

`uv run` installs the default CPU build again before running a command, so after installing the CUDA build run
commands with `uv run --no-sync`, or set `UV_NO_SYNC=1`.

## Run

```shell
uv run whisper-asr-webservice --host 0.0.0.0 --port 9000
```

Configure the service with the [environment variables](environmental-variables.md), for example
`ASR_ENGINE=faster_whisper ASR_MODEL=tiny uv run whisper-asr-webservice`.

### Optional SenseVoice backend (CPU)

Use the source checkout and the default CPU environment above. This command adds FunASR for this invocation
without changing the project lockfile or the standard Docker images:

```shell
ASR_ENGINE=sensevoice ASR_DEVICE=cpu ASR_VAD_FILTER=true \
  uv run --locked --with funasr whisper-asr-webservice --host 127.0.0.1 --port 9000
```

The first start downloads [SenseVoice Small](https://github.com/QwenAudio/SenseVoice) through ModelScope.
For an existing snapshot set `ASR_MODEL` to its local directory. Send a recording from another terminal:

```shell
curl -f 'http://127.0.0.1:9000/asr?output=srt' -F audio_file=@speech.wav
curl -f http://127.0.0.1:9000/v1/audio/transcriptions -F model=sensevoice -F file=@speech.wav
```

Omit the language for automatic detection or pass `zh`, `yue`, `en`, `ja` or `ko`. Keep `SAMPLE_RATE=16000`.
Subtitles use the original speech intervals from faster-whisper's VAD, not word alignments. With VAD off,
audio is split into consecutive 30-second windows which can cut through speech. The transcript omits event
and emotion tags. Streaming sends text as each segment finishes.

This engine transcribes only. Translation, prompts, word timestamps, speaker diarization, nonzero temperature
and the separate language-confidence endpoint are unsupported.

## Test and Lint

```shell
uv run pytest
uv run ruff check app tests
```

The tests replace the ASR engine with a stub, so they run without downloading models.

## Build Docker Images

=== "CPU"

    ```shell
    docker build -t whisper-asr-webservice .
    docker run -d -p 9000:9000 whisper-asr-webservice
    ```

=== "GPU"

    ```shell
    docker build -f Dockerfile.gpu -t whisper-asr-webservice-gpu .
    docker run -d --gpus all -p 9000:9000 whisper-asr-webservice-gpu
    ```

=== "Docker Compose"

    ```shell
    docker compose up --build                            # CPU
    docker compose -f docker-compose.gpu.yml up --build  # GPU
    ```

    The Compose files mount `./app` into the container, so code changes take effect after a restart without a rebuild.

## Documentation

```shell
uv run mkdocs serve
```

The site is served at <http://localhost:8000> and reloads on changes.

## Releases

Pushing a version tag publishes the Docker images, creates a GitHub release and deploys this documentation.
Pushing to the `debug` branch publishes the `debug` and `debug-gpu` images for testing.

Each architecture is built on a native GitHub runner and scanned with Trivy before the multi-platform tags are
published, so a failed scan never updates a published tag. The per-architecture images stay available as
`<tag>-amd64`, `<tag>-arm64`, `<tag>-gpu-amd64` and `<tag>-gpu-arm64`. Builds of the `debug` branch reuse the layer cache stored in the
`buildcache-*` tags; version tags are always built from scratch.
