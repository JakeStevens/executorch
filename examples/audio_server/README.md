# ExecuTorch Audio Server

OpenAI-compatible TTS HTTP server backed by a C++ JSONL `audio_worker` (Phonon `.ptn` or `.pte` in v1).

## Architecture

![ExecuTorch Audio Server Architecture](docs/architecture.png)

Source: [`docs/architecture.mmd`](docs/architecture.mmd) (`mmdc -i docs/architecture.mmd -o docs/architecture.png -b white -w 1600 -s 2`).

## Build

```sh
# CMake
cmake -S . -B cmake-out -G Ninja -DEXECUTORCH_BUILD_NATIVE=ON \
  -DEXECUTORCH_BUILD_NATIVE_GGML=ON -DEXECUTORCH_BUILD_NATIVE_TTS_RUNNER=ON
cmake --build cmake-out --target audio_worker

# CMake with .pte model support (XNNPACK) and the et_audio runner.
# The extra flags are required by the preset checks for this combination.
cmake -S . -B cmake-out -G Ninja -DEXECUTORCH_BUILD_NATIVE=ON \
  -DEXECUTORCH_BUILD_NATIVE_GGML=ON -DEXECUTORCH_BUILD_NATIVE_TTS_RUNNER=ON \
  -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
  -DEXECUTORCH_BUILD_EXTENSION_TENSOR=ON -DEXECUTORCH_BUILD_KERNELS_LLM=ON \
  -DEXECUTORCH_BUILD_KERNELS_OPTIMIZED=ON -DEXECUTORCH_BUILD_CPUINFO=ON \
  -DEXECUTORCH_BUILD_PTHREADPOOL=ON
cmake --build cmake-out --target audio_worker et_audio

# Buck
buck2 build //executorch/examples/audio_server/cpp:audio_worker
```

## Run

```sh
python -m executorch.examples.audio_server.python.server \
  --worker-bin cmake-out/backends/native/examples/audio_server/audio_worker \
  --model-dir exports/phonon --model-id phonon

# Buffered WAV (default)
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"phonon","input":"Hello.","voice":"default"}' -o hello.wav

# Streaming raw s16le PCM
curl -s http://127.0.0.1:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"phonon","input":"Hello.","voice":"default","response_format":"pcm"}' -o hello.pcm
```

## Supported v1 Endpoints & Fields

- `GET /health`, `GET /v1/models`, `POST /v1/audio/speech`
- Fields: `model`, `input`, `voice` (`default`, or OpenAI aliases with `--allow-openai-voice-aliases`), `response_format` (`wav` | `pcm`), `stream_format` (`audio`), `speed` (`1.0`), `temperature`, `seed`

## Future Steps

- Additional TTS models and multi-voice support
- Optional Python phonemizer frontend for phoneme-chunk models
- ASR endpoint (`POST /v1/audio/transcriptions`)
