## Speech Project API

FastAPI service for speech-to-text using faster-whisper (OpenAI Whisper inference). Provides:

- POST `/api/v1/speech/stt`: returns transcription as JSON
- POST `/api/v1/speech/stt/download`: returns a downloadable `.txt` file of the transcription

### Requirements

- Python 3.13+
- Windows, macOS, or Linux
- Optional NVIDIA GPU (CUDA 12.8). The app tries GPU first and falls back to CPU automatically.

Model notes:
- Uses `large-v3` from faster-whisper (downloads on first run; several GB). Ensure adequate disk space.
- Allowed audio: `.wav`, `.mp3`
- Max upload size: 50 MB

### Setup

Option A: pip + venv (recommended)

1) Create and activate a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

Option B: uv (if you use `uv`)
```bash
uv run python -V
uv sync
```

### Run the server

```bash
python server.py
# or
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Server starts at `http://localhost:8000`.

### API

Base path: `http://localhost:8000/api/v1`

#### 1) POST `/speech/stt`
Returns JSON with the transcribed text.

Request (multipart/form-data):
- `audio_file`: the audio file (`.wav` or `.mp3`)

Response JSON:
```json
{
  "success": true,
  "text": "your transcription here"
}
```

Example (curl):
```bash
curl -X POST "http://localhost:8000/api/v1/speech/stt" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "audio_file=@/path/to/audio.wav"
```

#### 2) POST `/speech/stt/download`
Returns a `.txt` file containing the transcription. The file is created in a temporary location and is deleted automatically after it’s sent.

Request (multipart/form-data):
- `audio_file`: the audio file (`.wav` or `.mp3`)

Response:
- `Content-Type: text/plain`
- `Content-Disposition: attachment; filename="<original>_transcription.txt"`

Example (curl, saves to `transcription.txt`):
```bash
curl -X POST "http://localhost:8000/api/v1/speech/stt/download" \
  -H "accept: */*" \
  -H "Content-Type: multipart/form-data" \
  -F "audio_file=@/path/to/audio.wav" \
  -o transcription.txt
```

### Notes and tips

- The model is initialized at application startup. First request may take longer due to model download.
- If CUDA is available, inference runs on GPU (`float16`); otherwise it falls back to CPU (`int8`).
- The current API fixes `language="id"` (Indonesian) when transcribing. Adapt in `model/speech_stt.py` if you need automatic language detection or another language.
- CORS is open for all origins by default in `server.py`.

### Troubleshooting

- Torch install issues on Windows: ensure you’re using the wheels in `requirements.txt`. If you have a CPU-only environment and prefer CPU wheels, you can pin CPU-only builds of `torch`/`torchaudio`.
- Out-of-memory on GPU: switch to CPU by forcing CPU in `model/speech_stt.py` or reduce model size (e.g., `medium`, `small`).


