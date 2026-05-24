# Gemma 4 + OpenVINO + Intel NPU MVP

This starter project gives you a clean Python-first MVP scaffold for a local inference server using OpenVINO GenAI with device selection across `NPU`, `GPU`, `CPU`, and `AUTO`.

## Create venv

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / WSL / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

OpenVINO recommends using a virtual environment for installation, and the GenAI package is installable from PyPI as `openvino-genai`. You can verify device visibility with `python -c "from openvino import Core; print(Core().available_devices)"`.

## Run

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Health check

```bash
curl http://127.0.0.1:8000/health
```

## List models

```bash
curl http://127.0.0.1:8000/v1/models
```

## Chat completion

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-4-local",
    "messages": [
      {"role": "user", "content": "Hello from Gemma 4"}
    ],
    "device": "AUTO",
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

## Suggested next steps

1. Point `DEFAULT_MODEL_PATH` in `.env` to your exported OpenVINO Gemma 4 model directory.
2. Validate `NPU`, `GPU`, and `CPU` appear in `/health`.
3. Start with non-streaming responses.
4. Add SSE streaming only after basic generation is stable.
