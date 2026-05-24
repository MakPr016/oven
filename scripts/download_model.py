from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "OpenVINO/gemma-4-E4B-it-int4-ov"
LOCAL_DIR = Path("./models/gemma-4-E4B-it-int4-ov")

LOCAL_DIR.parent.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=MODEL_ID,
    local_dir=str(LOCAL_DIR),
    local_dir_use_symlinks=False,
)

print(f"Downloaded to: {LOCAL_DIR.resolve()}")