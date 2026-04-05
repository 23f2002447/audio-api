from fastapi import FastAPI
from pydantic import BaseModel
import base64
import numpy as np
import librosa
import tempfile

app = FastAPI()

class AudioRequest(BaseModel):
    audio_id: str
    audio_base64: str

def compute_stats(arr):
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "variance": float(np.var(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "range": float(np.max(arr) - np.min(arr))
    }

@app.post("/")
async def analyze(req: AudioRequest):
    # Decode base64
    audio_bytes = base64.b64decode(req.audio_base64)

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
        f.write(audio_bytes)
        temp_path = f.name

    # Load audio
    y, sr = librosa.load(temp_path, sr=None)

    stats = compute_stats(y)

    return {
        "rows": len(y),
        "columns": ["amplitude"],
        "mean": {"amplitude": stats["mean"]},
        "std": {"amplitude": stats["std"]},
        "variance": {"amplitude": stats["variance"]},
        "min": {"amplitude": stats["min"]},
        "max": {"amplitude": stats["max"]},
        "median": {"amplitude": stats["median"]},
        "mode": {"amplitude": float(np.bincount((y*1000).astype(int)).argmax())},
        "range": {"amplitude": stats["range"]},
        "allowed_values": {},
        "value_range": {"amplitude": [stats["min"], stats["max"]]},
        "correlation": []
    }
