import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.signal_utils import prepare_signal, preview

HERE = Path(__file__).parent
BUNDLE = HERE / "bundle"
MAX_BYTES = 50 * 1024 * 1024

meta = json.loads((BUNDLE / "metadata.json").read_text(encoding="utf-8"))
session = ort.InferenceSession(str(BUNDLE / "model.onnx"), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

app = FastAPI(title="Диагностика экстрасистолии по ЭКГ")


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": meta["winner"], "variant": meta["variant"]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Файл больше 50 МБ.")
    try:
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        x = prepare_signal(arr, meta["n_leads"])
    except ValueError as error:
        raise HTTPException(400, str(error))
    except Exception:
        raise HTTPException(400, "Не удалось прочитать файл. Нужен .npy с записью ЭКГ.")
    logit = float(session.run(None, {input_name: x[None]})[0].reshape(-1)[0])
    probability = 1.0 / (1.0 + np.exp(-logit))
    threshold = meta["threshold"]
    return {
        "probability": round(float(probability), 4),
        "threshold": threshold,
        "extrasystole": bool(probability >= threshold),
        "leads": int(x.shape[0]),
        "samples": int(x.shape[1]),
        "preview": preview(x),
    }
