from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import List
from PIL import Image
import io

from ..predict import Classifier
from ..datasets import cifar100_labels

app = FastAPI(title="Scalable Image Classification API")

class PredictResponseItem(BaseModel):
    label: str
    prob: float

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/labels")
def labels():
    return {"num_classes": len(cifar100_labels()), "labels": cifar100_labels()}

@app.post("/predict", response_model=List[PredictResponseItem])
async def predict(file: UploadFile = File(...), top_k: int = 5):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    preds = Classifier.instance().predict(img, top_k=top_k)
    return preds

@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...), top_k: int = 5):
    clf = Classifier.instance()
    results = []
    for f in files:
        raw = await f.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        preds = clf.predict(img, top_k=top_k)
        results.append({"filename": f.filename, "preds": preds})
    return {"results": results}