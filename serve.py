"""Start with python serve.py. Use --lan to let a phone on this network connect."""
import argparse
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from aisle import SIZE, dataset, features
from models import fit, load_model, predict, samples

app = FastAPI(title="Warehouse camera lab")
teacher = fit(samples(10, 240), large=True)
examples, labels = dataset(99, 12)
Pixel = Annotated[int, Field(strict=True, ge=0, le=255)]


class Frame(BaseModel):
    id: int
    pixels: list[Pixel] = Field(min_length=SIZE**2, max_length=SIZE**2)


@app.get("/")
def demo():
    return FileResponse(Path(__file__).with_name("demo.html"))


@app.get("/examples")
def scenes():
    return [{"id": i, "pixels": frame.ravel().tolist(), "truth": bool(labels[i])}
            for i, frame in enumerate(examples)]


@app.get("/model")
def edge_parameters():
    indices, weights, bias = load_model()
    return {"indices": indices.tolist(), "weights": weights.tolist(), "bias": bias}


@app.post("/classify")
def classify(frame: Frame, model: Literal["teacher", "edge"] = "edge"):
    image = np.array(frame.pixels, dtype=np.uint8).reshape(SIZE, SIZE)
    if model == "teacher":
        x = torch.tensor(features(image), dtype=torch.float32) / 255
        with torch.inference_mode():
            blocked = teacher(x).item() >= 0
    else:
        blocked = predict(image, *load_model())
    return {"id": frame.id, "blocked": bool(blocked), "model": model}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lan", action="store_true")
    args = parser.parse_args()
    uvicorn.run(app, host="0.0.0.0" if args.lan else "127.0.0.1", port=8765)
