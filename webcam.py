"""Webcam training endpoints. Each browser receives its own in-memory model ID."""
from collections import OrderedDict
from threading import Lock
from uuid import uuid4

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from aisle import features
from models import compact, fit, quantize
from serve_types import Frame

router = APIRouter()
sessions = OrderedDict()
training_lock = Lock()


class Example(Frame):
    label: bool


class Training(BaseModel):
    examples: list[Example] = Field(min_length=20, max_length=400)
    teacher_share: float = Field(default=.7, ge=0, le=1)
    keep: int = Field(default=32, ge=1, le=64)


@router.post("/webcam/train")
def train(request: Training):
    counts = [sum(example.label == label for example in request.examples) for label in (False, True)]
    if min(counts) < 10:
        raise HTTPException(422, "Capture at least 10 examples of each class.")
    pixels = np.array([example.pixels for example in request.examples], dtype=np.uint8).reshape(-1, 32, 32)
    x = torch.tensor(np.stack([features(image) for image in pixels]), dtype=torch.float32) / 255
    y = torch.tensor([example.label for example in request.examples]).float()
    # Serialize training because the teaching helper fixes PyTorch's global random seed.
    with training_lock:
        teacher = fit((x, y), large=True)
        student = fit((x, y), teacher, request.teacher_share)
        indices, weights, bias = quantize(compact(student, (x, y), request.keep))
        key = uuid4().hex
        sessions[key] = teacher
        while len(sessions) > 8:
            sessions.popitem(last=False)
    return {"session": key, "indices": indices.tolist(), "weights": weights.tolist(),
            "bias": int(bias), "parameter_bytes": 2 * len(indices) + 4}


@router.post("/webcam/predict/{session}")
def classify(session: str, frame: Frame):
    with training_lock:
        teacher = sessions.get(session)
    if teacher is None:
        raise HTTPException(404, "Train again. This session expired or the server restarted.")
    image = np.array(frame.pixels, dtype=np.uint8).reshape(32, 32)
    x = torch.tensor(features(image), dtype=torch.float32) / 255
    with torch.inference_mode():
        present = teacher(x).item() >= 0
    return {"id": frame.id, "present": bool(present)}
