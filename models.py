"""Small CPU models for the aisle lab. Every variant sees the same 64 inputs."""
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from aisle import MODEL_FILE, OUTPUT, dataset, features

torch.set_num_threads(1)


def samples(seed, count):
    frames, labels = dataset(seed, count)
    pixels = np.stack([features(frame) for frame in frames])
    return torch.tensor(pixels, dtype=torch.float32) / 255, torch.tensor(labels).float()


def fit(data, teacher=None, teacher_share=0., large=False):
    """Hold initialization fixed when comparing two training targets."""
    torch.manual_seed(7)
    x, y = data
    model = (nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
             if large else nn.Linear(64, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=.025 if large else .10)
    if teacher is not None:
        with torch.no_grad():
            soft = teacher(x).flatten().sigmoid()
            y = (1 - teacher_share) * y + teacher_share * soft
    for _ in range(250):
        loss = F.binary_cross_entropy_with_logits(model(x).flatten(), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def prune(student, keep):
    """Keep the strongest input connections. Refit the bias on the training mean separately."""
    if not 1 <= keep <= 64:
        raise ValueError("Choose 1 to 64 features.")
    weights = student.weight.detach().flatten()
    indices = weights.abs().topk(keep).indices
    return indices, weights[indices], student.bias.detach().item()


def compact(student, train, keep):
    indices, weights, bias = prune(student, keep)
    x, _ = train
    with torch.no_grad():
        # Compensate for the average contribution of the discarded features.
        correction = (student(x).flatten() - (x[:, indices] @ weights + bias)).mean()
    return indices, weights, bias + correction.item()


def quantize(model):
    indices, weights, bias = model
    scale = max(weights.abs().max().item(), 1e-8) / 127
    codes = (weights / scale).round().clamp(-127, 127).to(torch.int8)
    # Inputs are bytes, so each product represents scale / 255 logit units.
    return indices.byte().numpy(), codes.numpy(), np.int32(round(bias * 255 / scale))


def save(model):
    OUTPUT.mkdir(exist_ok=True)
    temporary = MODEL_FILE.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, indices=model[0], weights=model[1], bias=model[2])
    temporary.replace(MODEL_FILE)


def load_model():
    with np.load(MODEL_FILE) as stored:
        return stored["indices"], stored["weights"], int(stored["bias"])


def predict(frame, indices, weights, bias):
    selected = features(frame)[indices].astype(np.int32)
    return int(selected @ weights) + int(bias) >= 0


@torch.inference_mode()
def evaluate(name, model, test):
    x, y = test
    if isinstance(model, nn.Module):
        size = sum(t.numel() * t.element_size() for t in model.parameters())
        def scores(batch):
            return model(batch).flatten()
    elif isinstance(model[1], torch.Tensor):
        indices, weights, bias = model
        size = indices.numel() + 4 * (weights.numel() + 1)
        def scores(batch):
            return batch[:, indices] @ weights + bias
    else:
        indices, weights, bias = model
        size = len(indices) + len(weights) + 4
        def scores(batch):
            pixels = np.rint(batch.numpy()[:, indices] * 255).astype(np.int32)
            return torch.from_numpy(pixels @ weights + int(bias))
    decisions = scores(x) >= 0
    elapsed = []
    for i in range(110):
        start = perf_counter_ns()
        scores(x[:1])
        if i >= 10:
            elapsed.append((perf_counter_ns() - start) / 1000)
    missed = int((~decisions & y.bool()).sum())
    false_stops = int((decisions & ~y.bool()).sum())
    print(f"{name:15} {size:5} B   {(decisions == y).float().mean():6.1%}   "
          f"{missed} misses   {false_stops} false stops   median {np.median(elapsed):.1f} µs")


def benchmark(share=.7, keep=32):
    train = samples(10, 240)
    test = samples(99, 120)
    teacher = fit(train, large=True)
    baseline = fit(train)
    student = fit(train, teacher, share)
    sparse = compact(student, train, keep)
    edge = quantize(sparse)
    for name, model in zip(["Teacher", "Labels only", "Distilled", "Pruned", "Int8"],
                           [teacher, baseline, student, sparse, edge]):
        evaluate(name, model, test)
    save(edge)


if __name__ == "__main__":
    benchmark()
