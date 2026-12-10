import json
import os

import numpy as np
import torch

try:
    from model import MultiScale1DCNN
except ImportError:
    from src.model import MultiScale1DCNN

KERNELS = (3, 7, 15)
WINDOW = 64
CHANNELS = 5


def model_fn(model_dir):
    ckpt = torch.load(os.path.join(model_dir, "model.pth"), map_location="cpu", weights_only=True)
    m = MultiScale1DCNN(CHANNELS, len(ckpt["classes"]), KERNELS)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    m.meta = {
        "mean": np.asarray(ckpt["mean"], dtype=np.float32),
        "std": np.asarray(ckpt["std"], dtype=np.float32),
        "classes": list(ckpt["classes"]),
    }
    return m


def input_fn(request_body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    arr = np.asarray(json.loads(request_body)["sensor_window"], dtype=np.float32)
    if arr.shape == (WINDOW, CHANNELS):
        arr = arr.T
    if arr.shape != (CHANNELS, WINDOW):
        raise ValueError(f"sensor_window must be [{CHANNELS}, {WINDOW}], got {list(arr.shape)}")
    return arr


def predict_fn(data, model):
    meta = model.meta
    x = torch.from_numpy(((data - meta["mean"]) / meta["std"]).astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].numpy()
        imp = model.branch_importance(x)[0].numpy()
    idx = int(probs.argmax())
    scales = [f"k={k}" for k in KERNELS]
    return {
        "predicted_class": idx,
        "predicted_state": meta["classes"][idx],
        "confidence": float(probs[idx]),
        "probabilities": {c: float(p) for c, p in zip(meta["classes"], probs)},
        "triggered_scale": scales[int(imp.argmax())],
        "branch_importance": {s: float(v) for s, v in zip(scales, imp)},
    }


def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction)
