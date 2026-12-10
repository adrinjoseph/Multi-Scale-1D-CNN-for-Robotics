import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import CHANNELS, CLASSES, NORM_MEAN, NORM_STD, generate_dataset, load_dataset, save_dataset
from src.model import MultiScale1DCNN


def predict(model, X, device, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    ap.add_argument("--data-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    ap.add_argument("--n-per-class", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.model_dir, exist_ok=True)
    if not os.path.exists(os.path.join(a.data_dir, "telemetry.npz")):
        X, y = generate_dataset(a.n_per_class, a.seed)
        save_dataset(X, y, a.data_dir)
    else:
        X, y = load_dataset(a.data_dir)

    Xn = ((X - NORM_MEAN) / NORM_STD).astype(np.float32)
    Xtr, Xva, ytr, yva = train_test_split(Xn, y, test_size=0.2, stratify=y, random_state=a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MultiScale1DCNN(len(CHANNELS), len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=a.batch_size, shuffle=True)

    best_acc, best_state = -1.0, None
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
        sched.step()
        acc = accuracy_score(yva, predict(model, Xva, device))
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {ep:03d} loss {tot / len(ytr):.4f} val_acc {acc:.4f}")

    model.load_state_dict(best_state)
    pred = predict(model, Xva, device)
    labels = list(range(len(CLASSES)))
    f1 = f1_score(yva, pred, average=None, labels=labels)
    metrics = {
        "accuracy": float(accuracy_score(yva, pred)),
        "macro_f1": float(f1.mean()),
        "per_class_f1": {c: float(v) for c, v in zip(CLASSES, f1)},
        "confusion_matrix": confusion_matrix(yva, pred, labels=labels).tolist(),
        "labels": CLASSES,
        "epochs": a.epochs,
        "val_samples": int(len(yva)),
    }
    torch.save(
        {
            "state_dict": best_state,
            "mean": NORM_MEAN.tolist(),
            "std": NORM_STD.tolist(),
            "classes": CLASSES,
            "channels": CHANNELS,
        },
        os.path.join(a.model_dir, "model.pth"),
    )
    with open(os.path.join(a.model_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "macro_f1")}))


if __name__ == "__main__":
    main()
