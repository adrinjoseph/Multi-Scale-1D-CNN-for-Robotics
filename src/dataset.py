import argparse
import os

import numpy as np

BUCKET = "multiscale-1dcnn-robotics-2026"
PREFIX = "robotics-predictive-maintenance"
REGION = "ap-south-1"

CHANNELS = ["imu_vibration", "motor_current", "joint_torque", "battery_voltage", "network_latency"]
CLASSES = ["Healthy", "Micro-Jitter/Bearing Wear", "Joint Wobble/Imbalance", "Thermal/Voltage Drift"]
WINDOW = 64

SPEC = {
    "imu_vibration": (-1.2, 1.2),
    "motor_current": (2.0, 6.0),
    "joint_torque": (6.0, 18.0),
    "battery_voltage": (22.0, 26.0),
    "network_latency": (0.0, 60.0),
}

BASE = np.array([0.0, 4.0, 12.0, 24.5, 20.0], dtype=np.float32)
NOISE = np.array([0.05, 0.15, 0.6, 0.05, 3.0], dtype=np.float32)
NORM_MEAN = BASE.reshape(5, 1).copy()
NORM_STD = np.array([0.5, 1.0, 4.0, 1.5, 15.0], dtype=np.float32).reshape(5, 1)


def make_window(cls, severity=0.7, rng=None, unit_offset=0.0):
    rng = rng if rng is not None else np.random.default_rng()
    s = float(severity)
    t = np.arange(WINDOW)
    ramp = t / (WINDOW - 1)
    ph = rng.uniform(0, 2 * np.pi)
    x = np.zeros((5, WINDOW), dtype=np.float64)
    x[0] = 0.3 * np.sin(2 * np.pi * t / 32 + ph) + rng.normal(0, NOISE[0], WINDOW)
    x[1] = BASE[1] * (1 + unit_offset) + rng.normal(0, NOISE[1], WINDOW)
    x[2] = BASE[2] * (1 + unit_offset) + 0.8 * np.sin(2 * np.pi * t / 32 + ph) + rng.normal(0, NOISE[2], WINDOW)
    x[3] = BASE[3] + rng.normal(0, NOISE[3], WINDOW)
    x[4] = BASE[4] * (1 + unit_offset) + rng.normal(0, NOISE[4], WINDOW)
    if cls == 1:
        alt = (-1.0) ** t
        x[0] += s * 0.55 * alt * rng.uniform(0.8, 1.2) + rng.normal(0, 0.25 * s, WINDOW)
        x[1] += rng.normal(0, 0.6 * s, WINDOW)
    elif cls == 2:
        wob = np.sin(2 * np.pi * t / rng.uniform(7, 11) + ph)
        x[2] += 6.5 * s * wob
        x[0] += 0.9 * s * wob
        x[1] += 0.8 * s * wob
    elif cls == 3:
        x[3] -= 3.8 * s * ramp
        x[1] += 2.6 * s * ramp
        x[4] += 55.0 * s * ramp
        x[2] += 2.0 * s * ramp
    return x.astype(np.float32)


def generate_dataset(n_per_class=1500, seed=42):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(len(CLASSES)):
        for _ in range(n_per_class):
            sev = rng.uniform(0.35, 1.0)
            X.append(make_window(c, sev, rng, rng.uniform(-0.05, 0.05)))
            y.append(c)
    X, y = np.stack(X), np.array(y, dtype=np.int64)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def save_dataset(X, y, data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, "telemetry.npz")
    np.savez_compressed(path, X=X, y=y)
    return path


def load_dataset(data_dir="data"):
    d = np.load(os.path.join(data_dir, "telemetry.npz"))
    return d["X"], d["y"]


def upload_to_s3(local_path, bucket=BUCKET, prefix=PREFIX, key=None):
    import boto3

    key = key or f"{prefix}/data/{os.path.basename(local_path)}"
    boto3.client("s3", region_name=REGION).upload_file(local_path, bucket, key)
    uri = f"s3://{bucket}/{key}"
    print(uri)
    return uri


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-per-class", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    X, y = generate_dataset(a.n_per_class, a.seed)
    p = save_dataset(X, y, a.out)
    print(p, X.shape, np.bincount(y))
    if a.upload:
        upload_to_s3(p)
