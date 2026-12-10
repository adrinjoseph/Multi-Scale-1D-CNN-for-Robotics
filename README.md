# Multi-Scale 1D-CNN Predictive Maintenance for Autonomous Robotics

A predictive-maintenance system that classifies robot health from raw multi-sensor telemetry. A PyTorch **Multi-Scale 1D-CNN** reads 64-step windows from five sensor channels and detects three distinct fault modes. It is served through an AWS SageMaker-compatible inference handler and an industrial-style Gradio console with explainable root-cause analysis.

---

## Pictures of the UI

<p align="center">
  <img src="docs/screenshots/live-diagnostics.jpeg" alt="Live Robot Diagnostics" width="95%">
  <br><em>Live Robot Diagnostics: fault simulation, severity card, class probabilities, 5-channel telemetry with spec limits</em>
</p>

<p align="center">
  <img src="docs/screenshots/explainability.jpeg" alt="Explainable root-cause breakdown" width="95%">
  <br><em>Explainable AI panel: triggered kernel scale, out-of-spec sensors, maintenance playbook</em>
</p>

<p align="center">
  <img src="docs/screenshots/batch-and-fleet-log.jpeg" alt="Batch CSV analyzer and fleet alert log" width="95%">
  <br><em>Batch CSV Log Analyzer and Fleet Alert Audit Log</em>
</p>

---

## Features

- **Multi-scale feature extraction:** three parallel conv branches (`kernel_size = 3, 7, 15`) see the same window at different temporal resolutions.
- **Explainable predictions:** per-branch ablation reports which scale drove the decision (`k=3` jitter, `k=7` oscillation, `k=15` drift).
- **Live diagnostics console:** pick a robot, inject a fault with adjustable severity, and get a diagnosis, confidence, class probabilities, out-of-spec sensors, and a maintenance playbook.
- **Batch CSV analysis:** generate a sample log or upload your own, then get window-by-window predictions and a downloadable audit report.
- **Fleet alert audit log:** session-persistent incident table across both live and batch scans.
- **SageMaker-ready:** standard `model_fn / input_fn / predict_fn / output_fn` handler, `model.tar.gz` packaging, and a deployment script using the SageMaker SDK v3 `ModelBuilder` (with a boto3 fallback).
- **Reproducible training CLI** that writes `model.pth` and `metrics.json` (accuracy, per-class F1, confusion matrix).

---

## Tech Stack

| Layer | Tools |
|---|---|
| Model / training | PyTorch, scikit-learn, NumPy |
| UI | Gradio, Matplotlib, pandas |
| Cloud | AWS SageMaker (ap-south-1), S3, boto3, SageMaker Python SDK v3 |
| Runtime | Python 3.11+, SageMaker Studio JupyterLab |

---

## How It Works

### Input
A telemetry window is a tensor of shape `[5, 64]`: five channels by 64 timesteps.

| Channel | Nominal | Spec range |
|---|---|---|
| `imu_vibration` | ~0 g | -1.2 to 1.2 |
| `motor_current` | ~4.0 A | 2.0 to 6.0 |
| `joint_torque` | ~12 Nm | 6.0 to 18.0 |
| `battery_voltage` | ~24.5 V | 22.0 to 26.0 |
| `network_latency` | ~20 ms | 0 to 60 |

### Fault classes

| ID | State | Signature |
|---|---|---|
| 0 | Healthy | Nominal baselines with sensor noise |
| 1 | Micro-Jitter / Bearing Wear | High-frequency IMU jitter and motor-current ripple |
| 2 | Joint Wobble / Imbalance | Mid-frequency oscillation on torque, IMU and current |
| 3 | Thermal / Voltage Drift | Gradual voltage sag with rising current, torque and latency |

Training data is synthetic, produced by `src/dataset.py` with randomized phase, noise, per-unit offsets and fault severity (0.35 to 1.0).

### Model
Each branch is `Conv1d -> BatchNorm1d -> ReLU -> Conv1d -> BatchNorm1d -> ReLU -> AdaptiveAvgPool1d(1)` with 32 filters. The three 32-d branch vectors are concatenated (96-d) and passed through a fusion head (`Linear 96->64 -> ReLU -> Dropout -> Linear 64->4`). Training uses AdamW, cosine LR decay, cross-entropy loss, a stratified 80/20 split, and keeps the best validation checkpoint.

### Explainability
For the predicted class, each branch's features are zeroed in turn and the drop in class probability is measured. The normalized drops are the per-scale importance, and the highest is reported as the **triggered scale**. If ablation shows no drop, feature magnitude share is used instead.

### Severity logic (console)
- **Normal:** predicted Healthy
- **Warning:** fault predicted with fewer than 2 out-of-spec sensors
- **Critical:** fault predicted with 2 or more out-of-spec sensors

---

## Repository Structure


├── src/
│ ├── init.py
│ ├── dataset.py # telemetry generator, loaders, S3 upload helper
│ └── model.py # MultiScale1DCNN
├── train.py # training + evaluation CLI
├── inference.py # SageMaker serving handler
├── deploy_endpoint.py # endpoint deployment, invocation, cleanup
├── app.py # Gradio console
├── docs/screenshots/ # UI pictures used in this README
├── requirements.txt
├── .gitignore
└── README.md



`data/`, `model/`, `pkg/`, `*.pth` and `*.tar.gz` are git-ignored.

---

## Quickstart

```bash
git clone https://github.com/adrinjoseph/Multi-Scale-1D-CNN-for-Robotics.git
cd Multi-Scale-1D-CNN-for-Robotics
pip install -r requirements.txt

python src/dataset.py --upload        # generate data (and push to S3)
python train.py --epochs 25 --batch-size 128 --lr 1e-3
python app.py                         # launches Gradio with a public share link
```

`--upload` requires AWS credentials with access to the project bucket. Omit it to stay local.

### Training CLI

| Flag | Default | Description |
|---|---|---|
| `--epochs` | 25 | Training epochs |
| `--batch-size` | 128 | Mini-batch size |
| `--lr` | 1e-3 | AdamW learning rate |
| `--model-dir` | `model` (or `SM_MODEL_DIR`) | Output directory |
| `--data-dir` | `data` (or `SM_CHANNEL_TRAIN`) | Dataset directory; generated if missing |
| `--n-per-class` | 1500 | Samples per class when generating data |
| `--seed` | 42 | Reproducibility seed |

Outputs:
- `model/model.pth`: weights, normalization stats, class and channel names
- `model/metrics.json`: accuracy, macro F1, per-class F1, confusion matrix

---

## Using the Console

### 1. Live Robot Diagnostics
1. Select a **Robot Unit** and a **Fault Simulator** class.
2. Set **Fault Severity** (ignored for Healthy).
3. Click **Run Diagnostics**.

You get a severity/diagnosis/confidence card, class probabilities, the explainable root-cause panel (triggered scale, out-of-spec sensors, maintenance playbook), and a 5-channel plot with dashed spec limits and red out-of-spec points. Expand **Model Evaluation Metrics** for accuracy, per-class F1 and the confusion matrix.

### 2. Batch CSV Log Analyzer
1. Click **Generate Sample CSV** for a 4-window file (one window per class), or upload your own.
2. Click **Scan Log**.
3. Review window-by-window predictions and download the audit report CSV.

**CSV format** (one row per timestep):

    window_id,t,imu_vibration,motor_current,joint_torque,battery_voltage,network_latency



- Each window must have exactly 64 rows; other lengths are flagged `INVALID LENGTH`.
- If `window_id` is missing, rows are chunked into consecutive windows of 64.

### 3. Fleet Alert Audit Log
Every live and batch diagnosis is appended (newest first) with `Timestamp`, `Robot ID`, `Severity`, `Diagnosis`, `Confidence`. The log lives for the current session and can be cleared.

---

## SageMaker Deployment

### 1. Package and upload the artifact

```bash
rm -rf pkg model.tar.gz && mkdir -p pkg/code
cp model/model.pth pkg/
cp inference.py src/model.py pkg/code/
tar -czf model.tar.gz -C pkg .
aws s3 cp model.tar.gz s3://multiscale-1dcnn-robotics-2026/robotics-predictive-maintenance/model/model.tar.gz --region ap-south-1
```

### 2. Deploy, invoke, clean up

```bash
python deploy_endpoint.py --endpoint-name robotics-pdm-1dcnn
python deploy_endpoint.py --endpoint-name robotics-pdm-1dcnn --invoke-only --fault-class 2
python deploy_endpoint.py --endpoint-name robotics-pdm-1dcnn --delete
```

| Flag | Description |
|---|---|
| `--model-data` | S3 URI of `model.tar.gz` (defaults to the project bucket path) |
| `--instance-type` | Default `ml.m5.large` |
| `--image-uri` | Override the auto-resolved PyTorch inference container |
| `--role-arn` | Execution role (falls back to `SAGEMAKER_ROLE_ARN` or the Studio role) |
| `--invoke-only` / `--delete` | Test or tear down an existing endpoint |

The script tries the SDK v3 `ModelBuilder` first and falls back to plain boto3 calls if that path fails. Delete endpoints after testing to avoid idle charges.

### Inference contract

Request (`application/json`):

```json
{"sensor_window": [[...64 values...], [...], [...], [...], [...]]}
```

A `[64, 5]` layout is also accepted and transposed automatically.

Response:

```json
{
  "predicted_class": 2,
  "predicted_state": "Joint Wobble/Imbalance",
  "confidence": 0.98,
  "probabilities": {"Healthy": 0.0, "Micro-Jitter/Bearing Wear": 0.0, "Joint Wobble/Imbalance": 0.98, "Thermal/Voltage Drift": 0.0},
  "triggered_scale": "k=7",
  "branch_importance": {"k=3": 0.1, "k=7": 0.7, "k=15": 0.2}
}
```

Values above are illustrative; real outputs vary per window.

---

## Configuration

| Variable | Used by | Purpose |
|---|---|---|
| `MODEL_DIR` | `app.py` | Directory containing `model.pth` and `metrics.json` (default `model`) |
| `SAGEMAKER_ROLE_ARN` | `deploy_endpoint.py` | Execution role for deployment |
| `SM_MODEL_DIR`, `SM_CHANNEL_TRAIN` | `train.py` | Standard SageMaker training paths |

---

## Limitations

- Training data is synthetic. Real fleet telemetry will need domain-specific calibration and retraining.
- Fixed window length (64) and a fixed five-channel schema.
- Explainability is branch-level ablation, not per-timestep attribution.
- The fleet log is session-scoped and not persisted.

## Roadmap

- Train and validate on real robot telemetry
- Per-timestep attribution (Grad-CAM for 1D-CNNs)
- Persistent fleet log (DynamoDB or S3)
- Streaming inference and alerting integration
- Remaining-useful-life regression head

---

## Author

**Adrin Joseph** | [GitHub](https://github.com/adrinjoseph)
