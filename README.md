# Multi-Scale 1D-CNN Predictive Maintenance for Autonomous Robotics

Fault classification on 5-channel robot telemetry using a PyTorch multi-scale 1D-CNN, with SageMaker serving and an industrial Gradio console.

## Highlights
- Parallel conv branches (`k=3, 7, 15`) capture jitter, oscillation and drift in one forward pass.
- Explainability: per-branch ablation identifies the triggered convolutional scale per prediction.
- SageMaker-ready artifact (`model.tar.gz` with `code/inference.py`) and JSON inference contract.
- Gradio console: live diagnostics, batch CSV audit, session fleet alert log.

## Architecture
```mermaid
flowchart LR
    A[Telemetry window 5x64] --> B1[Conv k=3 + BN + Pool]
    A --> B2[Conv k=7 + BN + Pool]
    A --> B3[Conv k=15 + BN + Pool]
    B1 --> C[Concat 96]
    B2 --> C
    B3 --> C
    C --> D[FC 64 + Dropout]
    D --> E[4 fault classes]
    E --> F[Gradio console / SageMaker endpoint]
```
    
## Data
Channels: `imu_vibration`, `motor_current`, `joint_torque`, `battery_voltage`, `network_latency`.

| Class | State | Signature |
|---|---|---|
| 0 | Healthy | Nominal baselines |
| 1 | Micro-Jitter / Bearing Wear | High-frequency IMU jitter, current ripple |
| 2 | Joint Wobble / Imbalance | Mid-frequency oscillation on torque / IMU / current |
| 3 | Thermal / Voltage Drift | Voltage sag, rising current, torque and latency |

Synthetic generator in `src/dataset.py` with severity control.

## Repo Layout

## Quickstart
```bash
pip install -r requirements.txt
...
```
2. **Verify your full `README.md`** by running `!cat README.md` in the next cell to make sure none of the middle sections were missed when Claude's UI split the markdown blocks.

Run that and let me know once `README.md` looks complete! *(Reminder: click **Stop space** on `robotics-cnn-space` when done).*

<FollowUp>
Ready for your **next file/code block**, or paste the output of `!cat README.md` if you want me to verify nothing got cut off!
</FollowUp>
