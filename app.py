import datetime as dt
import json
import os
import tempfile

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inference import model_fn, predict_fn
from src.dataset import CHANNELS, CLASSES, SPEC, WINDOW, make_window

MODEL_DIR = os.environ.get("MODEL_DIR", "model")
MODEL = model_fn(MODEL_DIR)
UNITS = [f"ROB-{i}" for i in range(101, 109)]
LOG_COLS = ["Timestamp", "Robot ID", "Severity", "Diagnosis", "Confidence"]
SCALE_DESC = {
    "k=3": "Fine-grained receptive field: local spikes, high-frequency jitter",
    "k=7": "Mid-range receptive field: periodic oscillation, wobble",
    "k=15": "Long-range receptive field: slow drift, thermal / voltage trends",
}
PLAYBOOK = {
    0: ["No action required.", "Continue scheduled inspection cycle."],
    1: ["Reduce actuator duty cycle to 70%.", "Inspect and lubricate joint bearings.", "Schedule bearing replacement within 48 h.", "Re-run diagnostics after service."],
    2: ["Halt high-payload tasks.", "Check mounting torque and payload balance.", "Recalibrate joint encoders and balance counterweights.", "Verify vibration RMS post-calibration."],
    3: ["Return unit to charging dock immediately.", "Inspect battery pack and thermal management.", "Check motor winding temperature and current draw.", "Replace battery module if voltage drop persists."],
}

CSS = """
.gradio-container{max-width:1280px!important}
#hdr{background:#0f172a;color:#e2e8f0;padding:14px 20px;border-radius:6px;border-left:4px solid #f59e0b;margin-bottom:8px}
#hdr h1{margin:0;font-size:20px;font-weight:600;letter-spacing:.04em;color:#f1f5f9}
#hdr p{margin:3px 0 0;font-size:12px;opacity:.75;font-family:ui-monospace,monospace}
.card{border:1px solid #cbd5e1;border-radius:6px;padding:12px 14px;background:#f8fafc;color:#0f172a;margin-bottom:8px}
.card .k{font-size:10px;letter-spacing:.12em;color:#64748b;margin-top:6px;font-family:ui-monospace,monospace}
.card .v{font-size:26px;font-weight:700}
.card .v2{font-size:16px;font-weight:600}
.card table{width:100%;border-collapse:collapse;font-size:13px;font-family:ui-monospace,monospace}
.card th,.card td{border-bottom:1px solid #e2e8f0;padding:4px 6px;text-align:left}
.bar{height:10px;background:#e2e8f0;border-radius:2px;overflow:hidden}
.bar>div{height:100%;background:#334155}
.bar.hot>div{background:#f59e0b}
"""


def find_oos(w):
    rows = []
    for i, name in enumerate(CHANNELS):
        lo, hi = SPEC[name]
        mx, mn = float(w[i].max()), float(w[i].min())
        if mx > hi or mn < lo:
            obs = mx if mx > hi else mn
            rows.append((name, obs, f"[{lo}, {hi}]"))
    return rows


def severity_of(cls, n_oos):
    if cls == 0:
        return "Normal"
    return "Critical" if n_oos >= 2 else "Warning"


def plot_window(w, title):
    fig, axes = plt.subplots(5, 1, figsize=(9, 9), sharex=True)
    t = np.arange(WINDOW)
    for i, ax in enumerate(axes):
        name = CHANNELS[i]
        lo, hi = SPEC[name]
        ax.plot(t, w[i], color="#0f172a", lw=1.2)
        ax.axhline(hi, color="#dc2626", ls="--", lw=0.9)
        ax.axhline(lo, color="#dc2626", ls="--", lw=0.9)
        bad = (w[i] > hi) | (w[i] < lo)
        ax.scatter(t[bad], w[i][bad], color="#dc2626", s=12, zorder=3)
        ymin, ymax = min(float(w[i].min()), lo), max(float(w[i].max()), hi)
        pad = 0.08 * (ymax - ymin + 1e-6)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_ylabel(name, fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("timestep")
    axes[0].set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    plt.close(fig)
    return fig


def status_card(unit, res, sev):
    col = {"Normal": "#15803d", "Warning": "#b45309", "Critical": "#b91c1c"}[sev]
    return (
        f"<div class='card' style='border-left:6px solid {col}'>"
        f"<div class='k'>{unit} | SEVERITY</div><div class='v' style='color:{col}'>{sev.upper()}</div>"
        f"<div class='k'>DIAGNOSIS</div><div class='v2'>{res['predicted_state']}</div>"
        f"<div class='k'>CONFIDENCE</div><div class='v2'>{res['confidence'] * 100:.1f}%</div></div>"
    )


def xai_card(res, oos):
    trig = res["triggered_scale"]
    bars = ""
    for k, v in res["branch_importance"].items():
        hot = " hot" if k == trig else ""
        bars += (
            f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
            f"<div style='width:50px;font-family:ui-monospace,monospace'>{k}</div>"
            f"<div class='bar{hot}' style='flex:1'><div style='width:{v * 100:.0f}%'></div></div>"
            f"<div style='width:50px;text-align:right;font-family:ui-monospace,monospace'>{v * 100:.0f}%</div></div>"
        )
    if oos:
        rows = "".join(f"<tr><td>{n}</td><td>{o:.2f}</td><td>{s}</td></tr>" for n, o, s in oos)
        oos_html = f"<table><tr><th>Sensor</th><th>Observed extreme</th><th>Spec range</th></tr>{rows}</table>"
    else:
        oos_html = "<div>All sensors within specification.</div>"
    steps = "".join(f"<li>{s}</li>" for s in PLAYBOOK[res["predicted_class"]])
    return (
        "<div class='card'>"
        "<div class='k'>EXPLAINABLE ROOT CAUSE | TRIGGERED CONVOLUTIONAL SCALE</div>"
        f"<div class='v2'>{trig}: {SCALE_DESC[trig]}</div>{bars}"
        f"<div class='k'>OUT-OF-SPEC SENSORS</div>{oos_html}"
        f"<div class='k'>MAINTENANCE PLAYBOOK</div><ol style='margin:4px 0 0 18px'>{steps}</ol></div>"
    )


def add_log(log, unit, sev, diag, conf):
    ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [[ts, unit, sev, diag, f"{conf * 100:.1f}%"]] + log


def log_df(log):
    return pd.DataFrame(log, columns=LOG_COLS)


def run_live(unit, fault, severity, log):
    cls = CLASSES.index(fault)
    off = ((int(unit.split("-")[1]) % 7) - 3) * 0.01
    w = make_window(cls, severity, np.random.default_rng(), off)
    res = predict_fn(w, MODEL)
    oos = find_oos(w)
    sev = severity_of(res["predicted_class"], len(oos))
    log = add_log(log, unit, sev, res["predicted_state"], res["confidence"])
    title = f"{unit} | 5-channel telemetry window | dashed = spec limits, red = out-of-spec"
    return (
        status_card(unit, res, sev),
        res["probabilities"],
        xai_card(res, oos),
        plot_window(w, title),
        log,
        log_df(log),
    )


def load_metrics():
    p = os.path.join(MODEL_DIR, "metrics.json")
    if not os.path.exists(p):
        return "metrics.json not found. Run train.py.", pd.DataFrame(), pd.DataFrame()
    m = json.load(open(p))
    head = f"**Accuracy:** {m['accuracy']:.4f} | **Macro F1:** {m['macro_f1']:.4f} | **Validation samples:** {m['val_samples']}"
    f1 = pd.DataFrame({"Class": list(m["per_class_f1"]), "F1": [round(v, 4) for v in m["per_class_f1"].values()]})
    cm = pd.DataFrame(m["confusion_matrix"], columns=[f"pred: {c}" for c in m["labels"]])
    cm.insert(0, "True class", m["labels"])
    return head, f1, cm


def make_sample_csv():
    rng = np.random.default_rng()
    frames = []
    for wid, cls in enumerate([0, 1, 2, 3]):
        w = make_window(cls, 0.85, rng)
        df = pd.DataFrame(w.T, columns=CHANNELS)
        df.insert(0, "t", np.arange(WINDOW))
        df.insert(0, "window_id", wid)
        frames.append(df)
    d = os.path.join(tempfile.gettempdir(), "robotics_pdm")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "sample_telemetry.csv")
    pd.concat(frames).to_csv(path, index=False)
    return path


def scan_csv(file, unit, log):
    if file is None:
        return pd.DataFrame(), None, log, log_df(log), "Upload a CSV first."
    path = getattr(file, "name", file)
    df = pd.read_csv(path)
    missing = [c for c in CHANNELS if c not in df.columns]
    if missing:
        return pd.DataFrame(), None, log, log_df(log), f"Missing columns: {missing}"
    if "window_id" not in df.columns:
        df["window_id"] = np.arange(len(df)) // WINDOW
    rows = []
    for wid, g in df.groupby("window_id", sort=False):
        if "t" in g.columns:
            g = g.sort_values("t")
        w = g[CHANNELS].to_numpy(dtype=np.float32).T
        if w.shape[1] != WINDOW:
            rows.append({"window_id": wid, "predicted_state": f"INVALID LENGTH ({w.shape[1]}/{WINDOW})"})
            continue
        res = predict_fn(w, MODEL)
        oos = find_oos(w)
        sev = severity_of(res["predicted_class"], len(oos))
        log = add_log(log, unit, sev, res["predicted_state"], res["confidence"])
        row = {
            "window_id": wid,
            "predicted_state": res["predicted_state"],
            "confidence": round(res["confidence"], 4),
            "severity": sev,
            "triggered_scale": res["triggered_scale"],
            "out_of_spec_sensors": ", ".join(n for n, _, _ in oos) or "none",
        }
        row.update({f"p_{k}": round(v, 4) for k, v in res["probabilities"].items()})
        rows.append(row)
    out = pd.DataFrame(rows)
    d = os.path.join(tempfile.gettempdir(), "robotics_pdm")
    os.makedirs(d, exist_ok=True)
    rp = os.path.join(d, f"audit_report_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    out.to_csv(rp, index=False)
    return out, rp, log, log_df(log), f"Scanned {len(out)} windows for {unit}."


def clear_log():
    return [], log_df([])


theme = gr.themes.Base(
    primary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=(gr.themes.GoogleFont("Inter"), gr.themes.Font("ui-sans-serif"), gr.themes.Font("sans-serif")),
)  # UNVERIFIED: theme/css placement across gradio majors | check: python -c "import gradio; print(gradio.__version__)"

with gr.Blocks(title="Robotics Predictive Maintenance") as demo:
    log = gr.State([])
    gr.HTML(
        "<div id='hdr'><h1>AUTONOMOUS ROBOTICS | PREDICTIVE MAINTENANCE CONSOLE</h1>"
        "<p>Multi-Scale 1D-CNN (k=3/7/15) | 5-channel telemetry | 4 fault classes | AWS SageMaker ap-south-1</p></div>"
    )
    with gr.Tabs():
        with gr.Tab("Live Robot Diagnostics"):
            with gr.Row():
                with gr.Column(scale=1):
                    unit = gr.Dropdown(UNITS, value=UNITS[0], label="Robot Unit")
                    fault = gr.Dropdown(CLASSES, value=CLASSES[1], label="Fault Simulator")
                    sev = gr.Slider(0.3, 1.0, value=0.8, step=0.05, label="Fault Severity (ignored for Healthy)")
                    run_btn = gr.Button("Run Diagnostics", variant="primary")
                    status = gr.HTML()
                    probs = gr.Label(label="Class Probabilities", num_top_classes=4)
                with gr.Column(scale=2):
                    plot = gr.Plot(label="Sensor Telemetry")
            xai = gr.HTML()
            with gr.Accordion("Model Evaluation Metrics", open=False):
                m_head = gr.Markdown()
                with gr.Row():
                    m_f1 = gr.Dataframe(label="Per-class F1", interactive=False)
                    m_cm = gr.Dataframe(label="Confusion Matrix", interactive=False)
        with gr.Tab("Batch CSV Log Analyzer"):
            with gr.Row():
                with gr.Column(scale=1):
                    b_unit = gr.Dropdown(UNITS, value=UNITS[0], label="Robot Unit")
                    gen_btn = gr.Button("Generate Sample CSV (4 windows)")
                    sample_file = gr.File(label="Sample CSV", interactive=False)
                    up = gr.File(label="Upload Telemetry CSV", file_types=[".csv"])
                    scan_btn = gr.Button("Scan Log", variant="primary")
                    b_status = gr.Markdown()
                with gr.Column(scale=2):
                    b_table = gr.Dataframe(label="Window-by-Window Predictions", interactive=False, wrap=True)
                    report = gr.File(label="Download Audit Report", interactive=False)
        with gr.Tab("Fleet Alert Audit Log"):
            fleet = gr.Dataframe(value=log_df([]), headers=LOG_COLS, interactive=False, wrap=True, label="Session Incident Log")
            clr = gr.Button("Clear Log")

    run_btn.click(run_live, [unit, fault, sev, log], [status, probs, xai, plot, log, fleet])
    gen_btn.click(make_sample_csv, None, sample_file)
    scan_btn.click(scan_csv, [up, b_unit, log], [b_table, report, log, fleet, b_status])
    clr.click(clear_log, None, [log, fleet])
    demo.load(load_metrics, None, [m_head, m_f1, m_cm])

if __name__ == "__main__":
    demo.launch(share=True, theme=theme, css=CSS)
