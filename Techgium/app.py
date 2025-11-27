from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from datetime import datetime
import os
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

app = Flask(__name__)

# -----------------------------
# MODEL / FEATURE CONFIG
# -----------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

FEATURES = [
    "hr", "hrv", "reaction_time_ms", "jerkiness", "idle_to_active_ms",
    "vibration", "torque", "hydraulic_instability", "engine_temp_drift",
    "rpm_instability", "actuator_speed", "ambient_temp",
    "noise_db", "slope_deg", "CIS", "ERM", "STDI"
]
SEQ_LEN = 30  # LSTM window size

# Scenario → cause mapping
SCENARIO_CAUSE = {
    "normal": "No major issue – within normal operating range",
    "fatigue": "Human condition issue (fatigue / overload)",
    "micro_moment": "Human condition issue (momentary lapse / stress)",
    "torque_cascade": "Machine condition issue (vibration / torque / mechanical)",
    "combo": "Mixed human–machine–environment interaction",
}

# Scenario → category for counts
SCENARIO_CATEGORY = {
    "normal": "normal",
    "fatigue": "human",
    "micro_moment": "human",
    "torque_cascade": "machine",
    "combo": "mixed",  # also includes environment
}

# To support PDF export of last alerts
LAST_ALERTS = []
LAST_META = {}


def load_model_and_tools():
    """Load LSTM model, scaler, and encoder once."""
    model_keras = os.path.join(MODEL_DIR, "harmony_lstm_model.keras")
    model_h5 = os.path.join(MODEL_DIR, "harmony_lstm_model.h5")

    if os.path.exists(model_keras):
        model = tf.keras.models.load_model(model_keras)
    else:
        model = tf.keras.models.load_model(model_h5)

    scaler = joblib.load(os.path.join(MODEL_DIR, "harmony_scaler.joblib"))
    encoder = joblib.load(os.path.join(MODEL_DIR, "scenario_encoder.joblib"))
    return model, scaler, encoder


model, scaler, encoder = load_model_and_tools()
SCENARIOS = list(encoder.classes_)


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def make_sequences(X):
    seq = []
    for i in range(len(X) - SEQ_LEN):
        seq.append(X[i:i + SEQ_LEN])
    return np.array(seq)


def risk_color(prob: float):
    """
    Map risk probability to:
    - text label
    - card css class
    - avatar css class
    - status chip css class
    """
    if prob < 0.33:
        return "Safe", "worker-card-safe", "avatar-safe", "status-safe"
    elif prob < 0.66:
        return "Tired", "worker-card-tired", "avatar-tired", "status-tired"
    else:
        return "Risky", "worker-card-risky", "avatar-risky", "status-risky"


def fatigue_score(prob_row: np.ndarray) -> float:
    """
    Fatigue % from scenario probabilities:
    - fatigue + micro_moment contribute
    """
    fat_idx = SCENARIOS.index("fatigue") if "fatigue" in SCENARIOS else None
    mm_idx = SCENARIOS.index("micro_moment") if "micro_moment" in SCENARIOS else None

    value = 0.0
    if fat_idx is not None:
        value += float(prob_row[fat_idx])
    if mm_idx is not None:
        value += float(prob_row[mm_idx]) * 0.8

    return float(min(value * 100, 100))


def stress_score(df: pd.DataFrame, idx: int) -> float:
    """
    Stress % from CIS + STDI normalized.
    """
    if "CIS" not in df.columns or "STDI" not in df.columns:
        return 0.0

    CIS = df["CIS"]
    STDI = df["STDI"]
    cis_norm = (CIS - CIS.min()) / (CIS.max() - CIS.min() + 1e-6)
    std_norm = (STDI - STDI.min()) / (STDI.max() - STDI.min() + 1e-6)

    val = 0.5 * (float(cis_norm.iloc[idx]) + float(std_norm.iloc[idx]))
    return float(min(max(val, 0.0) * 100, 100))


@app.route("/")
def index():
    """Serve UI."""
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """Upload CSV → run model → return workers, alerts, summary, machine analytics."""
    global LAST_ALERTS, LAST_META

    if "file" not in request.files:
        return jsonify({"error": "CSV file not found in request"}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        df = pd.read_csv(f)
    except Exception as e:
        return jsonify({"error": f"Could not read CSV: {e}"}), 400

    # Check features
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing required columns: {missing}"}), 400

    X_scaled = scaler.transform(df[FEATURES])
    if len(X_scaled) <= SEQ_LEN:
        return jsonify({"error": f"Need more than {SEQ_LEN} rows in CSV"}), 400

    X_seq = make_sequences(X_scaled)

    # Predict
    risk_pred, scen_pred = model.predict(X_seq, verbose=0)
    risk_pred = risk_pred.ravel()
    scen_labels = encoder.inverse_transform(np.argmax(scen_pred, axis=1))

    n = len(X_seq)
    MAX_WORKERS = min(60, n)  # up to 60 windows; frontend paginates by 10
    indices = np.linspace(0, n - 1, MAX_WORKERS, dtype=int)

    workers = []
    risk_series = []
    hr_series = []
    stress_series = []
    fatigue_series = []

    counts = {
        "human": 0,
        "machine": 0,
        "environment": 0,
        "mixed": 0,
        "normal": 0,
    }

    # Machine analytics (if machine_id column exists)
    machine_stats = {}  # machine_id -> {'count': int, 'risk_sum': float}

    has_machine_column = "machine_id" in df.columns

    for i, idx in enumerate(indices):
        risk_prob = float(risk_pred[idx])
        scen = scen_labels[idx]
        cause = SCENARIO_CAUSE.get(scen, "Unknown cause")

        status_text, card_cls, avatar_cls, status_cls = risk_color(risk_prob)

        end_idx = idx + SEQ_LEN - 1
        if end_idx >= len(df):
            end_idx = len(df) - 1

        hr_val = float(df["hr"].iloc[end_idx])
        fat = fatigue_score(scen_pred[idx])
        stress = stress_score(df, end_idx)

        # category counts
        cat = SCENARIO_CATEGORY.get(scen, "normal")
        if cat == "human":
            counts["human"] += 1
        elif cat == "machine":
            counts["machine"] += 1
        elif cat == "mixed":
            counts["mixed"] += 1
            counts["environment"] += 1  # combo involves environment too
        elif cat == "normal":
            counts["normal"] += 1

        # machine id tracking
        if has_machine_column:
            m_id = str(df["machine_id"].iloc[end_idx])
        else:
            m_id = "Machine M1"

        if m_id not in machine_stats:
            machine_stats[m_id] = {"count": 0, "risk_sum": 0.0}
        machine_stats[m_id]["count"] += 1
        machine_stats[m_id]["risk_sum"] += risk_prob

        # ---------------------------
        # Generate SITE names
        # ---------------------------
        site_names = ["Site A – Excavation Zone", "Site B – Tower Crane", "Site C – Grading Area",
                      "Site D – Loading Bay", "Site E – Quarry Section"]

        site = site_names[i % len(site_names)]
        
        # ---------------------------
        # Worker working time (minutes)
        # ---------------------------
        working_minutes = round((idx + SEQ_LEN) / 2)  # approx, based on timestep count
        working_time_str = f"{working_minutes} mins"

        workers.append(
            {
                "idx": i,  # global index for modal
                "name": f"Worker W{i+1}",
                "initials": f"W{i+1}",
                "role": scen.capitalize(),
                "machine": m_id,
                "location": site,
                "work_time": working_time_str,
                "hr": int(hr_val),
                "fatigue": int(fat),
                "stress": int(stress),
                "risk_tag": status_text,
                "card_class": card_cls,
                "avatar_class": avatar_cls,
                "status_class": status_cls,
                "cause": cause,
                "risk_prob": round(risk_prob, 3),
            }
        )

        risk_series.append(risk_prob)
        hr_series.append(hr_val)
        stress_series.append(stress)
        fatigue_series.append(fat)

    # Machine analytics: convert to list
    machines_list = []
    for m_id, stats in machine_stats.items():
        avg_risk = stats["risk_sum"] / max(stats["count"], 1)
        machines_list.append(
            {
                "machine_id": m_id,
                "count": stats["count"],
                "avg_risk": round(avg_risk, 3),
            }
        )

    now = datetime.now().strftime("%I:%M:%S %p")

    alerts = [
        {
            "message": f"{w['name']} – {w['cause']} (Risk {w['risk_prob']:.2f})",
            "time": now,
        }
        for w in workers
        if w["risk_tag"] == "Risky"
    ]

    # Save alerts + meta globally for PDF export
    LAST_ALERTS = alerts
    LAST_META = {
        "generated_at": now,
        "total_workers": len(workers),
        "alerts_count": len(alerts),
    }

    # averages
    avg_hr = float(np.mean(hr_series)) if hr_series else 0.0
    avg_stress = float(np.mean(stress_series)) if stress_series else 0.0
    avg_fatigue = float(np.mean(fatigue_series)) if fatigue_series else 0.0

    summary = {
        "counts": counts,
        "averages": {
            "hr": round(avg_hr, 1),
            "stress": round(avg_stress, 1),
            "fatigue": round(avg_fatigue, 1),
        },
        "series": {
            "risk": risk_series,
            "hr": hr_series,
            "stress": stress_series,
            "fatigue": fatigue_series,
        },
        "machines": machines_list,
    }

    return jsonify(
        {
            "workers": workers,
            "alerts": alerts,
            "meta": {
                "time": now,
                "workers_active": len(workers),
                "alerts_count": len(alerts),
            },
            "summary": summary,
        }
    )


@app.route("/alerts_pdf", methods=["GET"])
def alerts_pdf():
    """Generate a PDF report for the last alerts."""
    global LAST_ALERTS, LAST_META

    if not LAST_ALERTS:
        return jsonify({"error": "No alerts available. Run analysis first."}), 400

    buffer = io.BytesIO()
    p = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    p.setTitle("HarmonyAura Alerts Report")

    # Header
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, height - 60, "HarmonyAura – Alerts Report")

    p.setFont("Helvetica", 10)
    meta_line = f"Generated at: {LAST_META.get('generated_at', '')}"
    p.drawString(50, height - 80, meta_line)
    p.drawString(
        50,
        height - 95,
        f"Total workers analysed: {LAST_META.get('total_workers', 0)}  |  Alerts: {LAST_META.get('alerts_count', 0)}",
    )

    # Alerts list
    y = height - 120
    p.setFont("Helvetica-Bold", 11)
    p.drawString(50, y, "Alert Details:")
    y -= 18
    p.setFont("Helvetica", 10)

    for alert in LAST_ALERTS:
        line = f"- [{alert.get('time', '')}] {alert.get('message', '')}"
        # wrap text manually
        max_chars = 95
        while len(line) > max_chars:
            p.drawString(60, y, line[:max_chars])
            line = line[max_chars:]
            y -= 14
            if y < 60:
                p.showPage()
                y = height - 60
                p.setFont("Helvetica", 10)
        p.drawString(60, y, line)
        y -= 14
        if y < 60:
            p.showPage()
            y = height - 60
            p.setFont("Helvetica", 10)

    p.showPage()
    p.save()
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="harmony_aura_alerts_report.pdf",
        mimetype="application/pdf",
    )


if __name__ == "__main__":
    # make sure reportlab is installed: pip install reportlab
    app.run(debug=True)
