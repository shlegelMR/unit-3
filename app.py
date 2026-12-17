import random
import sqlite3
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

import datetime
import pickle
import joblib
import numpy as np
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Студент может вызвать её из /api/train, чтобы сымитировать работу станции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows

def load_artifact(path):
    """Загружает model.pkl (поддерживает и joblib, и стандартный pickle)."""
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def save_artifact(artifact, path):
    """Сохраняет обновлённую модель обратно в model.pkl."""
    try:
        joblib.dump(artifact, path)
    except Exception:
        with open(path, "wb") as f:
            pickle.dump(artifact, f)

def get_log_columns(conn):
    cur = conn.execute("PRAGMA table_info(training_logs)")
    return [row["name"] for row in cur.fetchall()]

def next_version(conn, cols):
    ver_col = next((c for c in cols if "ver" in c.lower()), None)
    if not ver_col:
        return 1
    row = conn.execute(
        f"SELECT {ver_col} FROM training_logs WHERE {ver_col} IS NOT NULL ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    if not row or row[0] is None:
        return 1
    raw = row[0]
    if isinstance(raw, (int, float)):
        return int(raw) + 1
    text = str(raw).strip()
    if text.isdigit():
        return int(text) + 1
    prefix = "".join(ch for ch in text if not ch.isdigit())
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return f"{prefix}{int(digits) + 1}"
    return 1

def write_training_log(conn, version, status, inertia=None, silhouette=None):
    cols = get_log_columns(conn)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    values = {}
    for col in cols:
        low = col.lower()
        if low == "id":
            continue
        elif any(k in low for k in ("date", "time", "created", "updated", "timestamp")):
            values[col] = now_str
        elif "ver" in low:
            values[col] = version
        elif "status" in low or "state" in low:
            values[col] = status
        elif "inertia" in low:
            values[col] = round(float(inertia), 4) if inertia is not None else None
        elif "sil" in low:
            values[col] = round(float(silhouette), 4) if silhouette is not None else None

    col_names = list(values.keys())
    placeholders = ", ".join(["?"] * len(col_names))
    conn.execute(
        f"INSERT INTO training_logs ({', '.join(col_names)}) VALUES ({placeholders})",
        [values[c] for c in col_names],
    )
    conn.commit()

@app.route("/")
def index():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
