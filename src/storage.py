"""ПР5. Хранилище системы: база данных SQLite data/credit_system.db.

Группы данных (пособие, п. 5.2.2):
  raw_data         - принятые записи порций (очищенные);
  batch_features   - рассчитанные признаки принятых записей;
  quality_reports  - результаты всех проверок для каждого запуска;
  predictions      - вероятности дефолта и метки зоны риска с версией модели;
  metrics_history  - история ключевых показателей: одна запись на порцию
                    и показатель (доля зоны риска, ожидаемые потери, PSI...);
  runs             - журнал запусков (порция, статус, записи, версия модели,
                    длительность, сообщение).

При успешном повторном запуске снимок порции заменяется целиком.
Журнал и отчёты качества сохраняют историю попыток.
"""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from config import ID_COL, TARGET
from features import NEW_FEATURES, PAY_COLS, RAW_FEATURES

RAW_COLS = [ID_COL] + RAW_FEATURES + [TARGET]


def connect(db_path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA journal_mode=WAL")
    return con


def init_db(con: sqlite3.Connection) -> None:
    cols = ", ".join(
        [f"{c} {'INTEGER' if c in (ID_COL, TARGET, 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE')
                or c in PAY_COLS else 'REAL'}" for c in RAW_COLS])
    con.executescript(f"""
    CREATE TABLE IF NOT EXISTS raw_data (
        batch TEXT, {cols}, PRIMARY KEY (batch, {ID_COL}));
    CREATE TABLE IF NOT EXISTS predictions (
        batch TEXT, {ID_COL} INTEGER, probability REAL, at_risk INTEGER,
        model_version TEXT, PRIMARY KEY (batch, {ID_COL}));
    CREATE TABLE IF NOT EXISTS metrics_history (
        batch TEXT, processed_at TEXT, metric TEXT, value REAL,
        PRIMARY KEY (batch, metric));
    CREATE TABLE IF NOT EXISTS runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT, batch TEXT, started_at TEXT,
        status TEXT, rows INTEGER, duration_s REAL, model_version TEXT,
        message TEXT);
    CREATE TABLE IF NOT EXISTS batch_features (
        batch TEXT, {ID_COL} INTEGER,
        {', '.join(f'{name} REAL' for name in NEW_FEATURES)},
        PRIMARY KEY (batch, {ID_COL}));
    CREATE TABLE IF NOT EXISTS quality_reports (
        run_id INTEGER PRIMARY KEY REFERENCES runs(run_id), report_json TEXT NOT NULL);
    """)


def clear_batch_snapshot(con, batch: str) -> None:
    for table in ("raw_data", "batch_features", "predictions", "metrics_history"):
        con.execute(f"DELETE FROM {table} WHERE batch = ?", (batch,))


def save_features(con, df: pd.DataFrame, batch: str) -> None:
    columns = [ID_COL] + NEW_FEATURES
    placeholders = ", ".join("?" * (len(columns) + 1))
    con.executemany(
        f"INSERT INTO batch_features (batch, {', '.join(columns)}) VALUES ({placeholders})",
        ((batch, *row) for row in df[columns].itertuples(index=False, name=None)))


def save_raw(con, df: pd.DataFrame, batch: str) -> None:
    """Принятые записи порции (перезапись без дубликатов)."""
    data = df.reindex(columns=RAW_COLS).assign(batch=batch)
    placeholders = ", ".join("?" * (len(RAW_COLS) + 1))
    con.executemany(
        f"INSERT OR REPLACE INTO raw_data (batch, {', '.join(RAW_COLS)}) "
        f"VALUES ({placeholders})",
        data[["batch"] + RAW_COLS].itertuples(index=False, name=None))


def save_predictions(con, batch: str, ids, proba, at_risk, version: str) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO predictions "
        "(batch, ID, probability, at_risk, model_version) VALUES (?, ?, ?, ?, ?)",
        [(batch, int(i), float(p), int(a), version)
         for i, p, a in zip(ids, proba, at_risk)])


def save_metrics(con, batch: str, metrics: dict, processed_at: str) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO metrics_history "
        "(batch, processed_at, metric, value) VALUES (?, ?, ?, ?)",
        [(batch, processed_at, k, float(v)) for k, v in metrics.items()])


def log_run(con, batch: str, started_at: str, status: str, rows: int,
            duration_s: float, version: str, message: str, quality_report: dict) -> int:
    cur = con.execute(
        "INSERT INTO runs (batch, started_at, status, rows, duration_s, "
        "model_version, message) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (batch, started_at, status, rows, duration_s, version, message))
    con.execute("INSERT INTO quality_reports (run_id, report_json) VALUES (?, ?)",
                (cur.lastrowid, json.dumps(quality_report, ensure_ascii=False)))
    return cur.lastrowid


def metrics_table(con) -> pd.DataFrame:
    """История показателей: порции x показатели (значения)."""
    return pd.read_sql("SELECT batch, processed_at, metric, value "
                       "FROM metrics_history ORDER BY rowid",
                       con).pivot(index="batch", columns="metric",
                                  values="value")


def latest_metrics(con) -> dict | None:
    hist = metrics_table(con)
    return None if hist.empty else hist.iloc[-1].to_dict()


def previous_metrics(con) -> dict | None:
    hist = metrics_table(con)
    return None if len(hist) < 2 else hist.iloc[-2].to_dict()


def runs_table(con) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM runs ORDER BY run_id", con)
