import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import INCOMING_DIR  # noqa: E402
from features import NEW_FEATURES  # noqa: E402
from process_batch import process_batch  # noqa: E402
import retrain  # noqa: E402


def test_batch_snapshot_and_quality_reports(tmp_path):
    source = pd.read_csv(INCOMING_DIR / "batch_01.csv").head(20)
    batch = tmp_path / "batch_01.csv"
    db = tmp_path / "results.db"
    source.to_csv(batch, index=False)
    assert process_batch(batch, db)["status"] == "ok"

    # A shorter replacement can arrive before its target column is available.
    source.head(5).drop(columns="dpnm").to_csv(batch, index=False)
    assert process_batch(batch, db)["status"] == "ok"

    source.drop(columns="ID").assign(LIMIT_BAL="invalid").to_csv(batch, index=False)
    assert process_batch(batch, db)["status"] == "rejected"

    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT COUNT(*) FROM raw_data WHERE dpnm IS NULL").fetchone()[0] == 5
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 5
        assert con.execute("SELECT COUNT(*) FROM batch_features").fetchone()[0] == 5
        assert con.execute("SELECT COUNT(*) FROM metrics_history WHERE metric='roc_auc'").fetchone()[0] == 0
        columns = {row[1] for row in con.execute("PRAGMA table_info(batch_features)")}
        assert set(NEW_FEATURES) <= columns
        report_rows = con.execute(
            "SELECT status, report_json FROM runs JOIN quality_reports USING (run_id) "
            "ORDER BY run_id"
        ).fetchall()

    assert [status for status, _ in report_rows] == ["ok", "ok", "rejected"]
    assert all(len(json.loads(report)["checks"]) == 10 for _, report in report_rows)
    assert json.loads(report_rows[-1][1])["failed"][0].startswith("Q2")


def test_rollback_updates_model_pointer(tmp_path, monkeypatch):
    pointer = tmp_path / "current.json"
    pointer.write_text(
        json.dumps({"version": "v2", "model_file": "model_v2.joblib", "threshold": 0.25}),
        encoding="utf-8",
    )
    (tmp_path / "model_v1.joblib").touch()
    monkeypatch.setattr(retrain, "CURRENT_MODEL", pointer)
    monkeypatch.setattr(retrain, "MODELS_DIR", tmp_path)

    retrain.rollback("v1")

    assert json.loads(pointer.read_text(encoding="utf-8")) == {
        "version": "v1", "model_file": "model_v1.joblib", "threshold": 0.25, "previous": "v2"
    }
