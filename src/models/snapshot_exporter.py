# Python 3.11 | Exportador de estado previo al reentrenamiento
"""Genera un ZIP con datos, feedback, historial y huella de los artefactos.

Se usa desde el dashboard para poder descargar el estado exacto antes de
disparar un reentrenamiento y compararlo con el estado posterior.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from config.settings import (
    ARTIFACTS_DIR,
    DATASET_PATH,
    LSTM_MODEL_PATH,
    MLP_MODEL_PATH,
    PROPHET_MODELS_DIR,
    RESULTS_CSV_PATH,
    SARIMA_FORECAST_PATH,
    SCALER_PATH,
)
from src.models.auto_learning import get_auto_learner
from src.models.feedback_store import FEEDBACK_PATH
from scripts.retrain_weekly import AUDIT_LOG_PATH

SNAPSHOT_DIR = Path(tempfile.gettempdir()) / "agromuronto_snapshots"


def _file_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"archivo": path.name, "presente": False}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stat = path.stat()
    return {
        "archivo": path.name,
        "presente": True,
        "size_bytes": stat.st_size,
        "sha256": digest,
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }


def build_pre_retrain_snapshot() -> Path:
    """Crea y devuelve la ruta del ZIP con el estado actual (antes de entrenar)."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_path = SNAPSHOT_DIR / f"snapshot_pre_retrain_{stamp}.zip"

    data_files = [
        (DATASET_PATH, "dataset_agromuronto_geo.csv"),
        (RESULTS_CSV_PATH, "resultados_agromuronto_completo.csv"),
        (SARIMA_FORECAST_PATH, "sarima_pronosticos.json"),
        (FEEDBACK_PATH, "user_feedback.jsonl"),
        (AUDIT_LOG_PATH, "retrain_history.jsonl"),
    ]
    manifest_files = [
        LSTM_MODEL_PATH,
        MLP_MODEL_PATH,
        SCALER_PATH,
        SARIMA_FORECAST_PATH,
    ]
    if PROPHET_MODELS_DIR.exists():
        manifest_files.extend(sorted(PROPHET_MODELS_DIR.glob("*.json")))

    manifest: dict[str, Any] = {
        "snapshot_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tipo": "PRE_REENTRENAMIENTO",
        "estado_autoaprendizaje": get_auto_learner().status(),
        "artefactos": [_file_info(p) for p in manifest_files],
        "archivos_incluidos": [],
        "archivos_ausentes": [],
    }

    with ZipFile(out_path, "w", compression=ZIP_DEFLATED) as zf:
        for source, arcname in data_files:
            if source.exists():
                zf.write(source, arcname=arcname)
                manifest["archivos_incluidos"].append(arcname)
            else:
                manifest["archivos_ausentes"].append(arcname)

        zf.writestr(
            "artifacts_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )
        zf.writestr(
            "README_SNAPSHOT.txt",
            "Snapshot PRE-reentrenamiento de AgroMüröntö\n"
            "==========================================\n\n"
            "Contenido:\n"
            "- dataset_agromuronto_geo.csv: dataset usado por el pipeline.\n"
            "- resultados_agromuronto_completo.csv: tabla georreferenciada de resultados.\n"
            "- sarima_pronosticos.json: series y pronósticos SARIMA.\n"
            "- user_feedback.jsonl: muestras de campo pendientes/consumidas.\n"
            "- retrain_history.jsonl: auditoría histórica de reentrenamientos.\n"
            "- artifacts_manifest.json: hashes, tamaños y estado del autoaprendizaje.\n\n"
            "Genéralo antes de pulsar 'Reentrenar ahora' para poder comparar el antes y el después.\n",
        )

    # Conservar solo los 10 snapshots más recientes
    snapshots = sorted(SNAPSHOT_DIR.glob("snapshot_pre_retrain_*.zip"))
    for old in snapshots[:-10]:
        old.unlink(missing_ok=True)

    return out_path
