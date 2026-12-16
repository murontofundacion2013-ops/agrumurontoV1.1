# Python 3.11 | Pruebas del circuito de autoaprendizaje
import json
from pathlib import Path

from config.settings import AGRO_CONFIG
from src.models.auto_learning import AutoLearningScheduler
from src.models.feedback_store import (
    CLASS_IFA_REFERENCE,
    FeedbackStore,
    resolve_class_label,
)

CLASE_III = "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)"
CLASE_II = "Apta (Clase II - Manejo Estándar)"


def _sample() -> dict:
    return {
        "parametros": {
            "lat": 9.3303,
            "lon": -69.1194,
            "ndvi": 0.68,
            "evi": 0.5,
            "ndwi": 0.22,
            "lst_c": 28.5,
            "precip_mm": 165.0,
            "soc_g_kg": 22.5,
            "ph_suelo": 6.2,
            "cic_cmol_kg": 21.0,
            "delta_temp_c": 0.0,
            "delta_precip_pct": 0.0,
        },
        "prediccion": {"ifa": 0.49, "clase": CLASE_III, "probabilidades": {}},
        "clase_confirmada": "Confirmar predicción",
        "nota": "verificación de campo",
    }


def test_feedback_store_roundtrip(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    first = store.add(_sample())
    second = store.add({**_sample(), "clase_confirmada": "Clase II (Apta)"})

    assert store.count_pending() == 2
    rows = store.to_training_rows()
    assert len(rows) == 2
    # Confirmar conserva el IFA predicho; corregir usa el valor representativo
    assert rows[0]["ifa"] == 0.49
    assert rows[0]["aptitud_siembra"] == CLASE_III
    assert rows[1]["ifa"] == CLASS_IFA_REFERENCE[CLASE_II]
    assert rows[1]["aptitud_siembra"] == CLASE_II
    assert rows[0]["_feedback"] is True

    # Compatibilidad contractual con el pipeline
    required = {"fecha", "municipio", "estado", "ifa", "aptitud_siembra"} | set(
        AGRO_CONFIG.feature_columns
    )
    assert required.issubset(rows[0].keys())

    assert store.mark_consumed([first["id"]], "retrain_test") == 1
    assert store.count_pending() == 1
    persisted = json.loads((tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert persisted["consumed"] is True
    assert persisted["consumed_by"] == "retrain_test"


def test_resolve_class_label() -> None:
    assert resolve_class_label("Confirmar predicción", CLASE_III) == CLASE_III
    assert resolve_class_label("Clase I (Muy Apta)", CLASE_III) == (
        "Muy Apta (Clase I - Alto Rendimiento)"
    )


class _FakeRetrainer:
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, ingesta_ya_realizada: bool = False) -> dict:
        self.calls += 1
        return {"status": "SUCCESS", "retrain_id": "fake"}


def test_scheduler_dispara_por_feedback(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    store.add(_sample())
    retrainer = _FakeRetrainer()
    audit = tmp_path / "audit.jsonl"
    audit.write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-11-30T00:00:00Z",
                "status": "SUCCESS",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    scheduler = AutoLearningScheduler(
        store=store,
        retrainer=retrainer,
        min_feedback=1,
        max_age_days=999,
        audit_path=audit,
    )
    assert scheduler.status()["due"] is True
    assert scheduler.run_once()["status"] == "SUCCESS"
    assert retrainer.calls == 1


def test_scheduler_no_dispara_sin_condicion(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    retrainer = _FakeRetrainer()
    audit = tmp_path / "audit.jsonl"
    audit.write_text(
        json.dumps({"timestamp_utc": "2026-12-01T00:00:00Z", "status": "SUCCESS"}) + "\n",
        encoding="utf-8",
    )
    scheduler = AutoLearningScheduler(
        store=store,
        retrainer=retrainer,
        min_feedback=20,
        max_age_days=30,
        audit_path=audit,
    )
    status = scheduler.status()
    assert status["due"] is False
    assert status["pending_feedback"] == 0
    assert scheduler.run_once() is None
    assert retrainer.calls == 0
