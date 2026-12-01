# Python 3.11 | Pipeline Automatizado de Reentrenamiento Semanal (MLOps)
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import sys
from typing import Dict, Optional

# Garantizar resolución de paquetes desde la raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import (
    ARTIFACTS_DIR,
    BACKUPS_DIR,
    DATASET_PATH,
    PROPHET_MODELS_DIR,
)
from src.etl.extract_data import (
    AgroDataExtractor,
    classify_suitability,
    compute_fertility_index,
)
from src.models.feedback_store import FeedbackStore
from src.models.prophet_agent import ProphetForecastAgent
from src.models.train_pipeline import AgroTrainingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | weekly-retrainer | %(message)s",
)
logger = logging.getLogger("weekly-retrainer")

LOCK_FILE = ARTIFACTS_DIR / ".retrain.lock"
AUDIT_LOG_PATH = ARTIFACTS_DIR / "retrain_history.jsonl"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class WeeklyModelRetrainer:
    """
    Orquestador MLOps semanal con tolerancia a fallos:
    - Respaldo previo a cada reentrenamiento.
    - Ingesta actualizada hasta el año en curso.
    - Validación por compuertas de calidad (Quality Gates) con rollback automático.
    """

    def __init__(
        self,
        max_rmse: float = 0.085,
        min_r2: float = 0.70,
        epochs: int = 35,
        store: FeedbackStore | None = None,
    ) -> None:
        self.max_rmse = max_rmse
        self.min_r2 = min_r2
        self.epochs = epochs
        self.store = store or FeedbackStore()

    def _create_backup(self) -> Path:
        timestamp = _utc_now().strftime("%Y%m%d_%H%M%S")
        backup_path = BACKUPS_DIR / f"backup_{timestamp}"
        backup_path.mkdir(parents=True, exist_ok=True)

        if ARTIFACTS_DIR.exists():
            for item in ARTIFACTS_DIR.iterdir():
                if item.name in ("backups", ".retrain.lock"):
                    continue
                dest = backup_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dest)

        # Limpiar respaldos antiguos conservando solo los últimos 4
        if BACKUPS_DIR.exists():
            all_backups = sorted(BACKUPS_DIR.glob("backup_*"))
            for old_bk in all_backups[:-4]:
                shutil.rmtree(old_bk, ignore_errors=True)

        logger.info("Respaldo preventivo creado en %s", backup_path)
        return backup_path

    def _restore_backup(self, backup_path: Optional[Path]) -> None:
        if backup_path is None or not backup_path.exists():
            logger.warning("No hay respaldo disponible para ejecutar rollback.")
            return

        logger.warning("Ejecutando ROLLBACK desde %s...", backup_path)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

        # Limpiar artefactos actuales (excepto backups y lock) para no dejar restos parciales
        for item in ARTIFACTS_DIR.iterdir():
            if item.name in ("backups", ".retrain.lock"):
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)

        for item in backup_path.iterdir():
            dest = ARTIFACTS_DIR / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

        logger.info("Rollback completado. Artefactos previos restaurados.")

    def _release_lock(self) -> None:
        try:
            LOCK_FILE.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("No se pudo eliminar el archivo de bloqueo %s: %s", LOCK_FILE, exc)

    def execute(self) -> Dict[str, object]:
        if LOCK_FILE.exists():
            raise RuntimeError(
                f"Ya existe un proceso de reentrenamiento en curso ({LOCK_FILE})."
            )

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        now_utc = _utc_now()
        LOCK_FILE.write_text(now_utc.isoformat(), encoding="utf-8")
        backup_dir: Optional[Path] = None

        try:
            backup_dir = self._create_backup()
            current_year = now_utc.year

            # 1. Extraer datos actualizados incluyendo observaciones del año en curso
            extractor = AgroDataExtractor()
            if extractor.connector.initialize(interactive_fallback=False):
                df = extractor._extract_from_gee(start_year=2020, end_year=current_year)
            else:
                df = extractor._generate_calibrated_llanos_dataset(
                    start_year=2020,
                    end_year=current_year,
                    seed=int(now_utc.strftime("%Y%W")),
                )

            if df.empty:
                raise ValueError("El dataset extraído está vacío; se cancela el reentrenamiento.")

            df["ifa"] = compute_fertility_index(
                ndvi=df["ndvi"].to_numpy(),
                ndwi=df["ndwi"].to_numpy(),
                soc_g_kg=df["soc_g_kg"].to_numpy(),
                ph_suelo=df["ph_suelo"].to_numpy(),
                lst_c=df["lst_c"].to_numpy(),
                precip_mm=df["precip_mm"].to_numpy(),
            )
            df["aptitud_siembra"] = df["ifa"].apply(classify_suitability)

            DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(DATASET_PATH, index=False)
            logger.info("Dataset actualizado con %d registros hasta %d.", len(df), current_year)

            # 2. Inyectar feedback de campo y reentrenar SARIMA + AgroLSTM + HybridFertilityMLP
            feedback_rows = self.store.to_training_rows()
            feedback_ids = [str(row["_feedback_id"]) for row in feedback_rows if row.get("_feedback_id")]
            metrics = AgroTrainingPipeline(epochs=self.epochs).run(
                force_etl=False, feedback_rows=feedback_rows
            )

            # 3. Reentrenar y serializar el Agente Prophet
            prophet_agent = ProphetForecastAgent(models_dir=PROPHET_MODELS_DIR)
            prophet_agent.fit_and_serialize(df, horizon_days=730)
            probe = prophet_agent.predict_exact_date("Portuguesa", f"{current_year + 1}-05-15")

            # 4. Compuertas de Calidad (Quality Gates)
            if metrics["val_rmse"] > self.max_rmse or metrics["val_r2"] < self.min_r2:
                raise ValueError(
                    f"Métricas fuera de umbral permitido: {metrics} "
                    f"(requerido RMSE <= {self.max_rmse}, R2 >= {self.min_r2})"
                )

            retrain_id = _utc_now().strftime("%Y%m%dT%H%M%SZ")
            audit_record: Dict[str, object] = {
                "timestamp_utc": _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "retrain_id": retrain_id,
                "status": "SUCCESS",
                "registros_entrenamiento": len(df),
                "metricas_dl": metrics,
                "feedback_consumido": len(feedback_ids),
                "verificacion_prophet": {
                    "fecha": probe["fecha_consultada"],
                    "ifa_portuguesa": probe["pronostico"]["ifa"]["valor"],
                },
            }
            with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as log_f:
                log_f.write(json.dumps(audit_record, ensure_ascii=False) + "\n")

            consumidas = self.store.mark_consumed(feedback_ids, retrain_id)
            if consumidas != len(feedback_ids):
                logger.warning("Se consumieron %d/%d muestras de feedback.", consumidas, len(feedback_ids))

            logger.info("Reentrenamiento semanal exitoso: %s", audit_record)
            return audit_record

        except Exception as exc:
            logger.error("Fallo crítico durante reentrenamiento semanal: %s", exc)
            self._restore_backup(backup_dir)
            raise
        finally:
            self._release_lock()


if __name__ == "__main__":
    WeeklyModelRetrainer().execute()