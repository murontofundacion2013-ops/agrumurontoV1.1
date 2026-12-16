# Python 3.11 | Pipeline Automatizado de Reentrenamiento Semanal (MLOps)
from datetime import datetime, timezone
import json
import torch  # primero: evita conflictos de DLL en Windows con pandas/pyarrow
import pandas as pd
import logging
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Optional

# Garantizar resolución de paquetes desde la raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import (
    ARTIFACTS_DIR,
    BACKUPS_DIR,
    DATASET_PATH,
    GEO_CONFIG,
    PROPHET_MODELS_DIR,
)
from src.etl.extract_data import (
    AgroDataExtractor,
    classify_suitability,
    compute_fertility_index,
)
from src.models.ai_data_harvester import MASTER_PATH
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


def _score_modelo(metricas: Dict[str, Any]) -> float:
    """Puntaje único champion/challenger: R² penalizado por RMSE."""
    try:
        return round(float(metricas["val_r2"]) - float(metricas["val_rmse"]), 4)
    except (KeyError, TypeError, ValueError):
        return 0.0


def _mejor_score_anterior() -> float | None:
    if not AUDIT_LOG_PATH.exists():
        return None
    mejor: float | None = None
    for line in AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") != "SUCCESS":
            continue
        score = _score_modelo(record.get("metricas_dl", {}))
        if mejor is None or score > mejor:
            mejor = score
    return mejor


def cargar_observaciones_reales() -> pd.DataFrame:
    """Convierte el maestro del agente IA a filas compatibles con el dataset."""
    if not MASTER_PATH.exists():
        return pd.DataFrame()
    try:
        real = pd.read_parquet(MASTER_PATH)
    except Exception as exc:
        logger.warning("No se pudo leer historical_master: %s", exc)
        return pd.DataFrame()

    origen = {
        "fecha": "fecha_observacion",
        "ph_suelo": "ph",
        "lat": "lat", "lon": "lon", "ndvi": "ndvi", "evi": "evi",
        "ndwi": "ndwi", "lst_c": "lst_c", "precip_mm": "precip_mm",
        "soc_g_kg": "soc_g_kg", "cic_cmol_kg": "cic_cmol_kg",
    }
    if not set(origen.values()).issubset(real.columns):
        return pd.DataFrame()

    salida = real[list(origen.values())].rename(columns={v: k for k, v in origen.items()}).copy()
    # Las filas de NOAA solo aportan ONI (NDVI/lluvia = 0): son contexto climático,
    # no observaciones edafoclimáticas válidas para entrenar la red.
    for columna in ("ndvi", "precip_mm", "soc_g_kg", "ph_suelo"):
        salida[columna] = pd.to_numeric(salida[columna], errors="coerce")
    salida = salida[
        (salida["ndvi"] > 0) & (salida["precip_mm"] > 0) & (salida["soc_g_kg"] > 0)
    ].copy()
    salida["fecha"] = pd.to_datetime(salida["fecha"], errors="coerce")
    salida = salida.dropna(subset=["fecha"])
    salida["anio"] = salida["fecha"].dt.year
    salida["mes"] = salida["fecha"].dt.month
    salida["fecha"] = salida["fecha"].dt.strftime("%Y-%m-%d")
    return salida


def deduplicar_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Evita que las observaciones reales se acumulen en cada ciclo semanal."""
    claves = [c for c in ("fecha", "lat", "lon", "municipio") if c in df.columns]
    if not claves:
        return df
    return df.drop_duplicates(subset=claves, keep="last").reset_index(drop=True)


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
        harvester: Any | None = None,
    ) -> None:
        self.max_rmse = max_rmse
        self.min_r2 = min_r2
        self.epochs = epochs
        self.store = store or FeedbackStore()
        self.harvester = harvester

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

    def execute(self, ingesta_ya_realizada: bool = False) -> Dict[str, object]:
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

            # 1. Dataset base local (rápido). La extracción GEE directa hace ~1300
            #    getInfo secuenciales y bloquea el ciclo semanal: se usan los datos
            #    reales ya consolidados por el agente IA en historical_master.parquet.
            extractor = AgroDataExtractor()
            df = extractor.run(force_refresh=False)
            if df.empty:
                df = extractor._generate_calibrated_llanos_dataset(
                    start_year=2020,
                    end_year=current_year,
                    seed=int(now_utc.strftime("%Y%W")),
                )

            registros_reales = 0
            try:
                real = cargar_observaciones_reales()
                if not real.empty:
                    nodos = [
                        min(
                            GEO_CONFIG.municipalities,
                            key=lambda n: (float(n["lat"]) - float(row.lat)) ** 2
                            + (float(n["lon"]) - float(row.lon)) ** 2,
                        )
                        for row in real.itertuples(index=False)
                    ]
                    real["estado"] = [n["estado"] for n in nodos]
                    real["municipio"] = [n["municipio"] for n in nodos]
                    real["vocacion"] = [n["vocacion"] for n in nodos]
                    df = pd.concat([df, real], ignore_index=True, sort=False)
                    registros_reales = len(real)
            except Exception as exc:
                logger.warning("No se pudo fusionar historical_master: %s", exc)

            if df.empty:
                raise ValueError("El dataset extraído está vacío; se cancela el reentrenamiento.")

            antes = len(df)
            df = deduplicar_dataset(df)
            if len(df) < antes:
                logger.info("Duplicados eliminados del dataset: %d.", antes - len(df))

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

            # 1b. Régimen automático: el agente IA ingiere datos reales de la semana
            # El orquestador puede haberla ejecutado ya en el modo manual.
            ingesta = None
            if self.harvester is not None and not ingesta_ya_realizada:
                try:
                    ingesta = self.harvester.ingesta_incremental(forzar_actualizacion=False)
                    logger.info("Ingesta IA semanal: %s registros reales.", ingesta.registros_nuevos)
                except Exception as exc:
                    logger.warning("Ingesta IA falló; se continúa con el dataset local: %s", exc)

            # 2. Inyectar feedback de campo y reentrenar SARIMA + AgroLSTM + HybridFertilityMLP
            feedback_rows = self.store.to_training_rows()
            feedback_ids = [str(row["_feedback_id"]) for row in feedback_rows if row.get("_feedback_id")]
            feedback_verificado = sum(
                1 for r in self.store.pending() if r.get("validacion_unificada") is True
            )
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

            # 4b. Champion / Challenger: no promover un modelo claramente peor
            score_actual = _score_modelo(metrics)
            mejor_anterior = _mejor_score_anterior()
            if mejor_anterior is not None and score_actual < mejor_anterior - 0.05:
                raise ValueError(
                    f"Challenger rechazado: score {score_actual} < campeón {mejor_anterior} (tolerancia 0.05)"
                )

            retrain_id = _utc_now().strftime("%Y%m%dT%H%M%SZ")
            audit_record: Dict[str, object] = {
                "timestamp_utc": _utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "retrain_id": retrain_id,
                "status": "SUCCESS",
                "registros_entrenamiento": len(df),
                "registros_reales_entrenamiento": registros_reales,
                "metricas_dl": metrics,
                "score_modelo": score_actual,
                "score_campeon_anterior": mejor_anterior,
                "promovido": True,
                "feedback_consumido": len(feedback_ids),
                "feedback_verificado": feedback_verificado,
                "ingesta_ia": ingesta.model_dump() if ingesta is not None else None,
                "ingesta_ya_realizada": bool(ingesta_ya_realizada),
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