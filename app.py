# Python 3.10+ | Punto de entrada principal para Google Cloud Run (Puerto 7860)
import hmac
import json
import logging
import os
from datetime import datetime, timezone

from fastapi import Header, HTTPException

from config.settings import (
    LSTM_MODEL_PATH,
    MLP_MODEL_PATH,
    RESULTS_CSV_PATH,
    SARIMA_FORECAST_PATH,
    SCALER_PATH,
)
from scripts.retrain_weekly import AUDIT_LOG_PATH
from src.models.ai_data_harvester import AgroResearchAIAgent, llm_providers_disponibles
from src.models.auto_learning import get_auto_learner
from src.models.train_pipeline import AgroTrainingPipeline
from src.ui.dashboard import create_gradio_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromuronto-cloud-app")


def ensure_artifacts_ready() -> bool:
    """
    Garantiza resiliencia en arranque: si la imagen Docker o entorno local no
    contiene aún los artefactos pre-entrenados, ejecuta el pipeline secuencial.
    Devuelve True si se entrenó (y deja constancia en la auditoría).
    """
    required_files = [
        SARIMA_FORECAST_PATH,
        LSTM_MODEL_PATH,
        MLP_MODEL_PATH,
        SCALER_PATH,
        RESULTS_CSV_PATH,
    ]
    if not all(path.exists() for path in required_files):
        logger.warning("Artefactos faltantes detectados. Ejecutando entrenamiento inicial...")
        AgroTrainingPipeline(epochs=25).run(force_etl=False)
        AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "SUCCESS",
            "origen": "arranque_inicial",
            "registros_entrenamiento": 0,
        }
        with AUDIT_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True

    logger.info("Artefactos verificados exitosamente en memoria/disco.")
    return False


if __name__ == "__main__":
    ensure_artifacts_ready()
    port = int(os.getenv("PORT", "7860"))
    app = create_gradio_app()

    auto_learner = get_auto_learner()
    auto_learner.retrainer.harvester = AgroResearchAIAgent()
    if os.getenv("AGRO_AUTO_LEARN", "1").strip().lower() not in {"0", "false", "no", "off"}:
        auto_learner.start()
        logger.info("Autoaprendizaje activo: %s", auto_learner.status())
    else:
        logger.info("Autoaprendizaje desactivado por AGRO_AUTO_LEARN.")

    @app.app.get("/health")
    async def health():
        return {
            "status": "ok",
            "auto_learn": True,
            "llm": llm_providers_disponibles(),
        }

    admin_token = os.getenv("AGRO_ADMIN_TOKEN", "")
    if admin_token:

        def _verify_admin(x_admin_token: str) -> None:
            if not hmac.compare_digest(x_admin_token, admin_token):
                raise HTTPException(status_code=401, detail="Token de administrador inválido")

        @app.app.post("/admin/retrain")
        async def admin_retrain(x_admin_token: str = Header(default="")):
            """Disparo manual para Cloud Scheduler o management manual."""
            _verify_admin(x_admin_token)
            return auto_learner.run_once(force=True) or {
                "status": "SKIPPED",
                "reason": "reentrenamiento en curso",
            }

        @app.app.get("/admin/auto-learn-status")
        async def admin_auto_learn_status(x_admin_token: str = Header(default="")):
            _verify_admin(x_admin_token)
            return auto_learner.status()
    else:
        logger.warning("AGRO_ADMIN_TOKEN no configurado: endpoints /admin/* deshabilitados")

    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
    )