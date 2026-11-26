# Python 3.10+ | Punto de entrada principal para Google Cloud Run (Puerto 7860)
import logging
import os

from config.settings import (
    LSTM_MODEL_PATH,
    MLP_MODEL_PATH,
    RESULTS_CSV_PATH,
    SARIMA_FORECAST_PATH,
    SCALER_PATH,
)
from src.models.train_pipeline import AgroTrainingPipeline
from src.ui.dashboard import create_gradio_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromuronto-cloud-app")


def ensure_artifacts_ready() -> None:
    """
    Garantiza resiliencia en arranque: si la imagen Docker o entorno local no
    contiene aún los artefactos pre-entrenados, ejecuta el pipeline secuencial.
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
    
    else:
        logger.info("Artefactos verificados exitosamente en memoria/disco.")


if __name__ == "__main__":
    ensure_artifacts_ready()
    port = int(os.getenv("PORT", "7860"))
    app = create_gradio_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        show_error=True,
    )