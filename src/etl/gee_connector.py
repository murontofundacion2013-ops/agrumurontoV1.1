# Python 3.10+ | EarthEngine-API >= 0.1.390
import json
import logging
import os
from typing import Optional
import ee

logger = logging.getLogger(__name__)


class GEEConnector:
    """
    Gestiona la autenticación dual con Google Earth Engine (SRP):
    1. Producción (Google Cloud Run): Cuenta de Servicio vía variable de entorno
       GEE_SERVICE_ACCOUNT_JSON o archivo JSON de credenciales.
    2. Investigación / Desarrollo (Colab / Local): Autenticación interactiva OAuth
       o credenciales por defecto de gcloud.
    """

    def __init__(self, project_id: Optional[str] = None) -> None:
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "agromuronto-ia-prod")
        self._initialized: bool = False

    @property
    def is_connected(self) -> bool:
        return self._initialized

    def initialize(self, interactive_fallback: bool = False) -> bool:
        """
        Inicializa la sesión de Earth Engine de forma segura sin lanzar excepciones
        no controladas si el entorno carece de credenciales (ej. contenedores offline).
        """
        if self._initialized:
            return True

        # Estrategia 1: Cuenta de Servicio en variable de entorno JSON (Cloud Run Secret Manager)
        sa_json_str = os.getenv("GEE_SERVICE_ACCOUNT_JSON")
        if sa_json_str:
            try:
                sa_info = json.loads(sa_json_str)
                credentials = ee.ServiceAccountCredentials(
                    email=sa_info["client_email"],
                    key_data=sa_json_str,
                )
                ee.Initialize(credentials=credentials, project=self.project_id)
                self._initialized = True
                logger.info("GEE inicializado exitosamente mediante GEE_SERVICE_ACCOUNT_JSON.")
                return True
            except Exception as exc:
                logger.warning("Fallo al autenticar GEE con JSON en entorno: %s", exc)

        # Estrategia 2: Archivo de llave de Cuenta de Servicio (GOOGLE_APPLICATION_CREDENTIALS)
        sa_key_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if sa_key_path and os.path.exists(sa_key_path):
            try:
                with open(sa_key_path, "r", encoding="utf-8") as f:
                    sa_info = json.load(f)
                credentials = ee.ServiceAccountCredentials(
                    email=sa_info["client_email"],
                    key_file=sa_key_path,
                )
                ee.Initialize(credentials=credentials, project=self.project_id)
                self._initialized = True
                logger.info("GEE inicializado mediante archivo Service Account: %s", sa_key_path)
                return True
            except Exception as exc:
                logger.warning("Fallo al autenticar GEE con archivo de credenciales: %s", exc)

        # Estrategia 3: Entorno Google Colab o credenciales locales preexistentes
        try:
            ee.Initialize(project=self.project_id)
            self._initialized = True
            logger.info("GEE inicializado con credenciales por defecto del entorno.")
            return True
        except Exception as exc:
            if interactive_fallback:
                try:
                    ee.Authenticate()
                    ee.Initialize(project=self.project_id)
                    self._initialized = True
                    logger.info("GEE inicializado tras flujo interactivo OAuth.")
                    return True
                except Exception as auth_exc:
                    logger.error("Fallo en autenticación interactiva GEE: %s", auth_exc)
            else:
                logger.info(
                    "GEE no disponible en este entorno (%s). Se habilitará modo respaldo.",
                    exc,
                )

        self._initialized = False
        return False