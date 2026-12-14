# Python 3.10+ | Configuración centralizada e inmutable del dominio AgroMüröntö IA
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"

# Asegurar existencia de directorios críticos en tiempo de importación
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH: Path = DATA_PROCESSED_DIR / "dataset_agromuronto_geo.csv"
SARIMA_FORECAST_PATH: Path = ARTIFACTS_DIR / "sarima_pronosticos.json"
LSTM_MODEL_PATH: Path = ARTIFACTS_DIR / "lstm_agromuronto.pth"
MLP_MODEL_PATH: Path = ARTIFACTS_DIR / "mlp_agromuronto.pth"
SCALER_PATH: Path = ARTIFACTS_DIR / "scaler_agromuronto.pkl"
RESULTS_CSV_PATH: Path = ARTIFACTS_DIR / "resultados_agromuronto_completo.csv"
# Python 3.11 | Rutas para el Agente Prophet y respaldos de reentrenamiento semanal
PROPHET_MODELS_DIR: Path = ARTIFACTS_DIR / "prophet_models"
PROPHET_FORECAST_PATH: Path = ARTIFACTS_DIR / "prophet_pronosticos.json"
BACKUPS_DIR: Path = ARTIFACTS_DIR / "backups"
FAO_CROPS_CONFIG_PATH: Path = BASE_DIR / "config" / "fao_crops_config.json"
VERIFIED_SOURCES_PATH: Path = BASE_DIR / "config" / "verified_sources.json"

PROPHET_MODELS_DIR.mkdir(parents=True, exist_ok=True)
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)

@dataclass(frozen=True)
class GeoRegionConfig:
    """Delimitación espacial y nodos representativos de Guárico y Portuguesa."""
    states: Tuple[str, ...] = ("Guárico", "Portuguesa")
    # Bounding box combinado: [min_lon, min_lat, max_lon, max_lat]
    bbox: Tuple[float, float, float, float] = (-70.25, 7.60, -64.70, 10.05)
    map_center: Tuple[float, float] = (8.95, -67.85)
    default_zoom: int = 7

    # Nodos municipales clave con perfiles edafoclimáticos reales de los Llanos
    municipalities: List[Dict[str, object]] = field(default_factory=lambda: [
        # Estado Guárico (Llanos Centrales)
        {"estado": "Guárico", "municipio": "Calabozo (Miranda)", "lat": 8.9242, "lon": -67.4293, "vocacion": "Arroz bajo riego / Maíz"},
        {"estado": "Guárico", "municipio": "Valle de la Pascua (Infante)", "lat": 9.2155, "lon": -66.0073, "vocacion": "Maíz blanco / Sorgo"},
        {"estado": "Guárico", "municipio": "San Juan de los Morros (Roscio)", "lat": 9.9115, "lon": -67.3538, "vocacion": "Hortalizas / Piedemonte"},
        {"estado": "Guárico", "municipio": "Zaraza (Pedro Zaraza)", "lat": 9.3503, "lon": -65.3245, "vocacion": "Cereales / Ganadería doble propósito"},
        {"estado": "Guárico", "municipio": "El Sombrero (Mellado)", "lat": 9.3833, "lon": -67.0667, "vocacion": "Maíz / Cebolla / Tomate"},
        {"estado": "Guárico", "municipio": "Camaguán (Esteros)", "lat": 8.1086, "lon": -67.6078, "vocacion": "Arroz inundable / Pasturas"},
        {"estado": "Guárico", "municipio": "Tucupido (Ribas)", "lat": 9.2869, "lon": -65.7747, "vocacion": "Sorgo / Maíz amarillo"},
        {"estado": "Guárico", "municipio": "Altagracia de Orituco (Monagas)", "lat": 9.8601, "lon": -66.3814, "vocacion": "Cacao / Café / Frutales"},
        # Estado Portuguesa (Llanos Occidentales - El Granero de Venezuela)
        {"estado": "Portuguesa", "municipio": "Acarigua (Páez)", "lat": 9.5545, "lon": -69.1956, "vocacion": "Maíz / Arroz / Caña de azúcar"},
        {"estado": "Portuguesa", "municipio": "Araure", "lat": 9.5814, "lon": -69.2385, "vocacion": "Maíz / Sorgo / Girasol"},
        {"estado": "Portuguesa", "municipio": "Villa Bruzual (Turén)", "lat": 9.3303, "lon": -69.1194, "vocacion": "Maíz / Ajonjolí / Frijol"},
        {"estado": "Portuguesa", "municipio": "Guanare", "lat": 9.0418, "lon": -69.7421, "vocacion": "Arroz / Caña de azúcar / Maíz"},
        {"estado": "Portuguesa", "municipio": "Ospino", "lat": 9.2981, "lon": -69.4522, "vocacion": "Café (zona alta) / Maíz (llano)"},
        {"estado": "Portuguesa", "municipio": "Guanarito", "lat": 8.6989, "lon": -69.2053, "vocacion": "Arroz / Ganadería / Leguminosas"},
        {"estado": "Portuguesa", "municipio": "Biscucuy (Sucre)", "lat": 9.3586, "lon": -69.9822, "vocacion": "Café de altura / Cambur"},
        {"estado": "Portuguesa", "municipio": "Agua Blanca", "lat": 9.6647, "lon": -69.1086, "vocacion": "Caña de azúcar / Arroz"},
    ])


@dataclass(frozen=True)
class AgronomicThresholds:
    """Umbrales agronómicos para clasificación de aptitud e impacto climático."""
    ifa_muy_alta: float = 0.75
    ifa_alta: float = 0.60
    ifa_moderada: float = 0.42
    # Pesos del Índice de Fertilidad Agronómica (IFA)
    weights: Dict[str, float] = field(default_factory=lambda: {
        "ndvi": 0.25,
        "ndwi": 0.20,
        "soc": 0.25,
        "ph": 0.15,
        "clim": 0.15,
    })
    # Hiperparámetros de modelos
    sequence_length: int = 12  # Ventana de 12 meses para AgroLSTM
    forecast_horizon: int = 24  # Pronóstico a 24 meses con SARIMA
    feature_columns: Tuple[str, ...] = (
        "lat", "lon", "ndvi", "evi", "ndwi", "lst_c",
        "precip_mm", "soc_g_kg", "ph_suelo", "cic_cmol_kg"
    )


GEO_CONFIG = GeoRegionConfig()
AGRO_CONFIG = AgronomicThresholds()