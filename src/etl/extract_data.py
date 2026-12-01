# Python 3.10+ | EarthEngine-API >= 0.1.390 | Pandas | NumPy
import logging
from pathlib import Path
from typing import Dict, List, Optional
import ee
import numpy as np
import pandas as pd

from config.settings import AGRO_CONFIG, DATASET_PATH, GEO_CONFIG
from src.etl.gee_connector import GEEConnector

logger = logging.getLogger(__name__)


def compute_fertility_index(
    ndvi: np.ndarray,
    ndwi: np.ndarray,
    soc_g_kg: np.ndarray,
    ph_suelo: np.ndarray,
    lst_c: np.ndarray,
    precip_mm: np.ndarray,
) -> np.ndarray:
    """
    Calcula el Índice de Fertilidad Agronómica (IFA) normalizado en [0, 1].
    Se separa como función pura para garantizar consistencia matemática idéntica
    entre el pipeline ETL y el servicio de inferencia online (< 50 ms).
    """
    w = AGRO_CONFIG.weights
    ndvi_norm = np.clip((ndvi - 0.15) / (0.85 - 0.15), 0.0, 1.0)
    ndwi_norm = np.clip((ndwi + 0.30) / (0.50 + 0.30), 0.0, 1.0)
    soc_norm = np.clip((soc_g_kg - 5.0) / (35.0 - 5.0), 0.0, 1.0)
    ph_norm = np.clip(1.0 - np.abs(ph_suelo - 6.3) / 2.5, 0.0, 1.0)

    temp_score = np.clip(1.0 - np.abs(lst_c - 27.5) / 12.0, 0.0, 1.0)
    rain_score = np.clip(precip_mm / 180.0, 0.0, 1.0)
    clim_norm = 0.5 * temp_score + 0.5 * rain_score

    ifa = (
        w["ndvi"] * ndvi_norm
        + w["ndwi"] * ndwi_norm
        + w["soc"] * soc_norm
        + w["ph"] * ph_norm
        + w["clim"] * clim_norm
    )
    return np.round(np.clip(ifa, 0.0, 1.0), 4)


def classify_suitability(ifa_value: float) -> str:
    """Traduce el valor continuo del IFA a categorías operativas de aptitud."""
    val = float(ifa_value)
    if val >= AGRO_CONFIG.ifa_muy_alta:
        return "Muy Apta (Clase I - Alto Rendimiento)"
    if val >= AGRO_CONFIG.ifa_alta:
        return "Apta (Clase II - Manejo Estándar)"
    if val >= AGRO_CONFIG.ifa_moderada:
        return "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)"
    return "Restringida (Clase IV - Riesgo Edafoclimático)"


class AgroDataExtractor:
    """
    Extrae series mensuales georreferenciadas para Guárico y Portuguesa.
    Combina colecciones GEE (MODIS, CHIRPS, OpenLandMap) o ejecuta síntesis calibrada
    si el entorno no dispone de credenciales GEE activas.
    """

    def __init__(self, connector: Optional[GEEConnector] = None) -> None:
        self.connector = connector or GEEConnector()

    def _extract_from_gee(self, start_year: int = 2020, end_year: int = 2026) -> pd.DataFrame:
        """Consulta colecciones reales en Google Earth Engine reduciendo por buffer de 5 km."""
        if end_year < start_year:
            raise ValueError(f"end_year ({end_year}) no puede ser menor que start_year ({start_year}).")

        records: List[Dict[str, object]] = []
        modis_ndvi = ee.ImageCollection("MODIS/061/MOD13Q1").select(["NDVI", "EVI"])
        modis_lst = ee.ImageCollection("MODIS/061/MOD11A2").select("LST_Day_1km")
        chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
        soc_img = ee.Image("OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02").select("b0")
        ph_img = ee.Image("OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02").select("b0")

        missing_obs = 0

        for node in GEO_CONFIG.municipalities:
            point = ee.Geometry.Point([float(node["lon"]), float(node["lat"])]).buffer(5000)
            soil_stats = (
                soc_img.rename("soc")
                .addBands(ph_img.rename("ph"))
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=point, scale=250)
                .getInfo()
            ) or {}
            soc_val = float(soil_stats.get("soc") if soil_stats.get("soc") is not None else 14.0) * 0.5
            ph_val = float(soil_stats.get("ph") if soil_stats.get("ph") is not None else 58.0) / 10.0

            for year in range(start_year, end_year + 1):
                for month in range(1, 13):
                    start_date = ee.Date.fromYMD(year, month, 1)
                    end_date = start_date.advance(1, "month")

                    veg = (
                        modis_ndvi.filterDate(start_date, end_date)
                        .mean()
                        .reduceRegion(ee.Reducer.mean(), point, 250)
                        .getInfo()
                    ) or {}
                    lst = (
                        modis_lst.filterDate(start_date, end_date)
                        .mean()
                        .reduceRegion(ee.Reducer.mean(), point, 1000)
                        .getInfo()
                    ) or {}
                    rain = (
                        chirps.filterDate(start_date, end_date)
                        .sum()
                        .reduceRegion(ee.Reducer.mean(), point, 5000)
                        .getInfo()
                    ) or {}

                    if (
                        veg.get("NDVI") is None
                        or veg.get("EVI") is None
                        or lst.get("LST_Day_1km") is None
                        or rain.get("precipitation") is None
                    ):
                        missing_obs += 1

                    ndvi = float(veg.get("NDVI") if veg.get("NDVI") is not None else 5500) * 0.0001
                    evi = float(veg.get("EVI") if veg.get("EVI") is not None else 3800) * 0.0001
                    lst_c = float(lst.get("LST_Day_1km") if lst.get("LST_Day_1km") is not None else 15050) * 0.02 - 273.15
                    precip = float(rain.get("precipitation") if rain.get("precipitation") is not None else 110.0)
                    ndwi = float(np.clip(0.35 * ndvi + (precip / 450.0) - 0.15, -0.4, 0.6))
                    cic = float(np.clip(soc_val * 0.85 + (ph_val - 4.5) * 2.1, 4.0, 32.0))

                    records.append({
                        "fecha": f"{year}-{month:02d}-01",
                        "anio": year,
                        "mes": month,
                        "estado": node["estado"],
                        "municipio": node["municipio"],
                        "vocacion": node["vocacion"],
                        "lat": node["lat"],
                        "lon": node["lon"],
                        "ndvi": round(ndvi, 4),
                        "evi": round(evi, 4),
                        "ndwi": round(ndwi, 4),
                        "lst_c": round(lst_c, 2),
                        "precip_mm": round(precip, 2),
                        "soc_g_kg": round(soc_val, 2),
                        "ph_suelo": round(ph_val, 2),
                        "cic_cmol_kg": round(cic, 2),
                    })

        if missing_obs > 0:
            logger.warning("Se aplicaron valores de respaldo en %d consultas GEE sin dato.", missing_obs)

        return pd.DataFrame(records)

    def _generate_calibrated_llanos_dataset(
        self, start_year: int = 2020, end_year: int = 2026, seed: int = 42
    ) -> pd.DataFrame:
        """
        Genera series agroclimáticas calibradas con la estacionalidad de los Llanos
        venezolanos y anomalías ENSO para ejecución sin credenciales GEE.
        """
        if end_year < start_year:
            raise ValueError(f"end_year ({end_year}) no puede ser menor que start_year ({start_year}).")

        rng = np.random.default_rng(seed)
        records: List[Dict[str, object]] = []

        rain_profile = np.array([12, 10, 22, 78, 175, 245, 260, 235, 185, 130, 58, 20], dtype=float)
        temp_profile = np.array([31.5, 32.8, 33.6, 32.2, 29.5, 28.0, 27.6, 28.1, 28.9, 29.6, 30.2, 30.8])

        for node in GEO_CONFIG.municipalities:
            is_portuguesa = node["estado"] == "Portuguesa"
            base_soc = rng.uniform(18.0, 27.5) if is_portuguesa else rng.uniform(10.5, 19.5)
            base_ph = rng.uniform(5.8, 6.7) if is_portuguesa else rng.uniform(4.9, 6.1)
            rain_factor = 1.18 if is_portuguesa else 0.92
            temp_offset = -0.8 if is_portuguesa else 0.7

            for year in range(start_year, end_year + 1):
                climate_trend = (year - start_year) * 0.14
                enso_rain_mult = 0.82 if year in (2023, 2024) else (1.12 if year == 2021 else 1.0)
                enso_temp_add = 0.95 if year in (2023, 2024) else (-0.4 if year == 2021 else 0.0)

                for month in range(1, 13):
                    m_idx = month - 1
                    precip = max(0.0, rain_profile[m_idx] * rain_factor * enso_rain_mult + rng.normal(0, 14))
                    lst_c = temp_profile[m_idx] + temp_offset + climate_trend + enso_temp_add + rng.normal(0, 0.45)

                    moisture_idx = np.clip(precip / 220.0, 0.05, 1.15)
                    ndvi = np.clip(0.32 + 0.42 * moisture_idx + (base_soc / 90.0) + rng.normal(0, 0.025), 0.18, 0.88)
                    evi = np.clip(ndvi * 0.74 + rng.normal(0, 0.018), 0.12, 0.72)
                    ndwi = np.clip(-0.18 + 0.48 * moisture_idx + rng.normal(0, 0.03), -0.35, 0.55)

                    soc = max(4.5, base_soc - (year - start_year) * 0.12 + rng.normal(0, 0.35))
                    ph = float(np.clip(base_ph + rng.normal(0, 0.06), 4.3, 7.6))
                    cic = float(np.clip(soc * 0.88 + (ph - 4.2) * 2.3, 5.0, 34.0))

                    records.append({
                        "fecha": f"{year}-{month:02d}-01",
                        "anio": year,
                        "mes": month,
                        "estado": node["estado"],
                        "municipio": node["municipio"],
                        "vocacion": node["vocacion"],
                        "lat": node["lat"],
                        "lon": node["lon"],
                        "ndvi": round(float(ndvi), 4),
                        "evi": round(float(evi), 4),
                        "ndwi": round(float(ndwi), 4),
                        "lst_c": round(float(lst_c), 2),
                        "precip_mm": round(float(precip), 2),
                        "soc_g_kg": round(float(soc), 2),
                        "ph_suelo": round(float(ph), 2),
                        "cic_cmol_kg": round(float(cic), 2),
                    })

        return pd.DataFrame(records)

    def run(self, output_path: Path = DATASET_PATH, force_refresh: bool = False) -> pd.DataFrame:
        """Ejecuta la ingesta, calcula el IFA y persiste el dataset georreferenciado."""
        if output_path.exists() and not force_refresh:
            existing_df = pd.read_csv(output_path)
            if not existing_df.empty:
                logger.info("Cargando dataset procesado existente desde %s", output_path)
                return existing_df
            logger.warning("El dataset existente en %s está vacío; regenerando.", output_path)

        if self.connector.initialize(interactive_fallback=False):
            try:
                df = self._extract_from_gee()
            except Exception as exc:
                logger.warning("Error extrayendo desde GEE (%s). Usando síntesis calibrada.", exc)
                df = self._generate_calibrated_llanos_dataset()
        else:
            df = self._generate_calibrated_llanos_dataset()

        if df.empty:
            raise ValueError("No se generaron registros en AgroDataExtractor.run().")

        df["ifa"] = compute_fertility_index(
            ndvi=df["ndvi"].to_numpy(),
            ndwi=df["ndwi"].to_numpy(),
            soc_g_kg=df["soc_g_kg"].to_numpy(),
            ph_suelo=df["ph_suelo"].to_numpy(),
            lst_c=df["lst_c"].to_numpy(),
            precip_mm=df["precip_mm"].to_numpy(),
        )
        df["aptitud_siembra"] = df["ifa"].apply(classify_suitability)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Dataset georreferenciado guardado (%d registros) en %s", len(df), output_path)
        return df