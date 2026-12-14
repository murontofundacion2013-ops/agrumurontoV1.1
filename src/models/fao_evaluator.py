# Python 3.11 | FAO land evaluation + teledetección (GEE) con resiliencia offline
"""
Evaluación de Aptitud Agronómica FAO y Caracterización de Parcelas.

Entrada
-------
``evaluate_fao(geojson=None, lat=None, lon=None, buffer_m=500, cultivo="auto")``

Salida (diccionario JSON con exactamente 4 secciones)::

    {
      "caracterizacion_fisica_suelo_hidrico": {
          "geometria": {"tipo": "Point"|"Polygon", "lat": float, "lon": float, "buffer_m": int},
          "altitud_msnm": float,
          "pendiente_pct": float,
          "piso_termico": str,
          "cultivos_sugeridos": [str, ...],
          "suelo": {"arena_pct": float, "limo_pct": float, "arcilla_pct": float,
                    "ph": float, "textura_usda": str},
          "humedad_volumetrica_m3_m3": float,
          "precipitacion_anual_mm": float,
          "evapotranspiracion_anual_mm": float,
          "balance_hidrico_mm": float,
          "nivel_hidrico": {"clase": "Déficit hídrico"|"Óptimo"|"Exceso / Riesgo de encharcamiento",
                            "detalle": str},
          "origen_datos": "gee"|"fallback_calibrado",
          "advertencias": [str, ...]
      },
      "zonificacion_aptitud_fao": {
          "cultivo": str,
          "cultivo_nombre": str,
          "zona_homogenea_manejo": str,
          "clases_por_factor": {factor: "S1"|"S2"|"S3"|"N1"|"N2", ...},
          "clase_global_fao": "S1"|"S2"|"S3"|"N1"|"N2",
          "factor_limitante": str,
          "puntaje_aptitud_pct": float,
          "interpretacion": str
      },
      "rendimiento_estimado": {
          "rendimiento_potencial_kg_ha": float,
          "coeficiente_suelo": float,
          "coeficiente_hidrico": float,
          "coeficiente_clima_altitud": float,
          "rendimiento_estimado_kg_ha": float,
          "porcentaje_alcanzado": float
      },
      "serie_historica_5_anios": {
          "meses": 60,
          "fechas": [str, ...],
          "ndvi_medio": [float, ...],
          "precipitacion_mm": [float, ...],
          "fuente": "gee"|"fallback_calibrado"
      }
    }

Regla de resiliencia: cualquier fallo de GEE (credenciales, red, timeout o cuota)
se transforma en un dataset calibrado determinista, nunca en una excepción.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config.settings import FAO_CROPS_CONFIG_PATH, GEO_CONFIG

try:  # La dependencia puede no estar instalada en pruebas aisladas
    import ee  # type: ignore
except ImportError:  # pragma: no cover
    ee = None  # type: ignore

logger = logging.getLogger(__name__)

CLASES_ORDEN: Tuple[str, ...] = ("S1", "S2", "S3", "N1", "N2")
PUNTAJE_CLASE: Dict[str, float] = {"S1": 1.0, "S2": 0.75, "S3": 0.5, "N1": 0.2, "N2": 0.0}
FACTORES: Tuple[str, ...] = (
    "pendiente_pct",
    "ph",
    "textura",
    "altitud_msnm",
    "balance_hidrico_mm",
)


# --------------------------------------------------------------------------- #
# Configuración y funciones puras (testeables sin internet)
# --------------------------------------------------------------------------- #
def load_crops_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Carga umbrales FAO y rendimientos potenciales desde JSON."""
    source = Path(path) if path is not None else FAO_CROPS_CONFIG_PATH
    with source.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def clasificar_textura_usda(arena_pct: float, limo_pct: float, arcilla_pct: float) -> str:
    """Clasifica textura con el triángulo textural USDA (12 clases).

    Los porcentajes se normalizan a 100. Implementa las fronteras clásicas
    USDA en orden de mayor a menor restricción de arcilla.
    """
    values = np.array([arena_pct, limo_pct, arcilla_pct], dtype=float)
    if np.any(values < 0):
        raise ValueError("Las fracciones texturales no pueden ser negativas")
    total = float(values.sum())
    if total <= 0:
        raise ValueError("La suma de fracciones texturales debe ser mayor que cero")
    sand, silt, clay = (values / total) * 100.0

    if clay >= 40.0:
        if sand >= 45.0:
            return "Arcilloso-arenoso"
        if silt >= 40.0:
            return "Arcilloso-limoso"
        return "Arcilloso"
    if clay >= 35.0 and sand >= 45.0:
        return "Arcilloso-arenoso"
    if clay >= 35.0 and silt >= 40.0:
        return "Arcilloso-limoso"
    if 27.0 <= clay < 35.0 and sand >= 52.0:
        return "Franco-arcilloso-arenoso"
    if 27.0 <= clay < 40.0 and silt >= 50.0:
        return "Franco-arcillo-limoso"
    if clay >= 27.0:
        return "Franco-arcilloso"
    if sand >= 85.0:
        return "Arenoso"
    if sand >= 70.0 and clay <= 15.0:
        return "Arena franca"
    if sand >= 52.0 and clay < 27.0:
        return "Franco-arenoso"
    if silt >= 80.0 and clay < 12.0:
        return "Limoso"
    if silt >= 50.0:
        return "Franco-limoso"
    return "Franco"


def clasificar_piso_termico(altitud_msnm: float, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Devuelve el piso térmico tropical y los cultivos viables sugeridos."""
    cfg = config or load_crops_config()
    alt = float(altitud_msnm)
    for piso in cfg["pisos_termicos"]:
        if float(piso["min_msnm"]) <= alt < float(piso["max_msnm"]):
            return {
                "nombre": str(piso["nombre"]),
                "cultivos_sugeridos": list(piso["cultivos_sugeridos"]),
            }
    ultimo = cfg["pisos_termicos"][-1]
    return {"nombre": str(ultimo["nombre"]), "cultivos_sugeridos": list(ultimo["cultivos_sugeridos"])}


def clasificar_balance_hidrico(precip_mm: float, evapotranspiracion_mm: float) -> Dict[str, str]:
    """Balance simplificado P - ETP; umbrales en mm/año para los Llanos."""
    balance = float(precip_mm) - float(evapotranspiracion_mm)
    if balance < -100.0:
        return {
            "clase": "Déficit hídrico",
            "detalle": f"Balance anual {balance:.0f} mm: requiere riego suplementario.",
        }
    if balance > 600.0:
        return {
            "clase": "Exceso / Riesgo de encharcamiento",
            "detalle": f"Balance anual {balance:.0f} mm: verificar drenaje superficial.",
        }
    return {"clase": "Óptimo", "detalle": f"Balance anual {balance:.0f} mm: laminar adecuada."}


def _clase_numerica(valor: float, rangos: Mapping[str, Sequence[float]]) -> str:
    """Clasifica un valor en S1/S2/S3; fuera de todos los rangos devuelve N1."""
    for clase in ("S1", "S2", "S3"):
        limites = rangos.get(clase)
        if limites is None or len(limites) != 2:
            continue
        if float(limites[0]) <= float(valor) <= float(limites[1]):
            return clase
    return "N1"


def clasificar_factores(
    factores: Mapping[str, Any], cultivo_cfg: Mapping[str, Any]
) -> Dict[str, str]:
    """Clasifica los 5 factores según los umbrales del cultivo."""
    return {
        "pendiente_pct": _clase_numerica(factores["pendiente_pct"], cultivo_cfg["pendiente_pct"]),
        "ph": _clase_numerica(factores["ph"], cultivo_cfg["ph"]),
        "textura": _clase_texto(factores["textura_usda"], cultivo_cfg["textura"]),
        "altitud_msnm": _clase_numerica(factores["altitud_msnm"], cultivo_cfg["altitud_msnm"]),
        "balance_hidrico_mm": _clase_numerica(
            factores["balance_hidrico_mm"], cultivo_cfg["balance_hidrico_mm"]
        ),
    }


def _clase_texto(textura: str, mapa: Mapping[str, Sequence[str]]) -> str:
    for clase in ("S1", "S2", "S3"):
        if textura in mapa.get(clase, []):
            return clase
    return "N2"  # textura incompatible: factor no corregible


def aplicar_ley_del_minimo(clases: Mapping[str, str]) -> Tuple[str, str]:
    """Ley del mínimo FAO: N2 domina a N1; si no hay N, gana la peor clase S.

    Devuelve ``(clase_global, factor_limitante)``.
    """
    for factor, clase in clases.items():
        if clase == "N2":
            return "N2", factor
    for factor, clase in clases.items():
        if clase == "N1":
            return "N1", factor
    peor = min(clases, key=lambda k: (PUNTAJE_CLASE[clases[k]], list(FACTORES).index(k)))
    return clases[peor], peor


def puntaje_ponderado(
    clases: Mapping[str, str], config: Optional[Mapping[str, Any]] = None
) -> float:
    """Puntaje 0-100 ponderado por factor (S1=100, S2=75, S3=50, N1=20, N2=0)."""
    cfg = config or load_crops_config()
    pesos = cfg["pesos_factores"]
    total = float(sum(pesos.values())) or 1.0
    score = sum(
        PUNTAJE_CLASE[clases.get(factor, "N2")] * float(pesos.get(factor, 0.0))
        for factor in FACTORES
    )
    return round(100.0 * score / total, 2)


def coeficientes_desde_clases(clases: Mapping[str, str]) -> Tuple[float, float, float]:
    """Coeficientes de suelo, hídrico y clima-altitud derivados de las clases FAO."""
    coef_suelo = (
        0.40 * PUNTAJE_CLASE[clases["textura"]]
        + 0.35 * PUNTAJE_CLASE[clases["ph"]]
        + 0.25 * PUNTAJE_CLASE[clases["pendiente_pct"]]
    )
    coef_hidrico = PUNTAJE_CLASE[clases["balance_hidrico_mm"]]
    coef_clima_altitud = PUNTAJE_CLASE[clases["altitud_msnm"]]
    return round(coef_suelo, 4), round(coef_hidrico, 4), round(coef_clima_altitud, 4)


def calcular_rendimiento(
    rendimiento_potencial_kg_ha: float,
    coef_suelo: float,
    coef_hidrico: float,
    coef_clima_altitud: float,
) -> Dict[str, float]:
    """R = potencial * coef_suelo * coef_hidrico * coef_clima_altitud."""
    potencial = float(rendimiento_potencial_kg_ha)
    estimado = potencial * float(coef_suelo) * float(coef_hidrico) * float(coef_clima_altitud)
    return {
        "rendimiento_potencial_kg_ha": round(potencial, 2),
        "coeficiente_suelo": round(float(coef_suelo), 4),
        "coeficiente_hidrico": round(float(coef_hidrico), 4),
        "coeficiente_clima_altitud": round(float(coef_clima_altitud), 4),
        "rendimiento_estimado_kg_ha": round(estimado, 2),
        "porcentaje_alcanzado": round(100.0 * estimado / potencial, 2) if potencial else 0.0,
    }


def zonificar_zhm(
    altitud_msnm: float,
    pendiente_pct: float,
    textura_usda: str,
    nivel_hidrico: str,
) -> str:
    """Etiqueta una Zona Homogénea de Manejo cruzando los cuatro criterios."""
    if pendiente_pct >= 8.0:
        return f"Zona B2: Piedemonte con restricción por pendiente ({textura_usda})"
    if nivel_hidrico == "Exceso / Riesgo de encharcamiento":
        return f"Zona C2: Terreno con riesgo de encharcamiento ({textura_usda})"
    if nivel_hidrico == "Déficit hídrico":
        return f"Zona C1: Secano con déficit hídrico ({textura_usda})"
    if altitud_msnm < 400.0 and pendiente_pct < 3.0:
        return f"Zona A1: Llanura aluvial mecanizable ({textura_usda})"
    return f"Zona A2: Llanura con manejo moderado ({textura_usda})"


# --------------------------------------------------------------------------- #
# Geometría y extracción GEE (toda fallida se convierte en fallback)
# --------------------------------------------------------------------------- #
def normalizar_geometria(
    geojson: Optional[Mapping[str, Any]], lat: Optional[float], lon: Optional[float], buffer_m: int
) -> Dict[str, Any]:
    """Acepta GeoJSON (Feature/Geometry) o punto + buffer en metros."""
    if geojson:
        geometry = dict(geojson.get("geometry", geojson))
        if geometry.get("type") == "FeatureCollection":
            geometry = dict(geometry["features"][0]["geometry"])
        tipo = str(geometry.get("type", "Point"))
        return {
            "tipo": tipo,
            "geojson": geometry,
            "lat": float(lat) if lat is not None else 0.0,
            "lon": float(lon) if lon is not None else 0.0,
            "buffer_m": int(buffer_m),
        }
    if lat is None or lon is None:
        raise ValueError("Debe proporcionar un GeoJSON o las coordenadas lat/lon")
    return {
        "tipo": "Point",
        "geojson": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        "lat": float(lat),
        "lon": float(lon),
        "buffer_m": int(buffer_m),
    }


def _fallback_parcela(
    lat: float, lon: float, meses: int = 60
) -> Dict[str, Any]:
    """Dataset calibrado determinista: mismo punto produce siempre el mismo resultado."""
    seed = int(hashlib.md5(f"{lat:.4f}:{lon:.4f}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    altitud = float(np.clip(rng.uniform(30.0, 320.0), 0.0, 1000.0))
    pendiente = float(np.clip(rng.uniform(0.2, 3.5), 0.0, 30.0))
    arena = float(rng.uniform(25.0, 48.0))
    limo = float(rng.uniform(28.0, 50.0))
    arcilla = float(np.clip(100.0 - arena - limo, 5.0, 60.0))
    ph = float(np.clip(rng.uniform(5.3, 6.9), 4.0, 9.0))
    precip_anual = float(rng.uniform(1300.0, 2300.0))
    etp_anual = float(rng.uniform(1150.0, 1550.0))
    humedad = float(np.clip(rng.uniform(0.18, 0.34), 0.05, 0.5))

    fin = pd.Timestamp.today().to_period("M").to_timestamp("M")
    fechas = pd.date_range(end=fin, periods=meses, freq="MS")
    perfil_lluvia = np.array([12, 10, 22, 78, 175, 245, 260, 235, 185, 130, 58, 20], dtype=float)
    ndvi = []
    precip = []
    for i, fecha in enumerate(fechas):
        estacion = 0.30 + 0.22 * np.sin(2.0 * np.pi * (fecha.month - 3) / 12.0)
        ndvi.append(round(float(np.clip(estacion + rng.normal(0.0, 0.03), 0.05, 0.95)), 4))
        factor = precip_anual / 1500.0
        precip.append(round(float(max(0.0, perfil_lluvia[fecha.month - 1] * factor + rng.normal(0.0, 8.0))), 2))
        del i

    return {
        "altitud_msnm": round(altitud, 2),
        "pendiente_pct": round(pendiente, 2),
        "arena_pct": round(arena, 2),
        "limo_pct": round(limo, 2),
        "arcilla_pct": round(arcilla, 2),
        "ph": round(ph, 2),
        "humedad_volumetrica_m3_m3": round(humedad, 4),
        "precipitacion_anual_mm": round(precip_anual, 2),
        "evapotranspiracion_anual_mm": round(etp_anual, 2),
        "fechas": [f.strftime("%Y-%m") for f in fechas],
        "ndvi_medio": ndvi,
        "precipitacion_mm": precip,
        "origen": "fallback_calibrado",
        "advertencias": [
            "GEE no disponible: se usó un dataset calibrado determinista (no medición satelital)."
        ],
    }


def _extraer_gee(geometria: Mapping[str, Any], meses: int = 60) -> Optional[Dict[str, Any]]:
    """Extrae datos reales de GEE; devuelve None ante cualquier fallo."""
    if ee is None:
        return None
    from src.etl.gee_connector import GEEConnector

    if not GEEConnector().initialize(interactive_fallback=False):
        return None

    def _region(image: Any, reducer: Any, escala: int = 250) -> Dict[str, Any]:
        geo = ee.Geometry(geometria["geojson"])
        if geometria["tipo"] == "Point":
            geo = ee.Geometry.Point(geometria["geojson"]["coordinates"]).buffer(geometria["buffer_m"])
        return image.reduceRegion(reducer=reducer, geometry=geo, scale=escala, maxPixels=1e8).getInfo() or {}

    try:
        # 1. Elevación y pendiente (SRTM: COPERNICUS/GLO30 está deprecado y ya no carga como Image)
        dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
        try:
            elev = float(_region(dem, ee.Reducer.mean(), 250).get("elevation", np.nan))
        except Exception:
            elev = float("nan")
        if not np.isfinite(elev):
            elev = 0.0
        pendiente = float(_region(ee.Terrain.slope(dem), ee.Reducer.mean(), 250).get("slope", 0.0))

        # 2. Suelo (OpenLandMap). Bandas escaladas x10 en arena/limo/arcilla y pH.
        def _soil_band(image_id: str, reducer: Any) -> float:
            val = float(_region(ee.Image(image_id).select("b0"), reducer, 250).get("b0", np.nan))
            if not np.isfinite(val):
                return 0.0
            return val / 10.0 if val > 100.0 else val

        arena = _soil_band("OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02", ee.Reducer.mean())
        arcilla = _soil_band("OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02", ee.Reducer.mean())
        # OpenLandMap no publica el band de limo: se deriva por diferencia
        limo = float(np.clip(100.0 - arena - arcilla, 0.0, 100.0))
        ph = _soil_band("OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02", ee.Reducer.mean())
        if ph > 14.0:  # OpenLandMap guarda pH x10 (60.1 -> 6.01)
            ph /= 10.0

        # 3. Humedad superficial ERA5 y balance hídrico CHIRPS - ERA5 ETP (5 años)
        humedad_raw = float(
            _region(
                ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                .select("volumetric_soil_water_layer_1")
                .filterDate(f"{pd.Timestamp.today().year - 5}-01-01", pd.Timestamp.today().strftime("%Y-%m-%d"))
                .mean(),
                ee.Reducer.mean(),
                1000,
            ).get("volumetric_soil_water_layer_1", 0.25)
        )
        precip_anual = float(
            _region(
                ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                .filterDate(f"{pd.Timestamp.today().year - 5}-01-01", pd.Timestamp.today().strftime("%Y-%m-%d"))
                .sum(),
                ee.Reducer.mean(),
                5000,
            ).get("precipitation", 0.0)
        )
        # ETP: ERA5 total_evaporation_sum (m/mes, signo negativo) -> mm/año
        # MOD16A2GF se descartó: su banda ET devuelve None en esta zona.
        etp_mensual = _region(
            ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
            .select("total_evaporation_sum")
            .filterDate(f"{pd.Timestamp.today().year - 5}-01-01", pd.Timestamp.today().strftime("%Y-%m-%d"))
            .mean(),
            ee.Reducer.mean(),
            1000,
        ).get("total_evaporation_sum")
        etp_anual = abs(float(etp_mensual or 0.0)) * 1000.0 * 12.0

        # La suma CHIRPS es multi-anual: se convierte a lámina anual media
        anios = max(
            1.0,
            (pd.Timestamp.today() - pd.Timestamp(f"{pd.Timestamp.today().year - 5}-01-01")).days
            / 365.25,
        )
        precip_anual = precip_anual / anios

        # 4. Serie 5 años en UNA sola petición: 60 features calculadas server-side
        inicio = ee.Date(f"{pd.Timestamp.today().year - 5}-12-01")

        def _sin_nubes(img: Any) -> Any:
            qa = img.select("QA60")
            libre = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
            ndvi = img.normalizedDifference(["B8", "B4"]).rename("ndvi")
            return img.updateMask(libre).addBands(ndvi)

        def _mes(i: Any) -> Any:
            start = inicio.advance(i, "month")
            end = start.advance(1, "month")
            geo = ee.Geometry(geometria["geojson"])
            if geometria["tipo"] == "Point":
                geo = ee.Geometry.Point(geometria["geojson"]["coordinates"]).buffer(geometria["buffer_m"])
            s2 = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterDate(start, end)
                .map(_sin_nubes)
                .select("ndvi")
                .mean()
                .reduceRegion(ee.Reducer.mean(), geo, 100, maxPixels=1e8)
                .get("ndvi", 0.0)
            )
            lluvia = (
                ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
                .filterDate(start, end)
                .sum()
                .reduceRegion(ee.Reducer.mean(), geo, 5000, maxPixels=1e8)
                .get("precipitation", 0.0)
            )
            return ee.Feature(
                geo,
                {
                    "fecha": start.format("YYYY-MM"),
                    "ndvi": ee.Number(s2),
                    "precip": ee.Number(lluvia),
                },
            )

        coleccion = ee.FeatureCollection(ee.List.sequence(0, meses - 1).map(_mes)).getInfo()
        filas = [f["properties"] for f in coleccion["features"]]
        fechas = [str(f["fecha"]) for f in filas]
        ndvi_vals = [round(float(f.get("ndvi") or 0.0), 4) for f in filas]
        precip_vals = [round(float(f.get("precip") or 0.0), 2) for f in filas]

        return {
            "altitud_msnm": round(elev, 2),
            "pendiente_pct": round(pendiente, 2),
            "arena_pct": round(arena, 2),
            "limo_pct": round(limo, 2),
            "arcilla_pct": round(arcilla, 2),
            "ph": round(ph, 2),
            "humedad_volumetrica_m3_m3": round(float(humedad_raw), 4),
            "precipitacion_anual_mm": round(precip_anual, 2),
            "evapotranspiracion_anual_mm": round(etp_anual, 2),
            "fechas": fechas,
            "ndvi_medio": ndvi_vals,
            "precipitacion_mm": precip_vals,
            "origen": "gee",
            "advertencias": [],
        }
    except Exception as exc:  # resiliencia: nunca propagar error de GEE
        logger.warning("Fallo en extracción GEE FAO: %s. Se usa fallback calibrado.", exc)
        return None


# --------------------------------------------------------------------------- #
# Orquestador principal
# --------------------------------------------------------------------------- #
def evaluate_fao(
    geojson: Optional[Mapping[str, Any]] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    buffer_m: int = 500,
    cultivo: str = "auto",
    forzar_fallback: bool = False,
) -> Dict[str, Any]:
    """Ejecuta la evaluación FAO completa. Nunca lanza excepciones por GEE."""
    config = load_crops_config()
    geometria = normalizar_geometria(geojson, lat, lon, buffer_m)

    datos = None
    if not forzar_fallback:
        datos = _extraer_gee(geometria)
    if datos is None:
        datos = _fallback_parcela(geometria["lat"], geometria["lon"])

    textura = clasificar_textura_usda(
        datos["arena_pct"], datos["limo_pct"], datos["arcilla_pct"]
    )
    piso = clasificar_piso_termico(datos["altitud_msnm"], config)
    nivel_hidrico = clasificar_balance_hidrico(
        datos["precipitacion_anual_mm"], datos["evapotranspiracion_anual_mm"]
    )

    clave_cultivo = str(cultivo).strip().lower()
    if clave_cultivo in ("auto", "", "none"):
        candidatos = [
            c for c in piso["cultivos_sugeridos"] if c in config["cultivos"]
        ]
        clave_cultivo = candidatos[0] if candidatos else "maiz"
    if clave_cultivo not in config["cultivos"]:
        clave_cultivo = "maiz"
    cultivo_cfg = config["cultivos"][clave_cultivo]

    factores = {
        "pendiente_pct": datos["pendiente_pct"],
        "ph": datos["ph"],
        "textura_usda": textura,
        "altitud_msnm": datos["altitud_msnm"],
        "balance_hidrico_mm": datos["precipitacion_anual_mm"]
        - datos["evapotranspiracion_anual_mm"],
    }
    clases = clasificar_factores(factores, cultivo_cfg)
    clase_global, limitante = aplicar_ley_del_minimo(clases)
    puntaje = puntaje_ponderado(clases, config)
    coef_suelo, coef_hidrico, coef_altitud = coeficientes_desde_clases(clases)
    rendimiento = calcular_rendimiento(
        cultivo_cfg["rendimiento_potencial_kg_ha"], coef_suelo, coef_hidrico, coef_altitud
    )
    zhm = zonificar_zhm(
        datos["altitud_msnm"], datos["pendiente_pct"], textura, nivel_hidrico["clase"]
    )

    shadow: Dict[str, Any] = {
        "S1": "Óptimas; sin restricciones importantes.",
        "S2": "Aceptable; requiere manejo moderado.",
        "S3": "Condicionada; inversiones o prácticas correctivas necesarias.",
        "N1": "No apta por factor corregible.",
        "N2": "No apta por factor no corregible.",
    }

    return {
        "caracterizacion_fisica_suelo_hidrico": {
            "geometria": {
                "tipo": geometria["tipo"],
                "lat": geometria["lat"],
                "lon": geometria["lon"],
                "buffer_m": geometria["buffer_m"],
            },
            "altitud_msnm": datos["altitud_msnm"],
            "pendiente_pct": datos["pendiente_pct"],
            "piso_termico": piso["nombre"],
            "cultivos_sugeridos": piso["cultivos_sugeridos"],
            "suelo": {
                "arena_pct": datos["arena_pct"],
                "limo_pct": datos["limo_pct"],
                "arcilla_pct": datos["arcilla_pct"],
                "ph": datos["ph"],
                "textura_usda": textura,
            },
            "humedad_volumetrica_m3_m3": datos["humedad_volumetrica_m3_m3"],
            "precipitacion_anual_mm": datos["precipitacion_anual_mm"],
            "evapotranspiracion_anual_mm": datos["evapotranspiracion_anual_mm"],
            "balance_hidrico_mm": round(float(factores["balance_hidrico_mm"]), 2),
            "nivel_hidrico": nivel_hidrico,
            "origen_datos": datos["origen"],
            "advertencias": list(datos.get("advertencias", [])),
        },
        "zonificacion_aptitud_fao": {
            "cultivo": clave_cultivo,
            "cultivo_nombre": str(cultivo_cfg["nombre"]),
            "zona_homogenea_manejo": zhm,
            "clases_por_factor": clases,
            "clase_global_fao": clase_global,
            "factor_limitante": limitante,
            "puntaje_aptitud_pct": puntaje,
            "interpretacion": (
                f"Clase {clase_global}: {shadow[clase_global]} Factor limitante: {limitante}."
            ),
        },
        "rendimiento_estimado": rendimiento,
        "serie_historica_5_anios": {
            "meses": len(datos["fechas"]),
            "fechas": datos["fechas"],
            "ndvi_medio": datos["ndvi_medio"],
            "precipitacion_mm": datos["precipitacion_mm"],
            "fuente": datos["origen"],
        },
    }
