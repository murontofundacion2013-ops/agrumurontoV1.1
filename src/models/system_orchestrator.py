# Python 3.11 | Orquestador central: IA + FAO + Labranza + Clima + Autoaprendizaje
"""
Unifica todos los módulos de AgroMüröntö IA en una sola ejecución coherente.

API principal::

    orchestrator = AgroSystemOrchestrator()
    zona = orchestrator.evaluate_zone(lat, lon, estado="Guárico", cultivo="maiz")
    estado = orchestrator.evaluate_state("Portuguesa")

``evaluate_zone`` devuelve::

    {
      "contexto": {lat, lon, estado, municipio, cultivo, fecha, parametros},
      "aptitud_ia": {ifa_score, ifa_neuronal, ifa_agronomico, clase, probabilidades, veredicto},
      "aptitud_fao": <4 secciones de fao_evaluator.evaluate_fao>,
      "labranza": <esquema de tillage_analyzer.analizar_labranza>,
      "clima": {prophet, sarima, contexto_30d},
      "historial_zona": {meses, fechas, ndvi, precipitacion, ifa_estimado,
                         ndti, bsi, labrado_historico},
      "diagnostico": str
    }

``evaluate_state`` agrega los 8 nodos municipales del estado y devuelve IFA medio,
distribución de clases I–IV y FAO S1–N2, % labrado y pronóstico consolidado.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache
import logging
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from config.settings import GEO_CONFIG
# torch se importa primero: en Windows reduz conflictos de DLL con scipy/statsmodels
from src.models.predictor import get_predictor_service
from src.models.ai_data_harvester import (
    AgroResearchAIAgent,
    estado_ingesta,
    taxonomia_wrb,
)
from src.models.fao_evaluator import evaluate_fao
from src.models.prophet_agent import ProphetForecastAgent
from src.models.report_exporter import exportar_historial_excel, exportar_historial_pdf
from src.models.tillage_analyzer import (
    CLASE_EXCESO,
    CLASE_LABRADO,
    CLASE_OPTIMO,
    analizar_labranza,
    clasificacion_pixel_parcela,
    serie_historica_indices,
)

logger = logging.getLogger(__name__)

DEFAULT_PLANT_DATE = "2026-05-15"
PARAM_KEYS = (
    "lat", "lon", "ndvi", "evi", "ndwi", "lst_c", "precip_mm",
    "soc_g_kg", "ph_suelo", "cic_cmol_kg",
)


def _dictamen(ifa: float) -> str:
    if ifa >= 0.60:
        return "✅ APTO"
    if ifa >= 0.42:
        return "⚠️ CONDICIONADO"
    return "❌ NO APTO"


def _clase_i_a_iv(texto: str) -> str:
    for clase, patron in (
        ("I", "Clase I -"),
        ("II", "Clase II -"),
        ("III", "Clase III -"),
        ("IV", "Clase IV -"),
    ):
        if patron in texto:
            return clase
    return "IV"


class AgroSystemOrchestrator:
    """Fachada que coordina todos los modelos y expone vistas por zona y estado."""

    def __init__(
        self,
        service: Any = None,
        prophet: Any = None,
        harvester: Any = None,
    ) -> None:
        self.service = service or get_predictor_service()
        self.prophet = prophet or ProphetForecastAgent()
        self.harvester = harvester or AgroResearchAIAgent()

    def _estado_desde_coords(self, lat: float, lon: float) -> str:
        nodo = min(
            GEO_CONFIG.municipalities,
            key=lambda n: (float(n["lat"]) - lat) ** 2 + (float(n["lon"]) - lon) ** 2,
        )
        return str(nodo["estado"])

    def _municipio_desde_coords(self, lat: float, lon: float) -> str:
        nodo = min(
            GEO_CONFIG.municipalities,
            key=lambda n: (float(n["lat"]) - lat) ** 2 + (float(n["lon"]) - lon) ** 2,
        )
        return str(nodo["municipio"])

    def evaluate_zone(
        self,
        lat: float,
        lon: float,
        geojson: Optional[Mapping[str, Any]] = None,
        estado: Optional[str] = None,
        cultivo: str = "auto",
        fecha: str = DEFAULT_PLANT_DATE,
        delta_t: Optional[float] = None,
        delta_p: Optional[float] = None,
        parametros: Optional[Mapping[str, Any]] = None,
        forzar_fallback: bool = False,
    ) -> Dict[str, Any]:
        """Ejecuta la evaluación unificada de una parcela, nodo o ZHM."""
        lat_f, lon_f = float(lat), float(lon)
        estado_final = str(estado) if estado else self._estado_desde_coords(lat_f, lon_f)
        municipio = self._municipio_desde_coords(lat_f, lon_f)

        bundle: Optional[Dict[str, Any]] = None
        if parametros is None:
            bundle = self.service.resolve_and_evaluate_site(
                lat=lat_f, lon=lon_f, target_date_str=fecha
            )
            sliders = bundle["sliders"]
            params = {
                "lat": lat_f,
                "lon": lon_f,
                "ndvi": float(sliders["ndvi"]),
                "evi": float(sliders["evi"]),
                "ndwi": float(sliders["ndwi"]),
                "lst_c": float(sliders["lst_c"]),
                "precip_mm": float(sliders["precip_mm"]),
                "soc_g_kg": float(sliders["soc_g_kg"]),
                "ph_suelo": float(sliders["ph_suelo"]),
                "cic_cmol_kg": float(sliders["cic_cmol_kg"]),
                "delta_temp_c": float(sliders["delta_temp_c"]),
                "delta_precip_pct": float(sliders["delta_precip_pct"]),
            }
        else:
            params = {k: float(parametros[k]) for k in PARAM_KEYS}
            params["delta_temp_c"] = float(parametros.get("delta_temp_c", 0.0))
            params["delta_precip_pct"] = float(parametros.get("delta_precip_pct", 0.0))

        cambiaron = False
        if delta_t is not None and float(params["delta_temp_c"]) != float(delta_t):
            params["delta_temp_c"] = float(delta_t)
            cambiaron = True
        if delta_p is not None and float(params["delta_precip_pct"]) != float(delta_p):
            params["delta_precip_pct"] = float(delta_p)
            cambiaron = True

        if bundle is not None and not cambiaron:
            res = bundle["evaluacion"]
        else:
            res = self.service.predict_point(**params)

        # Evaluación FAO de la parcela
        fao = evaluate_fao(
            geojson=geojson,
            lat=lat_f,
            lon=lon_f,
            cultivo=cultivo,
            forzar_fallback=forzar_fallback,
        )

        # Contexto climático a 30 días (Prophet + ENSO y SARIMA)
        try:
            prophet_res = self.prophet.predict_exact_date(estado_final, fecha)
            precip_proph = float(
                prophet_res["pronostico"]["precip_mm"]["valor"]
            )
        except Exception as exc:
            logger.warning("Prophet no disponible en orquestador: %s", exc)
            prophet_res, precip_proph = {}, float(params["precip_mm"])

        try:
            sarima = self.service.sarima_forecasts["estados"][estado_final]
            precip_sarima = float(sarima["precip_mm"]["pronostico"][0])
        except Exception:
            sarima, precip_sarima = {}, float(params["precip_mm"])

        precip_30d = round(0.6 * precip_proph + 0.4 * precip_sarima, 2)
        humedad = float(
            fao["caracterizacion_fisica_suelo_hidrico"]["humedad_volumetrica_m3_m3"]
        )
        humedad_proyectada = round(float(np.clip(humedad * (precip_30d / max(120.0, 1.0)) ** 0.3, 0.05, 0.45)), 4)
        contexto = {
            "precipitacion_30d_mm": precip_30d,
            "humedad_proyectada": humedad_proyectada,
            "delta_t_c": params["delta_temp_c"],
        }

        labranza = analizar_labranza(
            lat_f,
            lon_f,
            geojson=geojson,
            fecha=fecha,
            contexto_climatico=contexto,
            forzar_fallback=forzar_fallback,
        )

        # Historial enriquecido: NDVI + lluvia + IFA estimado + índices de labranza
        serie_fao = fao["serie_historica_5_anios"]
        fechas = list(serie_fao["fechas"])
        ndvi = [float(v) for v in serie_fao["ndvi_medio"]]
        precip = [float(v) for v in serie_fao["precipitacion_mm"]]
        ndvi_ref = float(np.mean(ndvi)) if ndvi else 1.0
        ifa_hist = [
            round(float(np.clip(float(res["ifa_score"]) * (v / ndvi_ref), 0.0, 1.0)), 4)
            for v in ndvi
        ]
        indices_hist = serie_historica_indices(fechas, lat_f, lon_f)

        historial = {
            "meses": len(fechas),
            "fechas": fechas,
            "ndvi": [round(v, 4) for v in ndvi],
            "precipitacion_mm": [round(v, 2) for v in precip],
            "ifa_estimado": ifa_hist,
            "ndti": [f["ndti"] for f in indices_hist],
            "bsi": [f["bsi"] for f in indices_hist],
            "labrado_historico": [bool(f["labrado_historico"]) for f in indices_hist],
        }

        diagnostico = (
            f"{estado_final} / {municipio}: IFA {float(res['ifa_score']):.4f} "
            f"({res['aptitud_siembra']}) · FAO "
            f"{fao['zonificacion_aptitud_fao']['clase_global_fao']} "
            f"({fao['zonificacion_aptitud_fao']['factor_limitante']}) · "
            f"Suelo {labranza['estado_actual']['clase']} · "
            f"Labranza a 30 d: {labranza['pronostico_30d']['clase']}."
        )

        return {
            "contexto": {
                "lat": lat_f,
                "lon": lon_f,
                "estado": estado_final,
                "municipio": municipio,
                "cultivo": str(cultivo),
                "fecha": fecha,
                "parametros": params,
            },
            "aptitud_ia": {
                "ifa_score": float(res["ifa_score"]),
                "ifa_neuronal": float(res["ifa_neuronal"]),
                "ifa_agronomico": float(res["ifa_agronomico"]),
                "clase": str(res["aptitud_siembra"]),
                "probabilidades": res["probabilidades_clase"],
                "veredicto": str(bundle["veredicto_binario"]) if bundle else "",
                "latencia_ms": res["latencia_ms"],
            },
            "aptitud_fao": fao,
            "labranza": labranza,
            "clima": {
                "prophet": prophet_res,
                "sarima_estado": estado_final,
                "precip_sarima_primer_mes": precip_sarima,
                "contexto_30d": contexto,
            },
            "historial_zona": historial,
            "diagnostico": diagnostico,
        }

    @lru_cache(maxsize=4)
    def evaluate_state(self, estado: str, cultivo: str = "auto", fecha: str = DEFAULT_PLANT_DATE) -> Dict[str, Any]:
        """Agrega los 8 nodos municipales de Guárico o Portuguesa."""
        nodos = [m for m in GEO_CONFIG.municipalities if m["estado"] == estado]
        resumen: List[Dict[str, Any]] = []
        ifas: List[float] = []
        clases_ia: Dict[str, int] = {"I": 0, "II": 0, "III": 0, "IV": 0}
        clases_fao: Dict[str, int] = {"S1": 0, "S2": 0, "S3": 0, "N1": 0, "N2": 0}
        labrados = 0
        pronosticos: List[str] = []

        for nodo in nodos:
            zona = self.evaluate_zone(
                lat=float(nodo["lat"]),
                lon=float(nodo["lon"]),
                estado=estado,
                cultivo=cultivo,
                fecha=fecha,
                forzar_fallback=True,
            )
            ia = zona["aptitud_ia"]
            fao_cls = zona["aptitud_fao"]["zonificacion_aptitud_fao"]["clase_global_fao"]
            lab_est = zona["labranza"]["estado_actual"]["clase"]
            ifas.append(float(ia["ifa_score"]))
            clases_ia[_clase_i_a_iv(ia["clase"])] += 1
            clases_fao[fao_cls] = clases_fao.get(fao_cls, 0) + 1
            labrados += int(lab_est == CLASE_LABRADO)
            pronosticos.append(zona["labranza"]["pronostico_30d"]["clase"])

            fisico = zona["aptitud_fao"]["caracterizacion_fisica_suelo_hidrico"]
            suelo = fisico["suelo"]
            drenaje = str(fisico.get("drenaje") or "Moderadamente drenado")
            pix = clasificacion_pixel_parcela(
                float(nodo["lat"]),
                float(nodo["lon"]),
                condiciones={
                    "ndvi": float(np.mean(zona["historial_zona"]["ndvi"])),
                    "ndwi": float(fisico.get("humedad_volumetrica_m3_m3", 0.25)) - 0.15,
                    "ph": suelo["ph"],
                    "arcilla_pct": suelo["arcilla_pct"],
                    "drenaje": drenaje,
                    "humedad": fisico.get("humedad_volumetrica_m3_m3", 0.25),
                    "ndvi_historico": zona["historial_zona"]["ndvi"],
                },
                tamano=16,
            )
            resumen.append({
                "municipio": str(nodo["municipio"]),
                "vocacion": str(nodo["vocacion"]),
                "lat": float(nodo["lat"]),
                "lon": float(nodo["lon"]),
                "ifa": round(float(ia["ifa_score"]), 4),
                "dictamen": _dictamen(float(ia["ifa_score"])),
                "clase_ia": ia["clase"],
                "clase_fao": fao_cls,
                "textura_usda": suelo["textura_usda"],
                "cultivo_detectado": pix["cultivo_detectado"],
                "labranza": lab_est,
                "pronostico_labranza": zona["labranza"]["pronostico_30d"]["clase"],
            })

        n = max(1, len(nodos))
        consolidado = CLASE_OPTIMO
        if any(p != CLASE_OPTIMO for p in pronosticos):
            consolidado = CLASE_EXCESO if CLASE_EXCESO in pronosticos else "Restringido (Déficit hídrico / Suelo endurecido)"

        return {
            "estado": estado,
            "nodos_evaluados": len(nodos),
            "ifa_medio": round(float(np.mean(ifas)), 4) if ifas else 0.0,
            "ifa_min": round(float(np.min(ifas)), 4) if ifas else 0.0,
            "ifa_max": round(float(np.max(ifas)), 4) if ifas else 0.0,
            "distribucion_clases_ia_pct": {k: round(100.0 * v / n, 1) for k, v in clases_ia.items()},
            "distribucion_clases_fao_pct": {k: round(100.0 * v / n, 1) for k, v in clases_fao.items()},
            "zonas_aptas": sum(1 for x in resumen if x["dictamen"].startswith("✅")),
            "zonas_condicionadas": sum(1 for x in resumen if x["dictamen"].startswith("⚠️")),
            "zonas_no_aptas": sum(1 for x in resumen if x["dictamen"].startswith("❌")),
            "porcentaje_labrado": round(100.0 * labrados / n, 1),
            "porcentaje_no_labrado": round(100.0 * (n - labrados) / n, 1),
            "pronostico_consolidado": consolidado,
            "nodos": resumen,
        }

    # ------------------------------------------------------------------ #
    # Nuevas API unificadas (retrocompatibles con evaluate_zone/state)
    # ------------------------------------------------------------------ #
    def _historial_2020(self, lat: float, lon: float, base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Serie mensual desde 2020-01 hasta hoy (≥ 60 meses)."""
        fin = date.today()
        fechas = pd.date_range(start="2020-01-01", end=fin.strftime("%Y-%m-01"), freq="MS")
        claves = [f.strftime("%Y-%m") for f in fechas]
        indices = serie_historica_indices(claves, lat, lon)
        ndvi = [f["ndvi"] for f in indices]
        # Si el maestro contiene datos reales, se prefieren para NDVI
        from src.models.ai_data_harvester import MASTER_PATH
        oni: List[float] = []
        if MASTER_PATH.exists():
            try:
                df = pd.read_parquet(MASTER_PATH)
                df = df[(np.isclose(df["lat"], lat, atol=0.01)) & (np.isclose(df["lon"], lon, atol=0.01))]
                mapa = {
                    str(f)[:7]: float(v) for f, v in zip(df["fecha_observacion"].astype(str), df["ndvi"])
                }
                ndvi = [round(mapa.get(c, v), 4) for c, v in zip(claves, ndvi)]
                oni_map = {
                    str(f)[:7]: float(v) for f, v in zip(df["fecha_observacion"].astype(str), df["oni"])
                }
                oni = [round(oni_map.get(c, 0.0), 4) for c in claves]
            except Exception as exc:
                logger.warning("No se pudo leer historical_master: %s", exc)
        if not oni:
            oni = [0.0] * len(claves)

        if base:
            precip_base = list(base.get("precipitacion_mm", []))
            ifa_base = list(base.get("ifa_estimado", []))
        else:
            precip_base, ifa_base = [], []
        return {
            "meses": len(claves),
            "fechas": claves,
            "ndvi": ndvi,
            "evi": [round(v * 0.75, 4) for v in ndvi],
            "ndwi": [f["ndti"] * 0.5 + 0.1 for f in indices],
            "ndti": [f["ndti"] for f in indices],
            "bsi": [f["bsi"] for f in indices],
            "precipitacion_mm": [
                precip_base[i] if i < len(precip_base) else 0.0 for i in range(len(claves))
            ],
            "ifa_estimado": [
                ifa_base[i] if i < len(ifa_base) else 0.0 for i in range(len(claves))
            ],
            "labrado_historico": [f["labrado_historico"] for f in indices],
            "oni": oni,
            "eventos_climaticos": [""] * len(claves),
            "fuente": "historical_master + fallback_calibrado",
        }

    def evaluar_por_zona(
        self,
        lat: float,
        lon: float,
        geojson: Optional[Mapping[str, Any]] = None,
        estado: Optional[str] = None,
        cultivo: str = "auto",
        fecha: str = DEFAULT_PLANT_DATE,
        delta_t: Optional[float] = None,
        delta_p: Optional[float] = None,
        forzar_fallback: bool = False,
    ) -> Dict[str, Any]:
        """Expediente completo: IA + FAO + tipo de suelo + píxeles + histórico 2020."""
        zona = self.evaluate_zone(
            lat=lat, lon=lon, geojson=geojson, estado=estado, cultivo=cultivo,
            fecha=fecha, delta_t=delta_t, delta_p=delta_p,
            forzar_fallback=forzar_fallback,
        )
        fisico = zona["aptitud_fao"]["caracterizacion_fisica_suelo_hidrico"]
        suelo = fisico["suelo"]
        drenaje = str(fisico.get("drenaje") or "Moderadamente drenado")
        tipo_suelo = {
            "textura_usda": suelo["textura_usda"],
            "taxonomia_wrb": taxonomia_wrb(
                suelo["textura_usda"], suelo["ph"], drenaje, suelo["arcilla_pct"]
            ),
            "arena_pct": suelo["arena_pct"],
            "limo_pct": suelo["limo_pct"],
            "arcilla_pct": suelo["arcilla_pct"],
            "drenaje": drenaje,
        }
        condiciones = {
            "ndvi": float(np.mean(zona["historial_zona"]["ndvi"])),
            "ndwi": float(fisico.get("humedad_volumetrica_m3_m3", 0.25)) - 0.15,
            "lswi": 0.12,
            "bsi": 0.12,
            "ndti": -0.02,
            "ph": suelo["ph"],
            "arcilla_pct": suelo["arcilla_pct"],
            "drenaje": drenaje,
            "humedad": fisico.get("humedad_volumetrica_m3_m3", 0.25),
            "ndvi_historico": zona["historial_zona"]["ndvi"],
        }
        pix = clasificacion_pixel_parcela(lat, lon, condiciones=condiciones, geojson=geojson)
        historial = self._historial_2020(lat, lon, zona["historial_zona"])
        zona["tipo_suelo"] = tipo_suelo
        zona["clasificacion_pixel"] = pix
        zona["historial_zona"] = historial
        zona["estado_ingesta"] = estado_ingesta()
        return zona

    def evaluar_por_estado(
        self,
        estado: str,
        cultivo: str = "auto",
        fecha: str = DEFAULT_PLANT_DATE,
        forzar_fallback: bool = False,
    ) -> Dict[str, Any]:
        """Agregado estatal con `desglose_zonas` y_exporta reportes."""
        resumen = self.evaluate_state(estado, cultivo, fecha)
        desglose: List[Dict[str, Any]] = []
        for nodo in resumen["nodos"]:
            municipio = next(
                m for m in GEO_CONFIG.municipalities if m["municipio"] == nodo["municipio"]
            )
            zona = self.evaluar_por_zona(
                lat=float(municipio["lat"]),
                lon=float(municipio["lon"]),
                estado=estado,
                cultivo=cultivo,
                fecha=fecha,
                forzar_fallback=forzar_fallback,
            )
            desglose.append({
                "zona_municipio": nodo["municipio"],
                "tipo_suelo_predominante": zona["tipo_suelo"]["textura_usda"],
                "taxonomia_wrb": zona["tipo_suelo"]["taxonomia_wrb"],
                "cultivo_recomendado": str(zona["aptitud_fao"]["zonificacion_aptitud_fao"]["cultivo_nombre"]),
                "cultivo_detectado": zona["clasificacion_pixel"]["cultivo_detectado"],
                "aptitud_zona": str(zona["aptitud_ia"]["clase"]),
                "estado_labranza": zona["labranza"]["estado_actual"]["clase"],
                "ifa": nodo["ifa"],
                "color_hex": zona["clasificacion_pixel"]["color_predominante"],
            })
        resumen["desglose_zonas"] = desglose
        resumen["estado_ingesta"] = estado_ingesta()
        resumen["exports"] = {
            "excel": exportar_historial_excel(resumen),
            "pdf": exportar_historial_pdf(resumen),
        }
        return resumen

    def sincronizar_y_reentrenar_manual(
        self,
        estado: Optional[str] = None,
        geojson: Optional[Mapping[str, Any]] = None,
        forzar_actualizacion: bool = True,
    ) -> Dict[str, Any]:
        """Ingesta de datos reales + reentrenamiento forzado (regimen manual)."""
        ingesta = self.harvester.ingesta_incremental(
            forzar_actualizacion=forzar_actualizacion,
            estado_nombre=estado or "Portuguesa",
        )
        from src.models.auto_learning import get_auto_learner

        # La ingesta ya la ejecutó este orquestador: se evita un segundo pase.
        resultado = get_auto_learner().run_once(
            force=True, ingesta_ya_realizada=True
        ) or {"status": "SKIPPED"}
        metricas = resultado.get("metricas_dl", {}) if isinstance(resultado, dict) else {}
        return {
            "ingesta": ingesta.model_dump(),
            "reentrenamiento": resultado,
            "nuevos_registros_reales": ingesta.registros_nuevos,
            "fuentes_consultadas": ingesta.fuentes_consultadas,
            "rmse": metricas.get("val_rmse"),
            "r2": metricas.get("val_r2"),
            "pesos_actualizados": str(resultado.get("status")) == "SUCCESS",
            "estado_ingesta": estado_ingesta(),
        }

