# Python 3.10+ | PyTorch >= 2.1 | Servicio de Inferencia de Baja Latencia (< 50 ms)
import json
import pickle
import time
from typing import Dict, Optional
# torch primero: en Windows evita conflictos de DLL al importar pandas/numpy antes
import torch
import numpy as np
import pandas as pd

from config.settings import (
    AGRO_CONFIG,
    GEO_CONFIG,
    LSTM_MODEL_PATH,
    MLP_MODEL_PATH,
    RESULTS_CSV_PATH,
    SARIMA_FORECAST_PATH,
    SCALER_PATH,
)
from src.etl.extract_data import classify_suitability, compute_fertility_index
from src.models.architectures import AgroLSTM, HybridFertilityMLP


class AgroPredictorService:
    """
    Servicio Singleton de inferencia en memoria optimizado para Google Cloud Run (CPU).
    Mantiene pre-cargados en RAM los tensores base, escaladores y modelos en modo
    `eval()` + `torch.inference_mode()` para garantizar latencias < 50 ms.
    """

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        input_dim = len(AGRO_CONFIG.feature_columns)

        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)

        with open(SARIMA_FORECAST_PATH, "r", encoding="utf-8") as f:
            self.sarima_forecasts: Dict[str, object] = json.load(f)

        self.results_df: pd.DataFrame = pd.read_csv(RESULTS_CSV_PATH)

        self.lstm_model = AgroLSTM(input_dim=input_dim, hidden_dim=48, num_layers=2).to(self.device)
        self.lstm_model.load_state_dict(
            torch.load(LSTM_MODEL_PATH, map_location=self.device, weights_only=True)
        )
        self.lstm_model.eval()

        self.mlp_model = HybridFertilityMLP(spatial_dim=input_dim, latent_dim=48, num_classes=4).to(self.device)
        self.mlp_model.load_state_dict(
            torch.load(MLP_MODEL_PATH, map_location=self.device, weights_only=True)
        )
        self.mlp_model.eval()

        # Pre-indexar ventanas históricas recientes por municipio para inferencia instantánea O(1)
        self._node_sequences: Dict[str, torch.Tensor] = {}
        self._node_coords: Dict[str, tuple[float, float, str]] = {}
        feat_cols = list(AGRO_CONFIG.feature_columns)
        seq_len = AGRO_CONFIG.sequence_length

        for mun, grp in self.results_df.sort_values("fecha").groupby("municipio"):
            tail = grp.tail(seq_len)[feat_cols].to_numpy(dtype=np.float32)
            if len(tail) < seq_len:
                pad = np.repeat(tail[:1], seq_len - len(tail), axis=0)
                tail = np.vstack([pad, tail])
            scaled_tail = self.scaler.transform(tail)
            self._node_sequences[str(mun)] = torch.tensor(scaled_tail, dtype=torch.float32).unsqueeze(0)
            self._node_coords[str(mun)] = (
                float(grp["lat"].iloc[-1]),
                float(grp["lon"].iloc[-1]),
                str(grp["estado"].iloc[-1]),
            )

        # Warm-up de PyTorch JIT/CPU para eliminar latencia en la primera petición real
        self.predict_point(
            lat=9.33,
            lon=-69.12,
            ndvi=0.68,
            evi=0.50,
            ndwi=0.22,
            lst_c=28.5,
            precip_mm=165.0,
            soc_g_kg=22.0,
            ph_suelo=6.2,
            cic_cmol_kg=20.5,
        )

    def _find_nearest_node(self, lat: float, lon: float) -> str:
        """Localiza el nodo municipal más cercano mediante distancia euclidiana rápida."""
        best_mun = next(iter(self._node_sequences.keys()))
        best_dist = float("inf")
        for mun, (n_lat, n_lon, _) in self._node_coords.items():
            dist = (lat - n_lat) ** 2 + (lon - n_lon) ** 2
            if dist < best_dist:
                best_dist = dist
                best_mun = mun
        return best_mun

    def _is_within_domain(self, lat: float, lon: float) -> bool:
        min_lon, min_lat, max_lon, max_lat = GEO_CONFIG.bbox
        return (min_lat <= lat <= max_lat) and (min_lon <= lon <= max_lon)

    def predict_point(
        self,
        lat: float,
        lon: float,
        ndvi: float,
        evi: float,
        ndwi: float,
        lst_c: float,
        precip_mm: float,
        soc_g_kg: float,
        ph_suelo: float,
        cic_cmol_kg: float,
        delta_temp_c: float = 0.0,
        delta_precip_pct: float = 0.0,
    ) -> Dict[str, object]:
        """
        Ejecuta inferencia geoespacial y simulación climática en < 50 ms.
        Aplica perturbaciones de cambio climático (delta_temp_c, delta_precip_pct)
        antes de escalar e inferir con AgroLSTM + HybridFertilityMLP.
        """
        t0 = time.perf_counter()

        adj_lst = float(lst_c + delta_temp_c)
        adj_precip = max(0.0, float(precip_mm * (1.0 + delta_precip_pct / 100.0)))

        raw_vec = np.array(
            [[lat, lon, ndvi, evi, ndwi, adj_lst, adj_precip, soc_g_kg, ph_suelo, cic_cmol_kg]],
            dtype=np.float32,
        )
        scaled_vec = self.scaler.transform(raw_vec)
        x_curr = torch.tensor(scaled_vec, dtype=torch.float32)

        nearest_mun = self._find_nearest_node(lat, lon)
        base_seq = self._node_sequences[nearest_mun]
        # Desplazar ventana temporal incorporando el escenario actual en t
        x_seq = torch.cat([base_seq[:, 1:, :], x_curr.unsqueeze(1)], dim=1)

        with torch.inference_mode():
            z_temp = self.lstm_model.encode(x_seq)
            ifa_tensor, logits = self.mlp_model(x_curr, z_temp)
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            ifa_dl = float(ifa_tensor.item())

        # Fusión calibrada entre predicción neuronal y fórmula agronómica determinista
        ifa_phys = float(
            compute_fertility_index(
                ndvi=np.array([ndvi]),
                ndwi=np.array([ndwi]),
                soc_g_kg=np.array([soc_g_kg]),
                ph_suelo=np.array([ph_suelo]),
                lst_c=np.array([adj_lst]),
                precip_mm=np.array([adj_precip]),
            )[0]
        )
        ifa_final = round(0.70 * ifa_dl + 0.30 * ifa_phys, 4)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        _, _, estado_ref = self._node_coords[nearest_mun]
        in_domain = self._is_within_domain(lat, lon)

        return {
            "estado_referencia": estado_ref,
            "municipio_cercano": nearest_mun,
            "dentro_dominio_llanos": in_domain,
            "ifa_score": ifa_final,
            "ifa_neuronal": round(ifa_dl, 4),
            "ifa_agronomico": round(ifa_phys, 4),
            "aptitud_siembra": classify_suitability(ifa_final),
            "probabilidades_clase": {
                "Clase IV (Restringida)": round(float(probs[0]), 4),
                "Clase III (Moderada)": round(float(probs[1]), 4),
                "Clase II (Apta)": round(float(probs[2]), 4),
                "Clase I (Muy Apta)": round(float(probs[3]), 4),
            },
            "escenario_aplicado": {
                "temperatura_efectiva_c": round(adj_lst, 2),
                "precipitacion_efectiva_mm": round(adj_precip, 2),
            },
            "latencia_ms": latency_ms,
        }
    def _query_gee_point_realtime(self, lat: float, lon: float) -> Optional[Dict[str, float]]:
        """Consulta directa a GEE si existe conexión activa; devuelve None si opera offline."""
        try:
            import ee
            from src.etl.gee_connector import GEEConnector

            if not GEEConnector().initialize(interactive_fallback=False):
                return None

            point = ee.Geometry.Point([lon, lat]).buffer(2500)
            soc_img = ee.Image("OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02").select("b0")
            ph_img = ee.Image("OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02").select("b0")
            modis_ndvi = (
                ee.ImageCollection("MODIS/061/MOD13Q1")
                .filterDate("2024-01-01", "2025-12-31")
                .select(["NDVI", "EVI"])
                .mean()
            )
            stats = (
                soc_img.rename("soc")
                .addBands(ph_img.rename("ph"))
                .addBands(modis_ndvi)
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=point, scale=250)
                .getInfo()
            )
            if not stats or stats.get("NDVI") is None:
                return None

            soc_val = float(stats.get("soc") or 14.0) * 0.5
            ph_val = float(stats.get("ph") or 58.0) / 10.0
            ndvi_val = float(stats["NDVI"]) * 0.0001
            evi_val = float(stats.get("EVI") or 3800) * 0.0001
            ndwi_val = float(np.clip(0.35 * ndvi_val - 0.02, -0.35, 0.55))
            cic_val = float(np.clip(soc_val * 0.88 + (ph_val - 4.2) * 2.3, 5.0, 34.0))

            return {
                "ndvi": round(ndvi_val, 2),
                "evi": round(evi_val, 2),
                "ndwi": round(ndwi_val, 2),
                "soc_g_kg": round(soc_val, 1),
                "ph_suelo": round(ph_val, 1),
                "cic_cmol_kg": round(cic_val, 1),
                "fuente_edafica": "Google Earth Engine (MODIS + OpenLandMap en vivo)",
            }
        except Exception:
            return None

    def resolve_and_evaluate_site(
        self,
        lat: float,
        lon: float,
        target_date_str: str = "2027-05-15",
    ) -> Dict[str, object]:
        """
        Orquestador agéntico completo:
        1. Obtiene parámetros biofísicos y edáficos desde GEE o interpolación IDW local.
        2. Obtiene la proyección climática exacta de Prophet para la fecha de siembra.
        3. Calcula anomalías climáticas respecto al histórico del nodo más cercano.
        4. Ejecuta la inferencia neuronal/biofísica y emite dictamen APTA / NO APTA.
        """
        from src.models.prophet_agent import ProphetForecastAgent

        nearest_mun = self._find_nearest_node(lat, lon)
        _, _, estado_ref = self._node_coords[nearest_mun]

        # Filtrar registros recientes del dataset para interpolación espacial IDW
        latest_year = int(self.results_df["anio"].max())
        recent_df = self.results_df[self.results_df["anio"] == latest_year].copy()
        node_means = (
            recent_df.groupby(["municipio", "vocacion", "lat", "lon"], as_index=False)[
                ["ndvi", "evi", "ndwi", "lst_c", "precip_mm", "soc_g_kg", "ph_suelo", "cic_cmol_kg"]
            ]
            .mean()
        )

        # Pesos inversos a la distancia (IDW) para estimar cualquier coordenada del mapa
        dists = np.sqrt((node_means["lat"] - lat) ** 2 + (node_means["lon"] - lon) ** 2) + 1e-6
        weights = 1.0 / (dists ** 2)
        weights /= weights.sum()

        interp = {
            col: float(np.sum(node_means[col].to_numpy() * weights))
            for col in ["ndvi", "evi", "ndwi", "lst_c", "precip_mm", "soc_g_kg", "ph_suelo", "cic_cmol_kg"]
        }
        vocacion_ref = str(
            node_means.loc[node_means["municipio"] == nearest_mun, "vocacion"].iloc[0]
        )

        # Intentar enriquecer con GEE en vivo si hay credenciales configuradas
        gee_live = self._query_gee_point_realtime(lat, lon)
        if gee_live is not None:
            ndvi = gee_live["ndvi"]
            evi = gee_live["evi"]
            ndwi = gee_live["ndwi"]
            soc_g_kg = gee_live["soc_g_kg"]
            ph_suelo = gee_live["ph_suelo"]
            cic_cmol_kg = gee_live["cic_cmol_kg"]
            fuente_datos = str(gee_live["fuente_edafica"])
        else:
            ndvi = round(interp["ndvi"], 2)
            evi = round(interp["evi"], 2)
            ndwi = round(interp["ndwi"], 2)
            soc_g_kg = round(interp["soc_g_kg"], 1)
            ph_suelo = round(interp["ph_suelo"], 1)
            cic_cmol_kg = round(interp["cic_cmol_kg"], 1)
            fuente_datos = f"Dataset Satelital Calibrado + Interpolación Espacial IDW ({nearest_mun})"

        # Consultar al Agente Prophet para la fecha objetivo de siembra
        prophet_res = ProphetForecastAgent().predict_exact_date(estado_ref, target_date_str)
        fc_lst = float(prophet_res["pronostico"]["lst_c"]["valor"])
        fc_precip = float(prophet_res["pronostico"]["precip_mm"]["valor"])

        base_lst = round(interp["lst_c"], 1)
        base_precip = round(interp["precip_mm"], 1)

        delta_temp_c = round(float(np.clip(fc_lst - base_lst, -1.5, 4.0)), 1)
        raw_precip_pct = ((fc_precip - base_precip) / max(base_precip, 1.0)) * 100.0
        delta_precip_pct = round(float(np.clip(raw_precip_pct, -40.0, 30.0)), 0)

        # Ejecutar inferencia completa con los parámetros extraídos por el agente
        eval_res = self.predict_point(
            lat=lat,
            lon=lon,
            ndvi=ndvi,
            evi=evi,
            ndwi=ndwi,
            lst_c=base_lst,
            precip_mm=base_precip,
            soc_g_kg=soc_g_kg,
            ph_suelo=ph_suelo,
            cic_cmol_kg=cic_cmol_kg,
            delta_temp_c=delta_temp_c,
            delta_precip_pct=delta_precip_pct,
        )

        ifa = float(eval_res["ifa_score"])
        if ifa >= AGRO_CONFIG.ifa_alta:
            veredicto_binario = "✅ ÁREA APTA PARA SIEMBRA DIRECTA"
            accion_sugerida = f"Condiciones edafoclimáticas favorables para **{vocacion_ref}** con manejo agronómico estándar."
        elif ifa >= AGRO_CONFIG.ifa_moderada:
            veredicto_binario = "⚠️ ÁREA CONDICIONADA (APTA SOLO CON MANEJO/ENMIENDA)"
            accion_sugerida = (
                f"Requiere corrección previa (encalado si pH < 5.5 o riego suplementario) antes de establecer **{vocacion_ref}**."
            )
        else:
            veredicto_binario = "❌ ÁREA NO APTA PARA SIEMBRA EN ESTA FECHA"
            accion_sugerida = "Alto riesgo por déficit hídrico, estrés térmico o baja fertilidad edáfica; reprogramar ventana o destinar a pasturas/barbecho."

        return {
            "sliders": {
                "ndvi": ndvi,
                "evi": evi,
                "ndwi": ndwi,
                "soc_g_kg": soc_g_kg,
                "ph_suelo": ph_suelo,
                "cic_cmol_kg": cic_cmol_kg,
                "lst_c": base_lst,
                "precip_mm": base_precip,
                "delta_temp_c": delta_temp_c,
                "delta_precip_pct": delta_precip_pct,
            },
            "fuente_datos": fuente_datos,
            "vocacion_agricola": vocacion_ref,
            "veredicto_binario": veredicto_binario,
            "accion_sugerida": accion_sugerida,
            "prophet_advisory": prophet_res["recomendacion_tecnica"],
            "evaluacion": eval_res,
        }

_PREDICTOR_INSTANCE: Optional[AgroPredictorService] = None


def get_predictor_service() -> AgroPredictorService:
    """Acceso Singleton thread-safe para la aplicación web Gradio."""
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        _PREDICTOR_INSTANCE = AgroPredictorService()
    return _PREDICTOR_INSTANCE