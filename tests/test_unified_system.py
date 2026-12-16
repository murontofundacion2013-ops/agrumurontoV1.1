# Python 3.11 | Pruebas del sistema unificado (sin internet ni GEE)
import torch  # primero: evita conflictos de DLL con reportlab/pandas en Windows
import json
import pandas as pd
import os
from pathlib import Path
from urllib.error import HTTPError

import pytest

import src.models.ai_data_harvester as harvester

# El orquestador importa torch; se carga primero para evitar conflictos de DLL en Windows
from src.models.system_orchestrator import AgroSystemOrchestrator
import scripts.retrain_weekly as retrainer
from scripts.retrain_weekly import _score_modelo
from src.models.ai_data_harvester import (
    ObservacionCientifica,
    AgroResearchAIAgent,
    clasificar_drenaje,
    taxonomia_wrb,
)
from src.models.drift_monitor import DriftMonitor, psi
from src.models.feedback_store import FeedbackStore
from src.models.report_exporter import exportar_historial_excel, exportar_historial_pdf
from src.models.tillage_analyzer import (
    CULTIVOS_PIXEL,
    CLASE_EXCESO,
    CLASE_LABRADO,
    CLASE_NO_LABRADO,
    clasificacion_pixel_parcela,
    clasificar_estado_suelo,
    pronosticar_labranza,
    serie_historica_indices,
)

CLASE_III = "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)"


class _FakeService:
    """Sirve 8 nodos por estado sin cargar pesos reales."""

    sarima_forecasts = {
        "estados": {
            estado: {"precip_mm": {"pronostico": [120.0] * 24}}
            for estado in ("Guárico", "Portuguesa")
        }
    }

    @staticmethod
    def _params() -> dict:
        return {
            "lat": 9.3303, "lon": -69.1194, "ndvi": 0.68, "evi": 0.50,
            "ndwi": 0.22, "lst_c": 28.5, "precip_mm": 165.0,
            "soc_g_kg": 22.5, "ph_suelo": 6.2, "cic_cmol_kg": 21.0,
            "delta_temp_c": 0.0, "delta_precip_pct": 0.0,
        }

    def resolve_and_evaluate_site(self, lat, lon, target_date_str):
        sliders = self._params()
        sliders["lat"], sliders["lon"] = lat, lon
        return {
            "sliders": sliders,
            "evaluacion": self.predict_point(**sliders),
            "veredicto_binario": "⚠️ CONDICIONADA",
        }

    @staticmethod
    def predict_point(**kwargs):
        ifa = float(kwargs["ndvi"])
        return {
            "ifa_score": round(ifa, 4),
            "ifa_neuronal": round(ifa, 4),
            "ifa_agronomico": round(ifa, 4),
            "aptitud_siembra": CLASE_III,
            "probabilidades_clase": {"Clase III (Moderada)": 1.0},
            "latencia_ms": 1.0,
        }


class _FakeProphet:
    @staticmethod
    def predict_exact_date(estado, target_date_str, future_oni=None):
        return {"pronostico": {"precip_mm": {"valor": 120.0}}}


def _orchestrator() -> AgroSystemOrchestrator:
    return AgroSystemOrchestrator(service=_FakeService(), prophet=_FakeProphet())


def test_clasificacion_y_pronostico_labranza() -> None:
    labrado = clasificar_estado_suelo(ndti=-0.05, bsi=0.30, ndvi=0.18)
    assert labrado["clase"] == CLASE_LABRADO
    assert 0.0 < labrado["confianza"] <= 1.0

    rastrojo = clasificar_estado_suelo(ndti=0.18, bsi=0.02, ndvi=0.30)
    assert rastrojo["clase"] == CLASE_NO_LABRADO

    exceso = pronosticar_labranza(labrado, precipitacion_30d_mm=180, humedad_proyectada=0.38)
    assert exceso["clase"] == CLASE_EXCESO
    assert "días" in exceso["ventana_sugerida"]


def test_historial_60_meses_con_eventos_labranza() -> None:
    fechas = [f"2022-{m:02d}" for m in range(1, 13)] * 5
    serie = serie_historica_indices(fechas, 9.3303, -69.1194)
    assert len(serie) == 60
    assert {f["fecha"] for f in serie} == set(fechas)
    assert any(f["labrado_historico"] for f in serie)
    assert all(-0.4 <= f["ndti"] <= 0.4 for f in serie)


def test_evaluacion_por_zona_y_estado() -> None:
    zona = _orchestrator().evaluate_zone(
        lat=9.3303, lon=-69.1194, estado="Portuguesa", cultivo="maiz",
        forzar_fallback=True,
    )
    assert {"contexto", "aptitud_ia", "aptitud_fao", "labranza", "clima", "historial_zona"} <= set(zona)
    historial = zona["historial_zona"]
    assert historial["meses"] == 60
    assert len(historial["labrado_historico"]) == 60
    assert len(historial["ifa_estimado"]) == 60

    estado = _orchestrator().evaluate_state("Portuguesa", cultivo="maiz")
    assert estado["estado"] == "Portuguesa"
    assert estado["nodos_evaluados"] == 8
    assert round(sum(estado["distribucion_clases_ia_pct"].values()), 1) == 100.0
    assert 0.0 <= estado["porcentaje_labrado"] <= 100.0


def test_feedback_unificado_compatible_con_reentrenamiento(tmp_path: Path) -> None:
    store = FeedbackStore(tmp_path / "feedback.jsonl")
    # Registro antiguo (solo 'parametros')
    store.add({
        "parametros": {
            "lat": 9.33, "lon": -69.12, "ndvi": 0.68, "evi": 0.5, "ndwi": 0.22,
            "lst_c": 28.5, "precip_mm": 165.0, "soc_g_kg": 22.5, "ph_suelo": 6.2,
            "cic_cmol_kg": 21.0, "delta_temp_c": 0.0, "delta_precip_pct": 0.0,
        },
        "prediccion": {"ifa": 0.49, "clase": CLASE_III},
        "clase_confirmada": "Confirmar predicción",
    })
    # Registro nuevo de validación unificada
    store.add_unified(
        parametros={
            "lat": 9.33, "lon": -69.12, "ndvi": 0.70, "evi": 0.5, "ndwi": 0.22,
            "lst_c": 28.5, "precip_mm": 165.0, "soc_g_kg": 22.5, "ph_suelo": 6.2,
            "cic_cmol_kg": 21.0, "delta_temp_c": 0.0, "delta_precip_pct": 0.0,
        },
        prediccion={"ifa": 0.52, "clase": CLASE_III},
        clase_confirmada="Clase II (Apta)",
        clase_etiqueta="Apta (Clase II - Manejo Estándar)",
        zona="Villa Bruzual (Turén)",
        estado="Portuguesa",
        cultivo_confirmado="maiz",
        labranza_confirmada=CLASE_LABRADO,
    )

    filas = store.to_training_rows()
    assert len(filas) == 2
    assert store.count_pending() == 2
    assert store.count_verified() == 1
    assert filas[1]["_zona"] == "Villa Bruzual (Turén)"
    assert filas[1]["_estado"] == "Portuguesa"
    assert filas[1]["_labranza"] == CLASE_LABRADO
    ids = [f["_feedback_id"] for f in filas]
    assert store.mark_consumed(ids, "retrain_test") == 2
    assert store.count_pending() == 0


# --------------------------------------------------------------------------- #
# Nuevos componentes: agente IA, píxeles, reportes y régimen dual
# --------------------------------------------------------------------------- #
class _FakeIngesta:
    registros_nuevos = 42
    fuentes_consultadas = ["NOAA CPC", "GEE (fallback)"]

    def model_dump(self) -> dict:
        return {
            "registros_nuevos": self.registros_nuevos,
            "fuentes_consultadas": self.fuentes_consultadas,
        }


class _FakeHarvester:
    def __init__(self) -> None:
        self.llamadas = 0

    def ingesta_incremental(self, **kwargs) -> _FakeIngesta:
        self.llamadas += 1
        return _FakeIngesta()


class _FakeLearner:
    def __init__(self) -> None:
        self.llamadas = 0
        self.ingesta_ya_realizada = None

    def run_once(self, force: bool = False, ingesta_ya_realizada: bool = False) -> dict:
        self.llamadas += 1
        self.ingesta_ya_realizada = ingesta_ya_realizada
        return {
            "status": "SUCCESS",
            "metricas_dl": {"val_rmse": 0.015, "val_r2": 0.985},
        }


def test_oni_rango_real_y_faltante(monkeypatch: pytest.MonkeyPatch) -> None:
    obs = ObservacionCientifica(
        fuente="NOAA", fecha_observacion="2026-10-01", url_o_coleccion="x",
        verificado=True, lat=8.9, lon=-68.0, oni=2.73,
    )
    assert obs.oni == 2.73
    with pytest.raises(Exception):
        ObservacionCientifica(
            fuente="NOAA", fecha_observacion="2026-10-01", url_o_coleccion="x",
            verificado=True, lat=8.9, lon=-68.0, oni=-99.9,
        )

    import pandas as pd

    tabla = pd.DataFrame([
        {"year": 2024, "month": 1, "oni": 1.2},
        {"year": 2024, "month": 2, "oni": -99.9},
        {"year": 2025, "month": 1, "oni": 2.73},
        {"year": 2030, "month": 1, "oni": 1.0},
    ])
    monkeypatch.setattr(harvester, "fetch_noaa_oni_table", lambda timeout=10: tabla)
    serie = AgroResearchAIAgent().fetch_noaa_oni_history(2020)
    assert len(serie) == 2
    assert [o.oni for o in serie] == [1.2, 2.73]


def test_agente_validacion_pydantic_y_suelo() -> None:
    obs = ObservacionCientifica(
        fuente="NOAA", fecha_observacion="2024-01-01",
        url_o_coleccion="https://www.cpc.ncep.noaa.gov/", verificado=True,
        lat=9.0, lon=-68.0, ph=6.2, ndvi=0.55, precip_mm=120.0,
    )
    assert obs.verificado is True
    with pytest.raises(Exception):
        ObservacionCientifica(
            fuente="X", fecha_observacion="2024-01-01", url_o_coleccion="x",
            verificado=True, lat=9.0, lon=-68.0, ph=12.0,
        )
    with pytest.raises(Exception):
        ObservacionCientifica(
            fuente="X", fecha_observacion="2024-01-01", url_o_coleccion="x",
            verificado=True, lat=9.0, lon=-68.0, ndvi=1.8,
        )
    assert taxonomia_wrb("Arcilloso", 6.0, "Mal drenado / Inundable", 50.0) == "Vertisol"
    assert taxonomia_wrb("Franco", 5.0, "Bien drenado", 25.0) == "Ultisol"
    assert clasificar_drenaje(40.0, 60.0) == "Mal drenado / Inundable"

    agente = AgroResearchAIAgent()
    oni = agente.fetch_noaa_oni_history(2024)
    assert isinstance(oni, list)
    suelo = agente.fetch_soilgrids_fao(9.33, -69.12)
    assert suelo is not None
    assert suelo.textura_usda
    assert suelo.taxonomia_wrb in {"Vertisol", "Alfisol", "Ultisol", "Inceptisol"}


def test_segmentacion_pixel_adaptativa() -> None:
    resultado = clasificacion_pixel_parcela(
        9.3303, -69.1194,
        condiciones={
            "ndvi": 0.6, "ndwi": 0.22, "ph": 6.3, "arcilla_pct": 30.0,
            "drenaje": "Bien drenado", "humedad": 0.24,
        },
        tamano=20,
    )
    desglose = resultado["desglose_cultivos_parcela"]
    assert desglose
    assert round(sum(d["porcentaje_lote"] for d in desglose), 1) == 100.0
    assert all(d["color_hex"] == CULTIVOS_PIXEL[d["codigo"]]["color"] for d in desglose)
    assert len(resultado["matriz_codigos"]) == 20
    # La misma parcela produce la misma matriz (determinista)
    otro = clasificacion_pixel_parcela(
        9.3303, -69.1194,
        condiciones={
            "ndvi": 0.6, "ndwi": 0.22, "ph": 6.3, "arcilla_pct": 30.0,
            "drenaje": "Bien drenado", "humedad": 0.24,
        },
        tamano=20,
    )
    assert otro["matriz_codigos"] == resultado["matriz_codigos"]


def test_expediente_zona_y_reportes(tmp_path: Path) -> None:
    zona = _orchestrator().evaluar_por_zona(
        lat=9.3303, lon=-69.1194, estado="Portuguesa", cultivo="maiz",
        forzar_fallback=True,
    )
    assert zona["tipo_suelo"]["textura_usda"]
    assert zona["tipo_suelo"]["taxonomia_wrb"] in {"Vertisol", "Alfisol", "Ultisol", "Inceptisol"}
    assert zona["historial_zona"]["meses"] >= 60
    assert "desglose_cultivos_parcela" in zona["clasificacion_pixel"]

    # Redirigimos los exportes a un directorio temporal para no ensuciar artefactos
    import src.models.report_exporter as exporter

    exporter.EXPORT_DIR = tmp_path
    xlsx = exportar_historial_excel(zona)
    pdf = exportar_historial_pdf(zona)
    assert Path(xlsx).exists() and Path(xlsx).stat().st_size > 1000
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 1000


def test_sincronizacion_manual_dispara_ingesta_y_reentrenamiento(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harvester = _FakeHarvester()
    learner = _FakeLearner()
    monkeypatch.setattr("src.models.auto_learning.get_auto_learner", lambda: learner)
    orchestrador = AgroSystemOrchestrator(
        service=_FakeService(), prophet=_FakeProphet(), harvester=harvester
    )
    resultado = orchestrador.sincronizar_y_reentrenar_manual(estado="Guárico")
    assert harvester.llamadas == 1
    assert learner.llamadas == 1
    assert learner.ingesta_ya_realizada is True
    assert resultado["nuevos_registros_reales"] == 42
    assert resultado["pesos_actualizados"] is True
    assert resultado["rmse"] == 0.015 and resultado["r2"] == 0.985


def test_estado_incluye_desglose_zonas() -> None:
    estado = _orchestrator().evaluar_por_estado("Guárico", cultivo="maiz", forzar_fallback=True)
    assert len(estado["desglose_zonas"]) == 8
    claves = {"zona_municipio", "tipo_suelo_predominante", "cultivo_detectado", "aptitud_zona", "estado_labranza"}
    assert claves.issubset(estado["desglose_zonas"][0])


# --------------------------------------------------------------------------- #
# Claves Gemini / OpenAI (sin red real)
# --------------------------------------------------------------------------- #
class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_llm_gemini_primero_y_fallback_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-fake")
    monkeypatch.setenv("LLM_PROVIDER", "gemini,openai")
    assert harvester.llm_providers_disponibles() == ["gemini", "openai"]

    vistos: list[str] = []

    def fake_urlopen(req, timeout=25):
        url = req.full_url
        vistos.append(url)
        if "generateContent" in url:
            return _FakeResponse({
                "candidates": [{"content": {"parts": [{"text": '{"eventos": []}'}]}}]
            })
        return _FakeResponse({
            "choices": [{"message": {"content": '{"eventos": []}'}}]
        })

    monkeypatch.setattr(harvester, "urlopen", fake_urlopen)
    resultado = harvester._call_llm_structured("prompt", "system")
    assert resultado == {"eventos": []}
    assert "generateContent" in vistos[0]
    assert len(vistos) == 1  # Gemini responde: no se llama a OpenAI

    # Si Gemini falla, se usa OpenAI como respaldo
    vistos.clear()

    def fake_urlopen_falla_gemini(req, timeout=25):
        url = req.full_url
        vistos.append(url)
        if "generativelanguage.googleapis.com" in url:
            if "models?key" in url:
                return _FakeResponse({"models": []})
            raise OSError("gemini caído")
        return _FakeResponse({
            "choices": [{"message": {"content": '{"eventos": [{"fecha": "2024-01-01"}]}'}}]
        })

    monkeypatch.setattr(harvester, "urlopen", fake_urlopen_falla_gemini)
    resultado2 = harvester._call_llm_structured("prompt", "system")
    assert resultado2 == {"eventos": [{"fecha": "2024-01-01"}]}
    assert len(vistos) >= 4 and "api.openai.com" in vistos[-1]


def test_prueba_conexion_llm_sin_claves(monkeypatch: pytest.MonkeyPatch) -> None:
    for nombre in (
        "GEMINI_API_KEY", "GEMINIS_API_KEY", "GOOGLE_API_KEY",
        "OPENAI_API_KEY", "OLLAMA_HOST", "LLM_PROVIDER",
    ):
        monkeypatch.delenv(nombre, raising=False)
    diag = harvester.probar_llm()
    assert diag.conectado is False
    assert "Sin claves" in diag.mensaje
    assert diag.intentos == []


def test_prueba_conexion_llm_gemini_y_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-fake")
    monkeypatch.setenv("LLM_PROVIDER", "gemini,openai")

    def fake_ok(req, timeout=15):
        return _FakeResponse({
            "candidates": [{"content": {"parts": [{"text": '{"ok": true, "modelo": "gemini-2.0-flash"}'}]}}]
        })

    monkeypatch.setattr(harvester, "urlopen", fake_ok)
    diag = harvester.probar_llm()
    assert diag.conectado is True
    assert diag.proveedor == "gemini"
    assert diag.modelo == "gemini-2.0-flash"
    assert diag.latencia_ms >= 0

    def fake_fallback(req, timeout=15):
        if "generativelanguage.googleapis.com" in req.full_url:
            if "models?key" in req.full_url:
                return _FakeResponse({"models": []})
            raise OSError("gemini caído")
        return _FakeResponse({
            "choices": [{"message": {"content": '{"ok": true, "modelo": "gpt-4o-mini"}'}}]
        })

    monkeypatch.setattr(harvester, "urlopen", fake_fallback)
    diag2 = harvester.probar_llm()
    assert diag2.conectado is True
    assert diag2.proveedor == "openai"
    assert diag2.intentos and diag2.intentos[0]["proveedor"] == "gemini"


def test_normalizacion_fechas_y_tipos_de_boletin() -> None:
    assert harvester._parse_fecha_evento("12 de noviembre de 2026") == pd.Timestamp("2026-11-12")
    assert harvester._parse_fecha_evento("Noviembre 2026") == pd.Timestamp("2026-11-01")
    assert harvester._parse_fecha_evento("12 November 2026") == pd.Timestamp("2026-11-12")
    assert harvester._normalizar_tipo_evento({
        "nombre": "Fortalecimiento de El Niño", "descripcion": "Anomalías cálidas"
    }) == "enso"
    assert harvester._normalizar_tipo_evento({
        "nombre": "Evento", "descripcion": "Lluvias intensas reportadas"
    }) == "lluvia extrema"


def test_boletines_extraccion_anti_alucinacion(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://www.cpc.ncep.noaa.gov/boletin.txt"
    monkeypatch.setattr(harvester, "fetch_url", lambda u, max_chars=14000, timeout=12: "Texto oficial con El Niño")
    monkeypatch.setattr(
        harvester,
        "_call_llm_structured",
        lambda prompt, system: {
            "eventos": [
                {
                    "fecha": "2026-06-15", "tipo": "ENSO", "descripcion": "El Niño continúa",
                    "fuente": "NOAA", "url": url, "verificado": True,
                },
                {
                    "fecha": "2026-06-15", "tipo": "sequía", "descripcion": "Séquía inventada",
                    "fuente": "NOAA", "url": "https://otro-sitio.com", "verificado": False,
                },
                {
                    "fecha": "2030-01-01", "tipo": "inundación", "descripcion": "Fuera de rango",
                    "fuente": "NOAA", "url": url, "verificado": True,
                },
                {
                    "fecha": "2026-06-16", "tipo": "alerta", "descripcion": "Sin verificar",
                    "fuente": "NOAA", "url": url, "verificado": False,
                },
            ]
        },
    )
    eventos = harvester.extraer_eventos_con_llm(
        "Texto oficial con El Niño", "NOAA", url, "2026-01-01", "2026-12-31"
    )
    assert len(eventos) == 1
    assert eventos[0].tipo == "enso"
    assert eventos[0].url == url


def test_agente_descarga_boletines_y_extrae(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://www.cpc.ncep.noaa.gov/boletin.txt"
    monkeypatch.setattr(
        harvester,
        "load_verified_sources",
        lambda: [{"nombre": "NOAA", "url": url, "estados": ["Portuguesa"]}],
    )
    monkeypatch.setattr(harvester, "fetch_url", lambda u: "Texto con lluvias extremas")
    monkeypatch.setattr(
        harvester,
        "extraer_eventos_con_llm",
        lambda texto, fuente, u, ini, fin: [
            harvester.EventoClimatico(
                fecha="2026-08-10", tipo="lluvia extrema", descripcion="Lluvias intensas",
                fuente=fuente, url=u, verificado=True,
            )
        ],
    )
    agente = harvester.AgroResearchAIAgent()
    eventos = agente.search_and_parse_agro_bulletins("Portuguesa", "2026-01-01", "2026-12-31")
    assert len(eventos) == 1
    assert "NOAA" in agente.fuentes


def test_gemini_404_descubre_modelo_valido(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-404-fake")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    harvester._gemini_modelos_cache.clear()
    urls: list[str] = []

    def fake(req, timeout=15):
        url = req.full_url
        urls.append(url)
        if "models?key" in url:
            return _FakeResponse({
                "models": [
                    {
                        "name": "models/gemini-2.5-flash-preview-tts",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-4-hydrogen",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            })
        if "gemini-2.0-flash:generateContent" in url:
            raise HTTPError(url, 404, "Not Found", {}, None)
        return _FakeResponse({
            "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]
        })

    monkeypatch.setattr(harvester, "urlopen", fake)
    diag = harvester.probar_llm()
    assert diag.conectado is True
    assert diag.proveedor == "gemini"
    assert any("gemini-4-hydrogen" in u for u in urls)
    assert not any("preview-tts" in u for u in urls)
    harvester._gemini_modelos_cache.clear()


def test_placeholders_no_cuentan_como_claves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "tu_clave_de_gemini_aqui")
    monkeypatch.setenv("OPENAI_API_KEY", "tu_clave_de_openai_aqui")
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert harvester.llm_providers_disponibles() == []
    assert harvester.probar_llm().conectado is False


def test_deduplicacion_evita_crecimiento_del_dataset() -> None:
    df = pd.DataFrame([
        {"fecha": "2026-05-01", "lat": 9.33, "lon": -69.12, "municipio": "A", "ndvi": 0.4},
        {"fecha": "2026-05-01", "lat": 9.33, "lon": -69.12, "municipio": "A", "ndvi": 0.7},
        {"fecha": "2026-06-01", "lat": 9.33, "lon": -69.12, "municipio": "A", "ndvi": 0.5},
    ])
    limpio = retrainer.deduplicar_dataset(df)
    assert len(limpio) == 2
    assert limpio.iloc[0]["ndvi"] == 0.7  # gana la observación real (última)


def test_observaciones_reales_entran_al_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    master = tmp_path / "historical_master.parquet"
    pd.DataFrame([
        {
            "fecha_observacion": "2026-05-01", "lat": 9.3303, "lon": -69.1194,
            "ndvi": 0.62, "evi": 0.48, "ndwi": 0.2, "lst_c": 28.5,
            "precip_mm": 165.0, "soc_g_kg": 22.0, "ph": 6.2, "cic_cmol_kg": 21.0,
            "verificado": True, "fuente": "GEE",
        },
        {
            "fecha_observacion": "2026-06-01", "lat": 9.3303, "lon": -69.1194,
            "ndvi": 0.0, "evi": 0.0, "ndwi": 0.0, "lst_c": 0.0,
            "precip_mm": 0.0, "soc_g_kg": 0.0, "ph": 6.2, "cic_cmol_kg": 21.0,
            "verificado": True, "fuente": "NOAA CPC Niño 3.4",
        },
    ]).to_parquet(master, index=False)
    monkeypatch.setattr(retrainer, "MASTER_PATH", master)
    filas = retrainer.cargar_observaciones_reales()
    assert len(filas) == 1
    assert "fecha" in filas.columns and "ph_suelo" in filas.columns
    assert filas.iloc[0]["ph_suelo"] == 6.2
    assert filas.iloc[0]["anio"] == 2026


def test_drift_monitor() -> None:
    referencia = [0.5 + 0.1 * (i % 10) / 10 for i in range(200)]
    monitor = DriftMonitor(referencia)
    for v in referencia[:30]:
        monitor.registrar(v)
    assert monitor.evaluar()["estado"] == "OK"
    for v in [0.95] * 30:
        monitor.registrar(v)
    resultado = monitor.evaluar()
    assert resultado["estado"] in {"AVISO", "CRÍTICO"}
    assert resultado["psi"] > psi(referencia[:30], referencia)
    assert _score_modelo({"val_r2": 0.98, "val_rmse": 0.02}) == 0.96


def test_llm_orden_forzado_y_carga_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-fake")
    monkeypatch.setenv("LLM_PROVIDER", "openai,gemini")
    assert harvester.llm_providers_disponibles() == ["openai", "gemini"]

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from_file\nAGRO_FEEDBACK_THRESHOLD=7\n", encoding="utf-8")
    monkeypatch.delenv("AGRO_FEEDBACK_THRESHOLD", raising=False)
    harvester.load_env_file(env_file)
    assert os.getenv("AGRO_FEEDBACK_THRESHOLD") == "7"
