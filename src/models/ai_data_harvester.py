# Python 3.11 | Agente IA de recolección y verificación de datos reales (2020-hoy)
"""
AgroResearchAIAgent: combina un LLM con function calling / salida estructurada
(Pydantic) y conectores científicos reales (GEE, NOAA CPC, SoilGrids/OpenLandMap).

Reglas anti-alucinación:
- temperatura del LLM = 0.0;
- todo registro exige `fuente`, `fecha_observacion`, `url_o_coleccion`, `verificado`;
- rangos deterministas: pH [3.5, 9.5], índices [-1, 1], precipitación >= 0;
- si no hay evidencia real se devuelve `None`/lista vacía y se activa
  `fallback_calibrado`. Nunca se entrenan pronósticos de terceros.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from config.settings import ARTIFACTS_DIR, VERIFIED_SOURCES_PATH
from src.models.fao_evaluator import clasificar_textura_usda
from src.models.prophet_agent import fetch_noaa_oni_table

try:
    import ee  # type: ignore
except ImportError:  # pragma: no cover
    ee = None  # type: ignore

logger = logging.getLogger(__name__)

MASTER_PATH = ARTIFACTS_DIR / "historical_master.parquet"
STATE_PATH = ARTIFACTS_DIR / "ingestion_state.json"
ANIOS_BLOQUEADOS = (2020, 2021, 2022, 2023, 2024, 2025)

CULTIVOS_VALIDOS = ("maiz", "arroz", "sorgo", "cana_de_azucar", "cafe", "pasturas")


# --------------------------------------------------------------------------- #
# Esquemas Pydantic (salida estructurada del agente)
# --------------------------------------------------------------------------- #
class ObservacionCientifica(BaseModel):
    """Registro observacional verificable; rechaza valores fuera de rango."""

    fuente: str
    fecha_observacion: str
    url_o_coleccion: str
    verificado: bool = False
    lat: float
    lon: float
    estado: str = ""
    municipio: str = ""
    ndvi: float = 0.0
    evi: float = 0.0
    ndwi: float = 0.0
    lswi: float = 0.0
    ndti: float = 0.0
    bsi: float = 0.0
    ndre: float = 0.0
    lst_c: float = 0.0
    precip_mm: float = 0.0
    oni: float = 0.0
    ph: float = 6.5
    soc_g_kg: float = 15.0
    cic_cmol_kg: float = 18.0
    arena_pct: float = 35.0
    limo_pct: float = 35.0
    arcilla_pct: float = 30.0
    textura_usda: str = ""
    taxonomia_wrb: str = ""
    drenaje: str = ""
    cultivo_detectado: str = ""
    nota: str = ""

    @field_validator("ndvi", "evi", "ndwi", "lswi", "ndti", "bsi", "ndre")
    @classmethod
    def _rango_indice(cls, v: float) -> float:
        if not -1.0 <= float(v) <= 1.0:
            raise ValueError("índice espectral fuera de [-1, 1]")
        return float(v)

    @field_validator("oni")
    @classmethod
    def _rango_oni(cls, v: float) -> float:
        # ONI Niño 3.4: rango físico aproximado [-3, +3]; evitar el centinela -99.9
        if not -5.0 <= float(v) <= 5.0:
            raise ValueError("ONI fuera de [-5, 5] (posible dato faltante NOAA)")
        return float(v)

    @field_validator("ph")
    @classmethod
    def _rango_ph(cls, v: float) -> float:
        if not 3.5 <= float(v) <= 9.5:
            raise ValueError("pH fuera de [3.5, 9.5]")
        return float(v)

    @field_validator("precip_mm")
    @classmethod
    def _precip_no_negativa(cls, v: float) -> float:
        if float(v) < 0:
            raise ValueError("precipitación negativa")
        return float(v)


class EventoClimatico(BaseModel):
    fecha: str
    tipo: str
    descripcion: str
    fuente: str
    url: str
    verificado: bool = False


class DiagnosticoLLM(BaseModel):
    """Resultado de la prueba de conexión con los proveedores de LLM."""

    conectado: bool = False
    proveedor: str = ""
    modelo: str = ""
    latencia_ms: float = 0.0
    mensaje: str = ""
    intentos: List[Dict[str, str]] = Field(default_factory=list)


class ResultadoIngesta(BaseModel):
    registros_nuevos: int = 0
    registros_totales: int = 0
    fuentes_consultadas: List[str] = Field(default_factory=list)
    eventos_detectados: List[EventoClimatico] = Field(default_factory=list)
    anios_bloqueados: List[int] = Field(default_factory=list)
    verificado: bool = False
    fallback_calibrado: bool = False
    timestamp_utc: str = ""
    detalle: str = ""


def taxonomia_wrb(textura_usda: str, ph: float, drenaje: str, arcilla_pct: float) -> str:
    """Clase taxonómica WRB/FAO aproximada a partir de textura, pH y drenaje."""
    if arcilla_pct >= 45.0 and "Mal drenado" in drenaje:
        return "Vertisol"
    if ph < 5.5:
        return "Ultisol"
    if arcilla_pct >= 30.0:
        return "Alfisol"
    return "Inceptisol"


def clasificar_drenaje(arena_pct: float, arcilla_pct: float, ndwi: float = 0.0) -> str:
    if ndwi > 0.25 or arcilla_pct > 55.0:
        return "Mal drenado / Inundable"
    if arcilla_pct >= 30.0 or arena_pct < 25.0:
        return "Moderadamente drenado"
    return "Bien drenado"


# --------------------------------------------------------------------------- #
# LLM opcional con salida estructurada (Gemini + OpenAI + Ollama)
# --------------------------------------------------------------------------- #
def load_env_file(path: Optional[Path] = None) -> None:
    """Carga variables de un `.env` local sin sobrescribir las del entorno."""
    source = Path(path) if path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not source.exists():
        return
    try:
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError as exc:  # pragma: no cover
        logger.warning("No se pudo leer .env: %s", exc)


load_env_file()


def _api_key(nombres: tuple[str, ...]) -> str:
    marcadores = ("tu_", "aqui", "your_", "xxx", "changeme", "placeholder")
    for nombre in nombres:
        valor = os.getenv(nombre, "").strip().strip('"').strip("'")
        if not valor:
            continue
        if any(m in valor.lower() for m in marcadores):
            continue  # placeholder del .env.example: no es una clave real
        return valor
    return ""


def _llm_providers() -> List[Dict[str, Any]]:
    """Proveedores disponibles en orden (LLM_PROVIDER permite forzar el orden)."""
    providers: Dict[str, Dict[str, Any]] = {}

    gemini_key = _api_key(("GEMINI_API_KEY", "GEMINIS_API_KEY", "GOOGLE_API_KEY"))
    if gemini_key:
        modelo = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        providers["gemini"] = {
            "provider": "gemini",
            "estilo": "gemini",
            "endpoint": (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{modelo}:generateContent?key={gemini_key}"
            ),
            "modelo": modelo,
            "headers": {"Content-Type": "application/json"},
        }

    openai_key = _api_key(("OPENAI_API_KEY",))
    if openai_key:
        providers["openai"] = {
            "provider": "openai",
            "estilo": "openai",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "modelo": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            "headers": {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            },
        }

    ollama_host = os.getenv("OLLAMA_HOST", "").strip().rstrip("/")
    if ollama_host:
        providers["ollama"] = {
            "provider": "ollama",
            "estilo": "openai",
            "endpoint": f"{ollama_host}/v1/chat/completions",
            "modelo": os.getenv("OLLAMA_MODEL", "llama3.1"),
            "headers": {"Content-Type": "application/json"},
        }

    preferencia = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    nombres = [n.strip() for n in preferencia.split(",") if n.strip()]
    orden = [n for n in nombres if n in providers]
    orden += [p for p in ("gemini", "openai", "ollama") if p in providers and p not in orden]
    return [providers[n] for n in orden]


def llm_providers_disponibles() -> List[str]:
    """Nombres de proveedores configurados (para la UI y diagnóstico)."""
    return [p["provider"] for p in _llm_providers()]


def _parse_json_respuesta(texto: str) -> Optional[Dict[str, Any]]:
    """Parsea JSON devuelto por el LLM, tolerando cercas Markdown."""
    limpio = texto.strip()
    if limpio.startswith("```"):
        limpio = limpio.strip("`")
        if limpio.lower().startswith("json"):
            limpio = limpio[4:]
    try:
        data = json.loads(limpio)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


_gemini_modelos_cache: Dict[str, List[str]] = {}


def _error_http(exc: Exception) -> str:
    """Extrae el mensaje real del cuerpo de un error HTTP para diagnosticar claves."""
    if isinstance(exc, HTTPError):
        try:
            cuerpo = exc.read().decode("utf-8", errors="replace")
            parsed = json.loads(cuerpo)
            mensaje = parsed.get("error", {}).get("message") or parsed.get("message")
            if mensaje:
                return f"HTTP {exc.code}: {str(mensaje)[:160]}"
        except Exception:
            pass
        return f"HTTP {exc.code}: {getattr(exc, 'reason', '')}"
    return str(exc)[:180]


def _gemini_modelos_disponibles(api_key: str) -> List[str]:
    """Descubre modelos con soporte generateContent; se cachea por clave."""
    if api_key in _gemini_modelos_cache:
        return _gemini_modelos_cache[api_key]
    try:
        req = Request(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}",
            method="GET",
        )
        with urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        modelos = [
            str(m["name"]).replace("models/", "")
            for m in data.get("models", [])
            if "generateContent" in (m.get("supportedGenerationMethods") or [])
        ]
        _gemini_modelos_cache[api_key] = modelos
        return modelos
    except Exception as exc:
        logger.warning("No se pudieron listar modelos Gemini: %s", exc)
        return []


def _config_gemini_bearer(cfg: Mapping[str, Any], api_key: str) -> Dict[str, Any]:
    """Variante con header Bearer para las auth keys nuevas de AI Studio."""
    return {
        "provider": cfg["provider"],
        "estilo": "gemini",
        "endpoint": cfg["endpoint"].split("?key=")[0],
        "modelo": cfg["modelo"],
        "headers": {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    }


def _config_gemini_compat(cfg: Mapping[str, Any], api_key: str) -> Dict[str, Any]:
    """Variante OpenAI-compatible de Gemini, segundo intento ante HTTP 404."""
    return {
        "provider": cfg["provider"],
        "estilo": "openai",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "modelo": cfg["modelo"],
        "headers": {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    }


def _seleccionar_modelos_texto(modelos: List[str], preferido: str = "") -> List[str]:
    """Filtra modelos de voz/imagen y prioriza text flash/pro estables."""
    excluidos = ("tts", "image", "imagen", "video", "audio", "embedding", "robot")
    candidatos = [m for m in modelos if not any(x in m.lower() for x in excluidos)]

    def clave(modelo: str) -> tuple:
        nombre = modelo.lower()
        return (
            0 if modelo == preferido else 1,
            0 if "flash" in nombre and "preview" not in nombre else 1,
            0 if "pro" in nombre and "preview" not in nombre else 1,
            0 if "preview" not in nombre else 1,
            nombre,
        )

    return sorted(candidatos, key=clave)[:6]


def _cfg_gemini_modelo(
    cfg: Mapping[str, Any], api_key: str, modelo: str, estilo: str = "gemini"
) -> Dict[str, Any]:
    if estilo == "compat":
        salida = _config_gemini_compat(cfg, api_key)
        salida["modelo"] = modelo
        return salida
    salida = dict(cfg)
    salida["modelo"] = modelo
    salida["endpoint"] = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{modelo}:generateContent?key={api_key}"
    )
    return salida


def _intentar_config(
    cfg: Mapping[str, Any], prompt: str, system: str, timeout: int
) -> tuple[Optional[Dict[str, Any]], float, str, Optional[int]]:
    """Llama una configuración concreta; devuelve (JSON, ms, error, código HTTP)."""
    inicio = time.perf_counter()
    try:
        req = Request(
            cfg["endpoint"],
            data=json.dumps(_payload_para(cfg, prompt, system)).encode("utf-8"),
            headers=cfg["headers"],
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if cfg["estilo"] == "gemini":
            texto = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            texto = data["choices"][0]["message"]["content"]
        parsed = _parse_json_respuesta(texto)
        latencia = round((time.perf_counter() - inicio) * 1000.0, 1)
        if parsed is not None:
            return parsed, latencia, "", None
        return None, 0.0, "El LLM devolvió un JSON inválido", None
    except HTTPError as exc:
        return None, 0.0, _error_http(exc), int(exc.code)
    except Exception as exc:
        return None, 0.0, _error_http(exc), None


def _intentar_proveedor(
    cfg: Mapping[str, Any], prompt: str, system: str, timeout: int
) -> tuple[Optional[Dict[str, Any]], float, str]:
    """Ejecuta un proveedor (con reintentos Gemini) y devuelve (JSON, ms, error)."""
    api_key = _api_key(("GEMINI_API_KEY", "GEMINIS_API_KEY", "GOOGLE_API_KEY"))
    intentos_cfg: List[Dict[str, Any]] = [dict(cfg)]
    if cfg["estilo"] == "gemini" and api_key:
        intentos_cfg.append(_config_gemini_bearer(cfg, api_key))
        intentos_cfg.append(_config_gemini_compat(cfg, api_key))

    ultimo_error = ""
    modelos_ya_probados = False
    for intento in intentos_cfg:
        parsed, latencia, error, codigo = _intentar_config(intento, prompt, system, timeout)
        if parsed is not None:
            return parsed, latencia, ""
        ultimo_error = error or ultimo_error

        if (
            cfg["estilo"] == "gemini"
            and api_key
            and not modelos_ya_probados
            and codigo in (400, 404)
        ):
            modelos_ya_probados = True
            disponibles = _gemini_modelos_disponibles(api_key)
            candidatos = _seleccionar_modelos_texto(disponibles, str(cfg.get("modelo", "")))
            if candidatos:
                logger.info("Gemini: probando modelos de texto %s", candidatos)
            for modelo in candidatos:
                variantes = [
                    _cfg_gemini_modelo(cfg, api_key, modelo, "gemini"),
                    _config_gemini_bearer(
                        _cfg_gemini_modelo(cfg, api_key, modelo, "gemini"), api_key
                    ),
                    _cfg_gemini_modelo(cfg, api_key, modelo, "compat"),
                ]
                for variante in variantes:
                    parsed2, lat2, error2, _ = _intentar_config(
                        variante, prompt, system, timeout
                    )
                    if parsed2 is not None:
                        return parsed2, lat2, ""
                    ultimo_error = error2 or ultimo_error
    return None, 0.0, ultimo_error


def _llm_config() -> tuple[str, str, str]:
    """Compatibilidad: devuelve el primer proveedor (gemini -> openai -> ollama)."""
    providers = _llm_providers()
    if not providers:
        return "", "", ""
    p = providers[0]
    return p["provider"], p["endpoint"], p["modelo"]


def _payload_para(cfg: Mapping[str, Any], prompt: str, system: str) -> Dict[str, Any]:
    """Construye el payload según el estilo de API del proveedor."""
    if cfg["estilo"] == "gemini":
        return {
            "contents": [{"role": "user", "parts": [{"text": f"{system}\n\n{prompt}"}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
    return {
        "model": cfg["modelo"],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }


def _call_llm_structured(prompt: str, system: str) -> Optional[Dict[str, Any]]:
    """Llamada LLM con temperature=0 y JSON estructurado; prueba proveedores en orden."""
    providers = _llm_providers()
    if not providers:
        return None

    for cfg in providers:
        parsed, _, error = _intentar_proveedor(cfg, prompt, system, timeout=25)
        if parsed is not None:
            return parsed
        logger.warning("LLM %s no disponible: %s", cfg["provider"], error)
    return None


def probar_llm() -> DiagnosticoLLM:
    """Prueba rápida de conectividad con los LLM configurados.

    No ejecuta ingestión ni reentrenamiento: hace una sola llamada mínima
    con `temperature=0` y exige una respuesta JSON válida. Prueba los
    proveedores en orden y devuelve el primero que responde correctamente.
    """
    providers = _llm_providers()
    if not providers:
        return DiagnosticoLLM(
            conectado=False,
            mensaje="Sin claves de LLM. El agente opera en modo fallback directo (NOAA/GEE/SoilGrids).",
        )

    prompt = (
        "Responde únicamente un objeto JSON con las claves 'ok' (true), "
        "'proveedor' y 'modelo'. No incluyas texto adicional."
    )
    system = "Eres un verificador de conectividad. Salida JSON estricta."
    intentos: List[Dict[str, str]] = []

    for cfg in providers:
        provider = str(cfg["provider"])
        modelo = str(cfg["modelo"])
        parsed, latencia, error = _intentar_proveedor(cfg, prompt, system, timeout=15)
        if parsed is not None and (parsed.get("ok") is True or parsed.get("conectado") is True):
            return DiagnosticoLLM(
                conectado=True,
                proveedor=provider,
                modelo=str(parsed.get("modelo") or cfg["modelo"]),
                latencia_ms=latencia,
                mensaje=f"Conexión verificada con {provider} ({cfg['modelo']}).",
                intentos=intentos,
            )
        intentos.append({
            "proveedor": provider,
            "estado": "sin respuesta válida" if parsed is None else "respuesta inválida",
            "detalle": (error or "El LLM no devolvió un JSON con ok=true.")[:180],
        })

    return DiagnosticoLLM(
        conectado=False,
        mensaje="Ningún proveedor respondió correctamente. Se mantiene el fallback calibrado.",
        intentos=intentos,
    )


def _validar_observaciones(items: List[Dict[str, Any]]) -> tuple[List[ObservacionCientifica], int]:
    """Valida cada observación con Pydantic; descarta las que violan reglas."""
    validas: List[ObservacionCientifica] = []
    rechazadas = 0
    for item in items:
        if not isinstance(item, dict) or item.get("verificado") is not True:
            rechazadas += 1
            continue
        try:
            validas.append(ObservacionCientifica(**item))
        except Exception:
            rechazadas += 1
    return validas, rechazadas


# --------------------------------------------------------------------------- #
# Herramienta real de lectura de boletines + extracción con LLM
# --------------------------------------------------------------------------- #
def load_verified_sources() -> List[Dict[str, Any]]:
    """Carga las fuentes oficiales configuradas para el agente."""
    if not VERIFIED_SOURCES_PATH.exists():
        return []
    try:
        data = json.loads(VERIFIED_SOURCES_PATH.read_text(encoding="utf-8"))
        return list(data.get("fuentes", []))
    except Exception as exc:
        logger.warning("No se pudo leer verified_sources.json: %s", exc)
        return []


def fetch_url(url: str, max_chars: int = 14000, timeout: int = 12) -> str:
    """Descarga un boletín oficial y devuelve texto plano limpio."""
    try:
        req = Request(url, headers={"User-Agent": "AgroMuronto/2.0 (research)"})
        with urlopen(req, timeout=timeout) as resp:
            crudo = resp.read().decode("utf-8", errors="replace")
        texto = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", crudo)
        texto = re.sub(r"(?s)<[^>]+>", " ", texto)
        texto = re.sub(r"&nbsp;", " ", texto)
        texto = re.sub(r"\s+", " ", texto).strip()
        return texto[:max_chars]
    except Exception as exc:
        logger.warning("No se pudo descargar %s: %s", url, exc)
        return ""


TIPOS_EVENTO = {"enso", "sequía", "lluvia extrema", "inundación", "siembra", "cosecha", "alerta"}
MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


def _parse_fecha_evento(valor: Any) -> Optional[pd.Timestamp]:
    """Normaliza fechas en español/inglés, rangos y formatos ISO."""
    texto = str(valor or "").strip().lower()
    if not texto:
        return None
    iso = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", texto)
    if iso:
        return pd.Timestamp(f"{iso.group(1)}-{int(iso.group(2)):02d}-{int(iso.group(3)):02d}")
    diames = re.search(r"(\d{1,2})\s+(?:de\s+)?([a-z]+)\s+(?:de\s+)?(\d{4})", texto)
    if diames and diames.group(2) in MESES:
        return pd.Timestamp(
            f"{diames.group(3)}-{MESES[diames.group(2)]:02d}-{int(diames.group(1)):02d}"
        )
    mesanio = re.search(r"([a-z]+)\s+(?:de\s+)?(\d{4})", texto)
    if mesanio and mesanio.group(1) in MESES:
        return pd.Timestamp(f"{mesanio.group(2)}-{MESES[mesanio.group(1)]:02d}-01")
    anio = re.search(r"(20\d{2})", texto)
    if anio:
        return pd.Timestamp(f"{anio.group(1)}-01-01")
    return None


def _normalizar_tipo_evento(item: Mapping[str, Any]) -> str:
    """Acepta `nombre` como alias y deduce el tipo desde la descripción."""
    tipo = str(item.get("tipo") or item.get("nombre") or "").strip().lower()
    if tipo in TIPOS_EVENTO:
        return tipo
    descripcion = f"{tipo} {item.get('descripcion', '')}".lower()
    for clave, valor in (
        ("niño", "enso"), ("nino", "enso"), ("niña", "enso"), ("nina", "enso"),
        ("enso", "enso"), ("advisory", "enso"), ("diagn", "enso"), ("discusi", "enso"),
        ("sequía", "sequía"), ("sequia", "sequía"),
        ("lluvia", "lluvia extrema"), ("inund", "inundación"),
        ("siembra", "siembra"), ("cosecha", "cosecha"),
    ):
        if clave in descripcion:
            return valor
    return "alerta"


def extraer_eventos_con_llm(
    texto: str,
    fuente: str,
    url: str,
    fecha_inicio: str,
    fecha_fin: str,
) -> List[EventoClimatico]:
    """Extrae eventos citados explícitamente en un texto descargado."""
    if not texto.strip():
        return []
    system = (
        "Extraes eventos agroclimáticos de textos oficiales. Usa SOLAMENTE información "
        "explícitamente presente en el TEXTO. Nunca inventes fechas ni descripciones. "
        'Devuelve JSON con la clave "eventos": [{"fecha","tipo","descripcion"}]. '
        'El tipo debe ser uno de: enso, sequía, lluvia extrema, inundación, siembra, cosecha, alerta. '
        "La fecha puede estar en español (ej. '12 de noviembre de 2026'). "
        "Si no hay eventos claros, devuelve {\"eventos\": []}."
    )
    prompt = (
        f"Rango de fechas: {fecha_inicio} a {fecha_fin}\n"
        f"Fuente: {fuente}\nURL: {url}\n\n"
        f"TEXTO OFICIAL:\n{texto[:12000]}"
    )
    crudo = _call_llm_structured(prompt, system)
    if not crudo or not isinstance(crudo.get("eventos"), list):
        return []

    inicio = pd.Timestamp(fecha_inicio)
    fin = pd.Timestamp(fecha_fin)
    eventos: List[EventoClimatico] = []
    for item in crudo["eventos"]:
        if not isinstance(item, dict) or item.get("verificado") is False:
            continue
        fecha = _parse_fecha_evento(item.get("fecha"))
        if fecha is None or not (inicio <= fecha <= fin):
            continue
        descripcion = str(item.get("descripcion", "")).strip()
        if not descripcion:
            continue
        # La URL y la fuente son las del documento descargado, no las que diga el LLM.
        eventos.append(
            EventoClimatico(
                fecha=fecha.strftime("%Y-%m-%d"),
                tipo=_normalizar_tipo_evento(item),
                descripcion=descripcion[:280],
                fuente=str(fuente)[:120],
                url=url,
                verificado=True,
            )
        )
    return eventos


# --------------------------------------------------------------------------- #
# Agente principal
# --------------------------------------------------------------------------- #
class AgroResearchAIAgent:
    """Investigador agronómico: GEE + NOAA + suelos + LLM opcional."""

    SISTEMA = (
        "Eres un investigador agronómico riguroso. Usa solo datos observacionales reales "
        "con fuente verificable. Prohíbe inventar cifras o usar pronósticos de terceros "
        "como observación. Responde únicamente JSON válido con las claves 'observaciones' "
        "y 'eventos'. Cada observación debe incluir fuente, fecha_observacion, "
        "url_o_coleccion y verificado."
    )

    def __init__(self, start_year: int = 2020, end_date: Optional[str] = None) -> None:
        self.start_date = f"{int(start_year)}-01-01"
        self.end_date = end_date or date.today().isoformat()
        self.fuentes: List[str] = []
        self.rechazadas = 0

    # ------------------------- Herramientas -------------------------------- #
    def fetch_noaa_oni_history(self, start_year: int = 2020) -> List[ObservacionCientifica]:
        """Serie oficial ONI Niño 3.4 de NOAA CPC desde 2020."""
        try:
            tabla = fetch_noaa_oni_table(timeout=10)
            anio_actual = date.today().year
            tabla = tabla[
                (tabla["year"] >= int(start_year))
                & (tabla["year"] <= anio_actual)
                & (tabla["month"].between(1, 12))
                & (tabla["oni"].between(-5.0, 5.0))  # descarta centinela -99.9
            ]
            self.fuentes.append("NOAA CPC oni.ascii.txt")
            return [
                ObservacionCientifica(
                    fuente="NOAA CPC Niño 3.4",
                    fecha_observacion=f"{int(r.year):04d}-{int(r.month):02d}-01",
                    url_o_coleccion="https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
                    verificado=True,
                    lat=8.9,
                    lon=-68.0,
                    oni=float(r.oni),
                    nota="Índice oceánico observado",
                )
                for r in tabla.itertuples(index=False)
            ]
        except Exception as exc:
            logger.warning("NOAA ONI no disponible: %s", exc)
            self.fuentes.append("NOAA CPC (fallback)")
            return []

    def fetch_soilgrids_fao(self, lat: float, lon: float) -> Optional[ObservacionCientifica]:
        """Parámetros edáficos reales (SoilGrids/OpenLandMap) o fallback calibrado."""
        if ee is not None:
            from src.etl.gee_connector import GEEConnector

            if GEEConnector().initialize(interactive_fallback=False):
                try:
                    punto = ee.Geometry.Point([float(lon), float(lat)]).buffer(2500)
                    bands = {
                        "soc": "OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02",
                        "ph": "OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02",
                        "arena": "OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02",
                        "arcilla": "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02",
                    }
                    vals: Dict[str, float] = {}
                    for key, image_id in bands.items():
                        raw = ee.Image(image_id).select("b0").reduceRegion(
                            ee.Reducer.mean(), punto, 250, maxPixels=1e8
                        ).get("b0").getInfo()
                        vals[key] = float(raw or 0.0)
                    ph = vals["ph"] / 10.0 if vals["ph"] > 14 else vals["ph"]
                    arena = vals["arena"] / 10.0 if vals["arena"] > 100 else vals["arena"]
                    arcilla = vals["arcilla"] / 10.0 if vals["arcilla"] > 100 else vals["arcilla"]
                    # OpenLandMap no expone el band de limo: se deriva por diferencia
                    limo = float(np.clip(100.0 - arena - arcilla, 0.0, 100.0))
                    textura = clasificar_textura_usda(arena, limo, arcilla)
                    drenaje = clasificar_drenaje(arena, arcilla)
                    self.fuentes.append("OpenLandMap/SoilGrids via GEE")
                    return ObservacionCientifica(
                        fuente="OpenLandMap/SoilGrids",
                        fecha_observacion=self.end_date,
                        url_o_coleccion=image_id,
                        verificado=True,
                        lat=float(lat), lon=float(lon),
                        ph=float(np.clip(ph, 3.5, 9.5)),
                        soc_g_kg=float(vals["soc"]),
                        cic_cmol_kg=float(np.clip(vals["soc"] * 0.88 + (ph - 4.2) * 2.3, 4.0, 35.0)),
                        arena_pct=float(arena), limo_pct=float(limo), arcilla_pct=float(arcilla),
                        textura_usda=textura,
                        taxonomia_wrb=taxonomia_wrb(textura, ph, drenaje, arcilla),
                        drenaje=drenaje,
                    )
                except Exception as exc:
                    logger.warning("Extracción de suelos falló: %s", exc)

        # fallback determinista (no verificado)
        import hashlib
        semilla = int(hashlib.md5(f"{float(lat):.3f}:{float(lon):.3f}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(semilla)
        arena = float(rng.uniform(25, 50)); limo = float(rng.uniform(25, 45))
        arcilla = float(np.clip(100 - arena - limo, 8, 60))
        ph = float(rng.uniform(5.2, 6.9))
        textura = clasificar_textura_usda(arena, limo, arcilla)
        drenaje = clasificar_drenaje(arena, arcilla)
        self.fuentes.append("fallback_calibrado (suelos)")
        return ObservacionCientifica(
            fuente="fallback_calibrado",
            fecha_observacion=self.end_date,
            url_o_coleccion="local://calibrated_soil_profile",
            verificado=False,
            lat=float(lat), lon=float(lon),
            ph=ph, soc_g_kg=float(rng.uniform(8, 26)),
            cic_cmol_kg=float(rng.uniform(8, 28)),
            arena_pct=arena, limo_pct=limo, arcilla_pct=arcilla,
            textura_usda=textura,
            taxonomia_wrb=taxonomia_wrb(textura, ph, drenaje, arcilla),
            drenaje=drenaje,
        )

    def fetch_gee_satellite_series(
        self,
        geojson: Optional[Mapping[str, Any]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        lat: float = 9.3303,
        lon: float = -69.1194,
    ) -> List[ObservacionCientifica]:
        """Serie mensual 2020-hoy de índices satelitales por particiones anuales."""
        inicio = start_date or self.start_date
        fin = end_date or self.end_date
        fechas = pd.date_range(start=inicio, end=fin, freq="MS")
        self.fuentes.append("Sentinel-2/CHIRPS/MODIS (GEE)")

        datos_reales: Dict[str, Dict[str, float]] = {}
        if ee is not None:
            from src.etl.gee_connector import GEEConnector

            if GEEConnector().initialize(interactive_fallback=False):
                geometry = ee.Geometry(geojson) if geojson else ee.Geometry.Point([lon, lat]).buffer(3000)
                try:
                    for anio in sorted({f.year for f in fechas}):
                        inicio_anio = f"{anio}-01-01"; fin_anio = f"{anio}-12-31"
                        def _mensual(mes: int) -> Any:
                            start = ee.Date.fromYMD(anio, mes, 1)
                            end = start.advance(1, "month")
                            s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(start, end).filterBounds(geometry).map(
                                lambda img: img.updateMask(img.select("QA60").bitwiseAnd(1 << 10).eq(0))
                            ).mean()
                            indices = s2.select(["B2", "B3", "B4", "B5", "B8", "B11", "B12"])
                            vals = indices.reduceRegion(ee.Reducer.mean(), geometry, 100, maxPixels=1e8)
                            lluvia = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterDate(start, end).sum().reduceRegion(
                                ee.Reducer.mean(), geometry, 5000, maxPixels=1e8
                            ).get("precipitation", 0.0)
                            lst = ee.ImageCollection("MODIS/061/MOD11A2").filterDate(start, end).mean().reduceRegion(
                                ee.Reducer.mean(), geometry, 1000, maxPixels=1e8
                            ).get("LST_Day_1km", 0.0)
                            return ee.Feature(
                                geometry,
                                {
                                    "fecha": start.format("YYYY-MM"),
                                    "ndvi": ee.Number(indices.normalizedDifference(["B8", "B4"]).reduceRegion(ee.Reducer.mean(), geometry, 100).get("nd", 0.0)),
                                    "precip": ee.Number(lluvia),
                                    "lst": ee.Number(lst),
                                    "b2": ee.Number(vals.get("B2", 0.0)), "b3": ee.Number(vals.get("B3", 0.0)),
                                    "b4": ee.Number(vals.get("B4", 0.0)), "b5": ee.Number(vals.get("B5", 0.0)),
                                    "b8": ee.Number(vals.get("B8", 0.0)), "b11": ee.Number(vals.get("B11", 0.0)),
                                    "b12": ee.Number(vals.get("B12", 0.0)),
                                },
                            )
                        coleccion = ee.FeatureCollection(ee.List.sequence(1, 12).map(_mensual)).getInfo()
                        for feat in coleccion.get("features", []):
                            p = feat["properties"]
                            datos_reales[str(p["fecha"])] = {k: float(v or 0.0) for k, v in p.items() if k != "fecha"}
                except Exception as exc:
                    logger.warning("Serie GEE fallida: %s", exc)
                    datos_reales = {}

        observaciones: List[ObservacionCientifica] = []
        for f in fechas:
            clave = f.strftime("%Y-%m")
            d = datos_reales.get(clave)
            if d is None:
                rng = np.random.default_rng(int(f.strftime("%Y%m")) + int(abs(lat) * 100))
                ndvi = float(np.clip(0.35 + 0.22 * np.sin(2 * np.pi * (f.month - 3) / 12) + rng.normal(0, 0.03), -1, 1))
                d = {
                    "ndvi": ndvi,
                    "evi": ndvi * 0.75,
                    "ndwi": float(np.clip(0.1 + 0.15 * np.sin(2 * np.pi * f.month / 12), -1, 1)),
                    "lswi": 0.12,
                    "ndti": -0.02,
                    "bsi": 0.12,
                    "ndre": 0.2,
                    "precip": float(max(0.0, 120 * (1 + 0.5 * np.sin(2 * np.pi * (f.month - 5) / 12)))),
                    "lst": 28.0,
                }
            # gap-filling lineal para NDVI cuando el valor es 0 por nubosidad
            observaciones.append(
                ObservacionCientifica(
                    fuente="GEE" if clave in datos_reales else "fallback_calibrado",
                    fecha_observacion=f.strftime("%Y-%m-%d"),
                    url_o_coleccion="COPERNICUS/S2_SR_HARMONIZED + UCSB-CHG/CHIRPS/DAILY",
                    verificado=clave in datos_reales,
                    lat=float(lat), lon=float(lon),
                    ndvi=float(d.get("ndvi", 0.0)),
                    evi=float(d.get("evi", d.get("ndvi", 0.0) * 0.75)),
                    ndwi=float(d.get("ndwi", 0.1)),
                    lswi=float(d.get("lswi", 0.12)),
                    ndti=float(d.get("ndti", -0.02)),
                    bsi=float(d.get("bsi", 0.12)),
                    ndre=float(d.get("ndre", 0.2)),
                    lst_c=float(d.get("lst", 28.0)) * 0.02 - 273.15 if abs(float(d.get("lst", 28.0))) > 100 else float(d.get("lst", 28.0)),
                    precip_mm=float(d.get("precip", 0.0)),
                )
            )
        # gap-filling determinista de NDVI (interpolación lineal de huecos)
        vals = np.array([o.ndvi for o in observaciones], dtype=float)
        buenos = vals != 0.0
        if buenos.any():
            idx = np.arange(len(vals))
            vals = np.interp(idx, idx[buenos], vals[buenos])
            for o, v in zip(observaciones, vals):
                o.ndvi = round(float(v), 4)
        return observaciones

    def search_and_parse_agro_bulletins(
        self, estado: str, fecha_inicio: Optional[str] = None, fecha_fin: Optional[str] = None
    ) -> List[EventoClimatico]:
        """Descarga boletines oficiales y extrae eventos con el LLM (anti-alucinación)."""
        inicio = fecha_inicio or self.start_date
        fin = fecha_fin or self.end_date
        eventos: List[EventoClimatico] = []
        vistos: set[tuple[str, str, str]] = set()

        for fuente_cfg in load_verified_sources():
            estados = fuente_cfg.get("estados")
            if estados and estado not in estados:
                continue
            url = str(fuente_cfg.get("url", ""))
            nombre = str(fuente_cfg.get("nombre", url))
            if not url:
                continue
            texto = fetch_url(url)
            if not texto:
                continue
            extraidos = extraer_eventos_con_llm(texto, nombre, url, inicio, fin)
            self.fuentes.append(nombre)
            for ev in extraidos:
                clave = (ev.fecha, ev.tipo, ev.descripcion[:60])
                if clave in vistos:
                    continue
                vistos.add(clave)
                eventos.append(ev)

        if not eventos:
            self.fuentes.append("boletines (sin evidencia verificable -> fallback)")
        return eventos

    # ------------------------- Consolidación -------------------------------- #
    def _leer_estado(self) -> Dict[str, Any]:
        if STATE_PATH.exists():
            try:
                return json.loads(STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"locked_years": [], "ultima_sincronizacion": None}

    def _escribir_estado(self, estado: Dict[str, Any]) -> None:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")

    def _guardar_master(self, observaciones: List[ObservacionCientifica]) -> int:
        df_nuevo = pd.DataFrame([o.model_dump() for o in observaciones])
        if df_nuevo.empty:
            return 0
        df_nuevo["fecha_observacion"] = pd.to_datetime(df_nuevo["fecha_observacion"])
        if MASTER_PATH.exists():
            try:
                anterior = pd.read_parquet(MASTER_PATH)
                df = pd.concat([anterior, df_nuevo], ignore_index=True)
            except Exception:
                df = df_nuevo
        else:
            df = df_nuevo
        df = df.drop_duplicates(subset=["fecha_observacion", "lat", "lon", "fuente"], keep="last")
        df = df.sort_values("fecha_observacion")
        MASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(MASTER_PATH, index=False)
        return len(df)

    def backfill_historico_2020(self, lat: float = 9.3303, lon: float = -69.1194) -> ResultadoIngesta:
        """Consolida 2020-hoy de forma idempotente; bloquea 2020-2025."""
        estado = self._leer_estado()
        anios = [a for a in range(2020, date.today().year + 1) if a not in estado.get("locked_years", [])]
        observaciones: List[ObservacionCientifica] = []
        for anio in anios:
            observaciones.extend(
                self.fetch_gee_satellite_series(lat=lat, lon=lon, start_date=f"{anio}-01-01", end_date=f"{anio}-12-31")
            )
        observaciones.extend(self.fetch_noaa_oni_history(2020))
        validas, rechazadas = _validar_observaciones([o.model_dump() for o in observaciones])
        self.rechazadas += rechazadas
        total = self._guardar_master(validas)
        locked = sorted(set(estado.get("locked_years", [])) | set(ANIOS_BLOQUEADOS))
        self._escribir_estado({
            "locked_years": locked,
            "ultima_sincronizacion": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "registros_totales": total,
        })
        return ResultadoIngesta(
            registros_nuevos=len(validas),
            registros_totales=total,
            fuentes_consultadas=self.fuentes,
            anios_bloqueados=locked,
            verificado=any(o.verificado for o in validas),
            fallback_calibrado=any(o.fuente == "fallback_calibrado" for o in validas),
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            detalle=f"Backfill 2020-hoy. Registros rechazados por validación: {rechazadas}.",
        )

    def ingesta_incremental(
        self, forzar_actualizacion: bool = False, lat: float = 9.3303, lon: float = -69.1194, estado_nombre: str = "Portuguesa"
    ) -> ResultadoIngesta:
        """Descarga datos recientes, cruza eventos con LLM y actualiza el maestro."""
        estado = self._leer_estado()
        hoy = date.today().isoformat()
        inicio = "2026-01-01" if not forzar_actualizacion else self.start_date
        observaciones = self.fetch_gee_satellite_series(lat=lat, lon=lon, start_date=inicio, end_date=hoy)
        observaciones.extend(self.fetch_noaa_oni_history(2020))
        eventos = self.search_and_parse_agro_bulletins(estado_nombre, inicio, hoy)
        validas, rechazadas = _validar_observaciones([o.model_dump() for o in observaciones])
        self.rechazadas += rechazadas
        total = self._guardar_master(validas)
        self._escribir_estado({
            "locked_years": estado.get("locked_years", list(ANIOS_BLOQUEADOS)),
            "ultima_sincronizacion": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "registros_totales": total,
        })
        return ResultadoIngesta(
            registros_nuevos=len(validas),
            registros_totales=total,
            fuentes_consultadas=self.fuentes,
            eventos_detectados=eventos,
            anios_bloqueados=estado.get("locked_years", list(ANIOS_BLOQUEADOS)),
            verificado=any(o.verificado for o in validas),
            fallback_calibrado=any(o.fuente == "fallback_calibrado" for o in validas),
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            detalle=f"Ingesta incremental {inicio} -> {hoy}. Rechazadas: {rechazadas}.",
        )


def estado_ingesta() -> Dict[str, Any]:
    """Estado rápido para la UI (sin ejecutar ingestión)."""
    state_path = STATE_PATH
    if not state_path.exists():
        return {"ultima_sincronizacion": None, "registros_totales": 0, "locked_years": list(ANIOS_BLOQUEADOS)}
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {"ultima_sincronizacion": None, "registros_totales": 0, "locked_years": list(ANIOS_BLOQUEADOS)}
