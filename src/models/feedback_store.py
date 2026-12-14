# Python 3.11 | Almacenamiento de feedback de campo para autoaprendizaje
"""Persistencia ligera (JSONL) de las correcciones/confirmaciones del usuario.

Cada muestra se convierte en una fila etiquetada compatible con el dataset del
pipeline de entrenamiento, de modo que el reentrenamiento semanal pueda
incorporar conocimiento real de campo sin depender de GEE.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from config.settings import ARTIFACTS_DIR, GEO_CONFIG

FEEDBACK_PATH = ARTIFACTS_DIR / "user_feedback.jsonl"

# Etiqueta completa -> IFA representativo (punto medio del rango de la clase)
CLASS_IFA_REFERENCE: dict[str, float] = {
    "Muy Apta (Clase I - Alto Rendimiento)": 0.80,
    "Apta (Clase II - Manejo Estándar)": 0.675,
    "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)": 0.51,
    "Restringida (Clase IV - Riesgo Edafoclimático)": 0.21,
}

# Opciones mostradas en la UI -> etiqueta completa usada por el pipeline
CLASS_UI_OPTIONS: dict[str, str] = {
    "Confirmar predicción": "",
    "Clase I (Muy Apta)": "Muy Apta (Clase I - Alto Rendimiento)",
    "Clase II (Apta)": "Apta (Clase II - Manejo Estándar)",
    "Clase III (Moderada)": "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)",
    "Clase IV (Restringida)": "Restringida (Clase IV - Riesgo Edafoclimático)",
}


def resolve_class_label(choice: str, predicted_label: str) -> str:
    """Resuelve la opción elegida en la UI a la etiqueta canónica del dataset."""
    mapped = CLASS_UI_OPTIONS.get(choice)
    if mapped:
        return mapped
    return predicted_label if predicted_label in CLASS_IFA_REFERENCE else choice


def _nearest_node(lat: float, lon: float) -> dict[str, Any]:
    return min(
        GEO_CONFIG.municipalities,
        key=lambda node: (float(node["lat"]) - lat) ** 2 + (float(node["lon"]) - lon) ** 2,
    )


class FeedbackStore:
    """Archivo JSONL concurrente: registro, consulta y consumo de muestras."""

    def __init__(self, path: Path = FEEDBACK_PATH) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if isinstance(record, dict):
                        records.append(record)
                except json.JSONDecodeError:
                    continue
        return records

    def add(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        record: dict[str, Any] = {
            "id": f"fb_{now.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}",
            "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "consumed": False,
            "consumed_by": None,
        }
        record.update(payload)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_all()

    def pending(self) -> list[dict[str, Any]]:
        return [r for r in self.all() if not r.get("consumed")]

    def count_pending(self) -> int:
        return len(self.pending())

    def count_verified(self) -> int:
        """Muestras con validación unificada de campo (clase + labranza)."""
        return sum(
            1 for r in self.pending() if r.get("validacion_unificada") is True
        )

    def add_unified(
        self,
        parametros: dict[str, Any],
        prediccion: dict[str, Any],
        clase_confirmada: str,
        clase_etiqueta: str,
        *,
        zona: str = "",
        estado: str = "",
        cultivo_confirmado: str = "",
        labranza_confirmada: str = "",
        nota: str = "",
        usuario: str = "anónimo",
    ) -> dict[str, Any]:
        """Registro compatible con validación de campo unificada (retrocompativo)."""
        return self.add(
            {
                "parametros": parametros,
                "vector_caracteristicas": dict(parametros),
                "prediccion": prediccion,
                "clase_confirmada": clase_confirmada,
                "clase_etiqueta": clase_etiqueta,
                "zona": zona,
                "estado": estado,
                "cultivo_confirmado": cultivo_confirmado,
                "labranza_confirmada": labranza_confirmada,
                "validacion_unificada": True,
                "nota": nota[:300],
                "usuario": usuario,
            }
        )

    def mark_consumed(self, ids: Iterable[str], retrain_id: str) -> int:
        target = set(ids)
        if not target:
            return 0
        with self._lock:
            records = self._read_all()
            changed = 0
            for record in records:
                if record.get("id") in target and not record.get("consumed"):
                    record["consumed"] = True
                    record["consumed_by"] = retrain_id
                    changed += 1
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for record in records:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        return changed

    def to_training_rows(
        self, records: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """Convierte feedback en filas etiquetadas del dataset agroclimático."""
        fuente = self.pending() if records is None else records
        now = datetime.now(timezone.utc)
        fecha = f"{now.year}-{now.month:02d}-01"
        rows: list[dict[str, Any]] = []

        for record in fuente:
            try:
                # Retrocompatibilidad: registros antiguos usan 'parametros';
                # los nuevos también guardan 'vector_caracteristicas'.
                params = record.get("parametros") or record.get("vector_caracteristicas") or {}
                if not params:
                    continue
                prediccion = record.get("prediccion", {})
                lat = float(params["lat"])
                lon = float(params["lon"])
                etiqueta = resolve_class_label(
                    str(record.get("clase_confirmada", "")),
                    str(prediccion.get("clase", "")),
                )
                if etiqueta not in CLASS_IFA_REFERENCE:
                    continue

                # Confirmar conserva el IFA predicho; corregir usa el valor representativo
                confirmada = str(record.get("clase_confirmada", "")).startswith("Confirmar")
                ifa_target = (
                    float(prediccion.get("ifa", CLASS_IFA_REFERENCE[etiqueta]))
                    if confirmada
                    else CLASS_IFA_REFERENCE[etiqueta]
                )
                ifa_target = min(1.0, max(0.0, ifa_target))

                dt = float(params.get("delta_temp_c", 0.0))
                dp = float(params.get("delta_precip_pct", 0.0))
                lst_efectiva = float(params["lst_c"]) + dt
                precip_efectiva = max(0.0, float(params["precip_mm"]) * (1.0 + dp / 100.0))
                node = _nearest_node(lat, lon)

                rows.append(
                    {
                        "_feedback": True,
                        "_feedback_id": record.get("id", ""),
                        "_zona": str(record.get("zona", "")),
                        "_estado": str(record.get("estado", "")),
                        "_cultivo": str(record.get("cultivo_confirmado", "")),
                        "_labranza": str(record.get("labranza_confirmada", "")),
                        "fecha": fecha,
                        "anio": now.year,
                        "mes": now.month,
                        "estado": str(node["estado"]),
                        "municipio": str(node["municipio"]),
                        "vocacion": str(node["vocacion"]),
                        "lat": lat,
                        "lon": lon,
                        "ndvi": float(params["ndvi"]),
                        "evi": float(params["evi"]),
                        "ndwi": float(params["ndwi"]),
                        "lst_c": round(lst_efectiva, 2),
                        "precip_mm": round(precip_efectiva, 2),
                        "soc_g_kg": float(params["soc_g_kg"]),
                        "ph_suelo": float(params["ph_suelo"]),
                        "cic_cmol_kg": float(params["cic_cmol_kg"]),
                        "ifa": round(ifa_target, 4),
                        "aptitud_siembra": etiqueta,
                    }
                )
            except (KeyError, TypeError, ValueError):
                # Una muestra mal formada no debe detener el reentrenamiento
                continue
        return rows
