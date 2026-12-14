# Python 3.11 | Monitoreo de drift de predicciones (Population Stability Index)
"""Detecta desplazamientos entre la distribución de entrenamiento y las predicciones recientes."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def psi(actual: Sequence[float], reference: Sequence[float], buckets: int = 10) -> float:
    """Population Stability Index entre dos distribuciones."""
    ref = np.asarray(reference, dtype=float)
    act = np.asarray(actual, dtype=float)
    ref = ref[np.isfinite(ref)]
    act = act[np.isfinite(act)]
    if ref.size == 0 or act.size == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, buckets + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, bins=edges)[0] / ref.size
    act_pct = np.histogram(act, bins=edges)[0] / act.size
    eps = 1e-6
    total = 0.0
    for r, a in zip(ref_pct, act_pct):
        total += (a - r) * np.log((a + eps) / (r + eps))
    return round(float(total), 4)


class DriftMonitor:
    """Compara predicciones recientes contra la referencia histórica."""

    def __init__(
        self,
        referencia: Sequence[float] | None = None,
        aviso: float = 0.10,
        critico: float = 0.20,
        ventana: int = 60,
    ) -> None:
        self.referencia = list(referencia or [])
        self.aviso = float(aviso)
        self.critico = float(critico)
        self.ventana = int(ventana)
        self.recientes: List[float] = []

    def registrar(self, valor: float) -> None:
        self.recientes.append(float(valor))
        if len(self.recientes) > self.ventana:
            self.recientes = self.recientes[-self.ventana:]

    def evaluar(self) -> Dict[str, Any]:
        valor = psi(self.recientes, self.referencia)
        if valor >= self.critico:
            estado = "CRÍTICO"
        elif valor >= self.aviso:
            estado = "AVISO"
        else:
            estado = "OK"
        return {
            "psi": valor,
            "estado": estado,
            "muestras": len(self.recientes),
            "referencia": len(self.referencia),
            "mensaje": (
                "Distribución estable" if estado == "OK"
                else "Revisar modelo: las predicciones se desplazaron"
            ),
        }
