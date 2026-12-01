from collections import deque
from datetime import datetime
from functools import lru_cache
from html import escape
import os
import threading
import time
from typing import Any, Tuple
import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:  # psutil es opcional: se usan métricas del proceso cuando no está instalado
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - entornos sin la dependencia opcional
    psutil = None  # type: ignore

from config.settings import GEO_CONFIG
from src.models.auto_learning import get_auto_learner
from src.models.feedback_store import CLASS_UI_OPTIONS, FeedbackStore, resolve_class_label
from src.models.predictor import get_predictor_service
from src.models.prophet_agent import ProphetForecastAgent
from src.models.snapshot_exporter import build_pre_retrain_snapshot
from src.ui.auth_view import build_login_panel
from src.ui.maps_plotter import (
    build_climate_forecast_figure,
    build_fertility_folium_map,
    build_state_comparison_figure,
)

VARIABLE_META: dict[str, tuple[str, str, str]] = {
    "precip_mm": ("Precipitación Mensual Equiv. (mm)", "#0284c7", "rgba(2, 132, 199, 0.16)"),
    "lst_c": ("Temperatura Superficial LST (°C)", "#d95f02", "rgba(217, 95, 2, 0.16)"),
    "ifa": ("Índice de Fertilidad Agronómica (IFA)", "#0d9488", "rgba(13, 148, 136, 0.18)"),
}

DEFAULT_MUNICIPALITY = "Villa Bruzual (Turén)"
DEFAULT_LAT = 9.3303
DEFAULT_LON = -69.1194
DEFAULT_PLANT_DATE = "2026-05-15"

MURONTO_CSS = """
.gradio-container {
    --body-background-color: #eef3f8 !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f1f5f9 !important;
    --body-text-color: #0f172a !important;
    --body-text-color-subdued: #334155 !important;
    --block-background-color: #ffffff !important;
    --block-title-text-color: #0f172a !important;
    --block-label-text-color: #0f172a !important;
    --input-background-color: #ffffff !important;
    --input-text-color: #0f172a !important;
    --table-even-background-color: #ffffff !important;
    --table-odd-background-color: #f8fafc !important;
    --border-color-primary: #cbd5e1 !important;
    background: linear-gradient(180deg, #eef3f8 0%, #f7fafc 100%) !important;
    color: #0f172a !important;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif !important;
}

.muronto-card {
    background: #ffffff !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 18px !important;
    padding: 18px !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.06) !important;
}

.muronto-card *,
.gradio-container label,
.gradio-container .prose,
.gradio-container .prose * {
    color: #0f172a !important;
}

.muronto-card code,
.gradio-container code {
    background: #e0f2fe !important;
    color: #0369a1 !important;
    padding: 2px 6px !important;
    border-radius: 5px !important;
    font-weight: 700 !important;
}

.muronto-result-box {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 14px;
    padding: 16px;
    color: #0f172a;
    margin: 10px 0 14px 0;
}

.muronto-result-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 10px;
}

.muronto-table {
    width: 100%;
    border-collapse: collapse;
    margin-bottom: 12px;
    font-size: 0.92rem;
}

.muronto-table th {
    background: #e2e8f0;
    color: #0f172a;
    font-weight: 700;
    text-align: left;
    padding: 9px 12px;
    border: 1px solid #cbd5e1;
}

.muronto-table td {
    background: #ffffff;
    color: #0f172a;
    padding: 9px 12px;
    border: 1px solid #e2e8f0;
}

.muronto-table tr:nth-child(even) td {
    background: #f8fafc;
}

.muronto-pill {
    display: inline-block;
    background: #e0f2fe;
    color: #0369a1;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
}

.muronto-quote {
    background: #f1f5f9;
    border-left: 4px solid #0284c7;
    padding: 10px 12px;
    border-radius: 0 8px 8px 0;
    color: #0f172a;
    font-size: 0.9rem;
}

.gradio-container .tab-nav button {
    color: #334155 !important;
    font-weight: 600 !important;
}

.gradio-container .tab-nav button.selected {
    color: #0284c7 !important;
    border-bottom-color: #0284c7 !important;
    font-weight: 700 !important;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 6px 0 14px 0;
}

.kpi-card {
    background: #ffffff !important;
    border: 1px solid #dbeafe;
    border-top: 3px solid #0284c7;
    border-radius: 14px;
    padding: 11px 13px;
    box-shadow: 0 4px 14px rgba(2, 132, 199, 0.06);
}

.kpi-card.accent-cyan {
    border-top-color: #06b6d4;
}

.kpi-card.accent-teal {
    border-top-color: #0d9488;
}

.kpi-card.accent-slate {
    border-top-color: #334155;
}

.kpi-title {
    font-size: 0.70rem;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 700;
}

.kpi-value {
    font-size: 1.2rem;
    font-weight: 800;
    color: #0f172a !important;
    margin-top: 3px;
}

.kpi-sub {
    font-size: 0.72rem;
    color: #64748b !important;
    margin-top: 2px;
}

button.primary, .muronto-cta button {
    background: linear-gradient(90deg, #0284c7 0%, #0ea5e9 55%, #06b6d4 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    border: none !important;
    border-radius: 10px !important;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.25) !important;
}

button.primary *, .muronto-cta button * {
    color: #ffffff !important;
}

button.secondary {
    background: #f1f5f9 !important;
    color: #0f172a !important;
    border: 1px solid #cbd5e1 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}

/* Barra superior de sesión */
.muronto-topbar {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 12px !important;
    padding: 2px 6px 12px 6px !important;
}

.muronto-topbar .session-badge p {
    margin: 0 !important;
    font-size: 0.86rem !important;
    color: #0f172a !important;
    font-weight: 600 !important;
}

.muronto-topbar .logout-btn {
    flex: 0 0 auto !important;
    min-width: 130px !important;
}

/* Monitor en tiempo real */
.live-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    margin-right: 6px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55);
    animation: muronto-pulse 1.8s infinite;
}

@keyframes muronto-pulse {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
    70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

.monitor-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 4px;
}

.monitor-clock {
    font-size: 0.78rem !important;
    color: #475569 !important;
    font-variant-numeric: tabular-nums;
}

.monitor-log {
    background: #0f172a !important;
    color: #e2e8f0 !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    font-size: 0.82rem !important;
    max-height: 210px;
    overflow-y: auto;
}

.monitor-log *,
.monitor-log .prose,
.monitor-log .prose * {
    color: #e2e8f0 !important;
}

.monitor-log code {
    background: #1e293b !important;
    color: #7dd3fc !important;
}

.monitor-hint {
    font-size: 0.78rem;
    color: #64748b !important;
    margin-top: 6px;
}

@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .muronto-topbar {
        flex-direction: column !important;
        align-items: flex-start !important;
    }
}
"""


class RuntimeTelemetry:
    """Telemetría ligera en memoria: latencias, eventos y salud del proceso."""

    def __init__(self, history_size: int = 90) -> None:
        self._lock = threading.Lock()
        self._latencies: deque[tuple[float, float]] = deque(maxlen=history_size)
        self._resources: deque[tuple[float, float | None, float | None]] = deque(maxlen=history_size)
        self._events: deque[str] = deque(maxlen=30)
        self._started_at = time.monotonic()
        self.total_inferences = 0
        self.total_errors = 0
        self.last_latency_ms: float | None = None

    @staticmethod
    def _stamp() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def record_inference(self, latencia_ms: Any, detalle: str = "") -> None:
        try:
            ms = float(latencia_ms)
        except (TypeError, ValueError):
            return
        now = time.time()
        with self._lock:
            self._latencies.append((now, ms))
            self.total_inferences += 1
            self.last_latency_ms = ms
            self._events.appendleft(f"`{self._stamp()}` · {detalle or 'Inferencia'} · `{ms:.1f} ms`")

    def record_event(self, detalle: str) -> None:
        with self._lock:
            self._events.appendleft(f"`{self._stamp()}` · {detalle}")

    def record_error(self, mensaje: str) -> None:
        limpio = escape(str(mensaje))[:180]
        with self._lock:
            self.total_errors += 1
            self._events.appendleft(f"`{self._stamp()}` · ⚠️ {limpio}")

    def snapshot(self) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            history = list(self._latencies)
            events = list(self._events)
            total = self.total_inferences
            errors = self.total_errors
            last = self.last_latency_ms
            uptime_s = time.monotonic() - self._started_at

            cpu_pct, ram_mb, ram_pct = _system_usage()
            self._resources.append((now, cpu_pct, ram_pct))
            resources = list(self._resources)

        values = sorted(v for _, v in history)
        p95 = values[min(len(values) - 1, int(0.95 * len(values)))] if values else 0.0
        avg = sum(values) / len(values) if values else 0.0
        rpm = sum(1 for t, _ in history if now - t <= 60.0)
        return {
            "history": history,
            "resources": resources,
            "events": events,
            "uptime_s": uptime_s,
            "total_inferences": total,
            "total_errors": errors,
            "rpm": rpm,
            "last_latency_ms": last,
            "avg_latency_ms": avg,
            "p95_latency_ms": p95,
            "cpu_pct": cpu_pct,
            "ram_mb": ram_mb,
            "ram_pct": ram_pct,
            "health": _compute_health(p95, cpu_pct, errors),
        }


def _system_usage() -> tuple[float | None, float | None, float | None]:
    """CPU/RAM del proceso. Usa psutil si está disponible y /proc/os.times si no."""
    if psutil is not None:
        try:
            process = psutil.Process(os.getpid())
            return (
                float(psutil.cpu_percent(interval=None)),
                float(process.memory_info().rss) / (1024.0 * 1024.0),
                float(process.memory_percent()),
            )
        except Exception:
            return None, None, None
    try:
        times = os.times()
        cpu_pct = 100.0 * (times.user + times.system) / max(time.monotonic(), 1.0)
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return cpu_pct, float(line.split()[1]) / 1024.0, None
    except Exception:
        pass
    return None, None, None


def _compute_health(p95_ms: float, cpu_pct: float | None, errors: int) -> float:
    score = 100.0
    score -= min(45.0, max(0.0, (p95_ms - 50.0) / 4.0))
    if cpu_pct is not None:
        score -= min(25.0, max(0.0, (cpu_pct - 80.0) / 2.0))
    score -= min(30.0, float(errors) * 3.0)
    return round(max(0.0, min(100.0, score)), 1)


def _fmt_metric(value: Any, suffix: str = "", decimals: int = 1) -> str:
    if value is None:
        return "N/D"
    return f"{float(value):.{decimals}f}{suffix}"


def _render_live_kpi_cards(snapshot: dict[str, Any]) -> str:
    uptime = int(snapshot["uptime_s"])
    hh, rem = divmod(uptime, 3600)
    mm, ss = divmod(rem, 60)
    cards = [
        ("Tiempo Activo", f"{hh:02d}:{mm:02d}:{ss:02d}", "Desde el arranque"),
        ("Inferencias", f"{snapshot['total_inferences']:,}", "Acumuladas"),
        ("Tasa (60 s)", f"{snapshot['rpm']}", "consultas/min"),
        ("Última Latencia", _fmt_metric(snapshot["last_latency_ms"], " ms"), "Objetivo &lt; 50 ms"),
        ("Latencia P95", _fmt_metric(snapshot["p95_latency_ms"], " ms"), "Ventana reciente"),
        ("CPU Proceso", _fmt_metric(snapshot["cpu_pct"], "%"), "Uso instantáneo"),
        ("RAM Proceso", _fmt_metric(snapshot["ram_mb"], " MB", 0), "Residente (RSS)"),
        ("Errores", f"{snapshot['total_errors']}", "Consultas fallidas"),
    ]
    accents = ["", " accent-cyan", " accent-teal", " accent-slate"] * 2
    html_cards = "\n".join(
        f'<div class="kpi-card{accents[i]}">'
        f'<div class="kpi-title">{escape(title)}</div>'
        f'<div class="kpi-value" style="font-size:1.05rem;">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
        for i, (title, value, sub) in enumerate(cards)
    )
    return (
        '<div class="monitor-header">'
        '<span class="kpi-title"><span class="live-dot"></span>TELEMETRÍA ACTIVA · ACTUALIZACIÓN AUTOMÁTICA</span>'
        "</div>"
        f'<div class="kpi-grid">{html_cards}</div>'
    )


def _render_live_events(events: list[str]) -> str:
    if not events:
        return "### Actividad reciente\n\n_Sin eventos aún. Ejecute una evaluación o consulte al agente Prophet._"
    return "### Actividad reciente\n\n" + "\n\n".join(f"- {escape(ev)}" for ev in events[:12])


def build_ifa_gauge_figure(ifa_score: float) -> go.Figure:
    """Velocímetro dinámico del índice IFA con umbrales agronómicos."""
    valor = max(0.0, min(1.0, float(ifa_score)))
    color = "#16a34a" if valor >= 0.60 else ("#d97706" if valor >= 0.42 else "#dc2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=valor,
            number={"valueformat": ".4f", "font": {"size": 25, "color": "#0f172a"}},
            delta={
                "reference": 0.60,
                "valueformat": ".4f",
                "increasing": {"color": "#16a34a"},
                "decreasing": {"color": "#dc2626"},
            },
            title={
                "text": "<b>Velocímetro IFA</b><br>"
                "<span style='font-size:10px'>Apta ≥ 0.60 · Condicionada ≥ 0.42</span>",
                "font": {"size": 12, "color": "#334155"},
            },
            gauge={
                "axis": {
                    "range": [0, 1],
                    "tickwidth": 1,
                    "tickcolor": "#64748b",
                    "tickfont": {"size": 10},
                },
                "bar": {"color": color, "thickness": 0.45},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 0.42], "color": "#fee2e2"},
                    {"range": [0.42, 0.60], "color": "#fef3c7"},
                    {"range": [0.60, 1.0], "color": "#d1fae5"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 2},
                    "thickness": 0.9,
                    "value": 0.60,
                },
            },
        )
    )
    fig.update_layout(template="plotly_white", height=255, margin=dict(l=25, r=25, t=60, b=25))
    return fig


def build_health_gauge_figure(health: float) -> go.Figure:
    """Velocímetro de salud operativa derivado de latencia, CPU y errores."""
    valor = max(0.0, min(100.0, float(health)))
    color = "#16a34a" if valor >= 80 else ("#d97706" if valor >= 55 else "#dc2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=valor,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 26, "color": "#0f172a"}},
            title={"text": "<b>Salud Operativa</b>", "font": {"size": 13, "color": "#334155"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": color, "thickness": 0.7},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 55], "color": "#fee2e2"},
                    {"range": [55, 80], "color": "#fef3c7"},
                    {"range": [80, 100], "color": "#d1fae5"},
                ],
            },
        )
    )
    fig.update_layout(template="plotly_white", height=210, margin=dict(l=18, r=18, t=35, b=8))
    return fig


def build_probability_figure(probabilidades: dict[str, Any]) -> go.Figure:
    """Barras horizontales legibles con la confianza por clase de aptitud."""
    orden = [
        ("Clase IV (Restringida)", "#dc2626"),
        ("Clase III (Moderada)", "#d97706"),
        ("Clase II (Apta)", "#0284c7"),
        ("Clase I (Muy Apta)", "#16a34a"),
    ]
    etiquetas: list[str] = []
    valores: list[float] = []
    colores: list[str] = []
    for nombre, color in orden:
        if nombre not in probabilidades:
            continue
        etiquetas.append(nombre)
        valores.append(float(probabilidades[nombre]) * 100.0)
        colores.append(color)

    fig = go.Figure(
        go.Bar(
            x=valores,
            y=etiquetas,
            orientation="h",
            marker_color=colores,
            text=[f"{v:.1f}%" for v in valores],
            textposition="outside",
            textfont=dict(size=11, color="#0f172a"),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=215,
        margin=dict(l=175, r=60, t=20, b=40),
        xaxis=dict(
            title="Confianza (%)",
            range=[0, 100],
            ticksuffix="%",
            gridcolor="#e2e8f0",
            tickfont=dict(size=10, color="#0f172a"),
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=11, color="#0f172a")),
        showlegend=False,
    )
    return fig


def build_live_performance_figure(snapshot: dict[str, Any]) -> go.Figure:
    """Series temporales en vivo: latencia de inferencia y consumo de recursos."""
    history = snapshot["history"]
    resources = snapshot["resources"]
    x_lat = [datetime.fromtimestamp(t) for t, _ in history]
    y_lat = [v for _, v in history]
    y_avg = [sum(y_lat[: i + 1]) / (i + 1) for i in range(len(y_lat))]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            "Latencia de inferencia (ms) · objetivo &lt; 50 ms",
            "Uso de recursos del proceso (%)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=x_lat,
            y=y_lat,
            mode="lines+markers",
            name="Latencia (ms)",
            line=dict(color="#0284c7", width=2),
            marker=dict(size=4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_lat,
            y=y_avg,
            mode="lines",
            name="Media móvil",
            line=dict(color="#94a3b8", width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=50,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1,
        annotation_text="Objetivo 50 ms",
        annotation_font_size=10,
        row=1,
        col=1,
    )

    x_res = [datetime.fromtimestamp(t) for t, _, _ in resources]
    cpu_vals = [c if c is not None else 0.0 for _, c, _ in resources]
    ram_vals = [r if r is not None else 0.0 for _, _, r in resources]
    fig.add_trace(
        go.Scatter(x=x_res, y=cpu_vals, mode="lines", name="CPU (%)", line=dict(color="#0d9488", width=2)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_res,
            y=ram_vals,
            mode="lines",
            name="RAM (%)",
            line=dict(color="#d95f02", width=1.8, dash="dot"),
        ),
        row=2,
        col=1,
    )
    if snapshot["cpu_pct"] is None:
        fig.add_annotation(
            text="CPU/RAM: instale psutil para métricas del sistema",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.12,
            showarrow=False,
            font=dict(size=11, color="#64748b"),
        )
    if not history:
        fig.add_annotation(
            text="Sin muestras aún: ejecute una evaluación en el simulador",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.82,
            showarrow=False,
            font=dict(size=12, color="#64748b"),
        )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=45, r=20, t=55, b=30),
    )
    fig.update_yaxes(title_text="ms", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1, range=[0, 100])
    return fig


def _parse_valid_date(date_str: str, fallback: str = DEFAULT_PLANT_DATE) -> tuple[str, pd.Timestamp, bool]:
    """Valida formato AAAA-MM-DD y devuelve (fecha_normalizada, timestamp, fue_valida)."""
    cleaned = (date_str or "").strip()
    try:
        ts = pd.to_datetime(cleaned, format="%Y-%m-%d", errors="raise")
        return ts.strftime("%Y-%m-%d"), ts, True
    except Exception:
        ts = pd.to_datetime(fallback, format="%Y-%m-%d")
        return fallback, ts, False


def _oni_phase_label(oni_val: float) -> str:
    if oni_val >= 0.5:
        return f"El Niño ({oni_val:+.2f}°C)"
    if oni_val <= -0.5:
        return f"La Niña ({oni_val:+.2f}°C)"
    return f"Neutro ({oni_val:+.2f}°C)"


def _oni_bar_color(oni_val: float) -> str:
    if oni_val >= 0.5:
        return "#e63946"
    if oni_val <= -0.5:
        return "#0284c7"
    return "#94a3b8"


def _render_prophet_result_html(
    fecha_consultada: str,
    estado: str,
    oni_aplicado: float,
    pronostico: dict[str, Any],
    recomendacion: str,
) -> str:
    ifa = pronostico["ifa"]
    precip = pronostico["precip_mm"]
    lst = pronostico["lst_c"]
    fase = escape(_oni_phase_label(float(oni_aplicado)))
    return f"""
    <div class="muronto-result-box">
        <div class="muronto-result-title">
            📊 Pronóstico Exacto para {escape(str(fecha_consultada))} — Estado <em>{escape(str(estado))}</em>
            (ONI: <span class="muronto-pill">{float(oni_aplicado):+.2f}</span> · {fase})
        </div>
        <table class="muronto-table">
            <thead>
                <tr>
                    <th>Variable Agroclimática</th>
                    <th>Valor Esperado</th>
                    <th>Intervalo de Confianza 95%</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td><strong>Índice de Fertilidad (IFA)</strong></td>
                    <td><span class="muronto-pill">{float(ifa['valor']):.4f}</span></td>
                    <td><span class="muronto-pill">[{float(ifa['ic_95_min']):.4f}, {float(ifa['ic_95_max']):.4f}]</span></td>
                </tr>
                <tr>
                    <td><strong>Precipitación Mensual Equiv.</strong></td>
                    <td><span class="muronto-pill">{float(precip['valor']):.2f} mm</span></td>
                    <td><span class="muronto-pill">[{float(precip['ic_95_min']):.2f}, {float(precip['ic_95_max']):.2f}] mm</span></td>
                </tr>
                <tr>
                    <td><strong>Temperatura Superficial (LST)</strong></td>
                    <td><span class="muronto-pill">{float(lst['valor']):.2f} °C</span></td>
                    <td><span class="muronto-pill">[{float(lst['ic_95_min']):.2f}, {float(lst['ic_95_max']):.2f}] °C</span></td>
                </tr>
            </tbody>
        </table>
        <div class="muronto-quote">{escape(str(recomendacion))}</div>
    </div>
    """


def _render_prophet_notice_html(mensaje: str, es_error: bool = False) -> str:
    borde = "#dc2626" if es_error else "#0284c7"
    fondo = "#fef2f2" if es_error else "#f0f9ff"
    return f"""
    <div class="muronto-result-box" style="background:{fondo}; border-left:4px solid {borde};">
        <div style="color:#0f172a; font-weight:600;">{escape(mensaje)}</div>
    </div>
    """


def _render_kpi_cards(
    ifa_score: float,
    aptitud: str,
    latencia_ms: Any,
    oni_val: float,
) -> str:
    return f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-title">IFA Proyectado</div>
            <div class="kpi-value">{ifa_score:.4f}</div>
            <div class="kpi-sub">Escala 0.00 – 1.00</div>
        </div>
        <div class="kpi-card accent-cyan">
            <div class="kpi-title">Aptitud de Siembra</div>
            <div class="kpi-value" style="font-size: 0.95rem;">{escape(str(aptitud))}</div>
            <div class="kpi-sub">Modelo Híbrido</div>
        </div>
        <div class="kpi-card accent-teal">
            <div class="kpi-title">Fase ENSO (ONI)</div>
            <div class="kpi-value" style="font-size: 0.95rem;">{escape(_oni_phase_label(oni_val))}</div>
            <div class="kpi-sub">NOAA Niño 3.4</div>
        </div>
        <div class="kpi-card accent-slate">
            <div class="kpi-title">Latencia Inferencia</div>
            <div class="kpi-value">{escape(str(latencia_ms))} ms</div>
            <div class="kpi-sub">Ejecución en CPU</div>
        </div>
    </div>
    """


def build_stress_comparison_figure(
    ifa_base: float,
    ifa_stress: float,
    precip_base: float,
    delta_precip_pct: float,
    lst_base: float,
    delta_temp_c: float,
) -> go.Figure:
    """Compara el escenario base frente al escenario climático simulado."""
    precip_stress = max(0.0, precip_base * (1.0 + delta_precip_pct / 100.0))
    lst_stress = lst_base + delta_temp_c

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Índice IFA", "Precipitación (mm/mes)", "Temp. LST (°C)"),
    )

    fig.add_trace(
        go.Bar(
            x=["Base (biofísico)", "Final (híbrido)"],
            y=[round(ifa_base, 4), round(ifa_stress, 4)],
            text=[f"{ifa_base:.4f}", f"{ifa_stress:.4f}"],
            textposition="outside",
            textfont=dict(size=10, color="#0f172a"),
            marker_color=["#94a3b8", "#0284c7"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=["Base", "Escenario"],
            y=[round(precip_base, 1), round(precip_stress, 1)],
            text=[f"{precip_base:.1f}", f"{precip_stress:.1f}"],
            textposition="outside",
            textfont=dict(size=10, color="#0f172a"),
            marker_color=["#bae6fd", "#0369a1"],
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            x=["Base", "Escenario"],
            y=[round(lst_base, 2), round(lst_stress, 2)],
            text=[f"{lst_base:.1f}", f"{lst_stress:.1f}"],
            textposition="outside",
            textfont=dict(size=10, color="#0f172a"),
            marker_color=["#fed7aa", "#ea580c"],
            showlegend=False,
        ),
        row=1,
        col=3,
    )

    fig.update_layout(
        template="plotly_white",
        height=275,
        margin=dict(l=45, r=105, t=55, b=45),
        bargap=0.45,
    )
    fig.update_yaxes(range=[0, max(0.65, ifa_base * 1.18)], row=1, col=1)
    fig.update_yaxes(range=[0, max(precip_base, precip_stress) * 1.18], row=1, col=2)
    fig.update_yaxes(range=[0, max(lst_base, lst_stress) * 1.18], row=1, col=3)
    return fig


def build_prophet_enso_plot(
    estado: str,
    target_date_str: str,
    variable: str = "precip_mm",
    future_oni: float | None = None,
    agent: ProphetForecastAgent | None = None,
) -> go.Figure:
    """Gráfica interactiva sincronizada: Serie agroclimática + Pronóstico ENSO + Índice ONI."""
    prophet_agent = agent or ProphetForecastAgent()
    df_plot = prophet_agent.get_series_for_plot(
        estado=estado,
        variable=variable,
        future_oni=future_oni,
    ).copy()
    df_plot["ds"] = pd.to_datetime(df_plot["ds"])

    y_label, line_color, fill_color = VARIABLE_META.get(variable, VARIABLE_META["precip_mm"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            f"Pronóstico Dinámico Ajustado por ENSO — {estado}",
            "Índice Oceánico ONI (NOAA Niño 3.4: El Niño >= +0.5 | La Niña <= -0.5)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=pd.concat([df_plot["ds"], df_plot["ds"][::-1]]),
            y=pd.concat([df_plot["yhat_upper"], df_plot["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor=fill_color,
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Intervalo 95% (ENSO)",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot["ds"],
            y=df_plot["yhat_base"],
            mode="lines",
            line=dict(color="#64748b", width=1.8, dash="dot"),
            name="Climatología Neutra (ONI = 0)",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df_plot["ds"],
            y=df_plot["yhat_enso"],
            mode="lines",
            line=dict(color=line_color, width=2.6),
            name="Pronóstico Ajustado (ENSO)",
        ),
        row=1,
        col=1,
    )

    obs = df_plot.dropna(subset=["y_obs"])
    if not obs.empty:
        fig.add_trace(
            go.Scatter(
                x=obs["ds"],
                y=obs["y_obs"],
                mode="markers",
                marker=dict(color="#0f172a", size=6, opacity=0.75),
                name="Observado Satelital",
            ),
            row=1,
            col=1,
        )

    oni_series = pd.to_numeric(df_plot["oni"], errors="coerce").fillna(0.0)
    fig.add_trace(
        go.Bar(
            x=df_plot["ds"],
            y=oni_series,
            marker_color=[_oni_bar_color(float(v)) for v in oni_series],
            name="Anomalía ONI (°C)",
        ),
        row=2,
        col=1,
    )

    fig.add_hline(y=0.5, line_dash="dash", line_color="#e63946", line_width=1, row=2, col=1)
    fig.add_hline(y=-0.5, line_dash="dash", line_color="#0284c7", line_width=1, row=2, col=1)

    _, target_ts, is_valid_date = _parse_valid_date(target_date_str, fallback="")
    if is_valid_date:
        fig.add_vline(
            x=target_ts.to_pydatetime(),
            line_width=2,
            line_dash="dash",
            line_color="#0284c7",
        )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=45, r=25, t=65, b=35),
        xaxis2=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=6, label="6M", step="month", stepmode="backward"),
                    dict(count=1, label="1A", step="year", stepmode="backward"),
                    dict(step="all", label="Todo"),
                ]
            ),
            rangeslider=dict(visible=True, thickness=0.05),
            type="date",
        ),
    )
    fig.update_yaxes(title_text=y_label, row=1, col=1)
    fig.update_yaxes(title_text="ONI (°C)", row=2, col=1)
    return fig


def _format_verdict_banner(
    veredicto: str,
    accion: str,
    fuente: str,
    vocacion: str,
    res: dict[str, Any],
    prophet_note: str = "",
    date_warning: str = "",
) -> str:
    warning_block = f"\n> ⚠️ {date_warning}\n" if date_warning else "\n"
    extra_prophet = f"\n- **Análisis Temporal Prophet:** {prophet_note}" if prophet_note else ""
    return (
        f"### {veredicto}\n"
        f"{warning_block}"
        f"**Dictamen Agronómico:** {accion}\n\n"
        f"- **Clasificación:** {res['aptitud_siembra']} | **IFA Final:** `{res['ifa_score']:.4f}` "
        f"(Neuronal: `{res['ifa_neuronal']:.4f}` | Biofísico: `{res['ifa_agronomico']:.4f}`)\n"
        f"- **Fuente de Datos:** {fuente}\n"
        f"- **Vocación Productiva:** {vocacion}\n"
        f"- **Nodo Cercano:** {res['municipio_cercano']} (*{res['estado_referencia']}*) | "
        f"**Latencia CPU:** `{res['latencia_ms']} ms`"
        f"{extra_prophet}"
    )


def _classify_manual_ifa(ifa: float) -> tuple[str, str]:
    if ifa >= 0.60:
        return (
            "✅ ÁREA APTA PARA SIEMBRA DIRECTA",
            "Los parámetros ajustados cumplen con el umbral agronómico óptimo.",
        )
    if ifa >= 0.42:
        return (
            "⚠️ ÁREA CONDICIONADA (APTA CON MANEJO/ENMIENDA)",
            "Se requiere manejo de suelos o riego suplementario según los parámetros simulados.",
        )
    return (
        "❌ ÁREA NO APTA PARA SIEMBRA",
        "Los parámetros simulados indican alto riesgo edafoclimático.",
    )


def create_gradio_app() -> gr.Blocks:
    """Interfaz AgroMüröntö interactiva en Gradio >= 4.20 sin barra superior."""
    service = get_predictor_service()
    prophet_agent = ProphetForecastAgent()
    node_names = [m["municipio"] for m in GEO_CONFIG.municipalities]
    default_oni = round(float(prophet_agent.get_latest_oni()), 2)
    telemetry = RuntimeTelemetry()
    feedback_store = FeedbackStore()

    @lru_cache(maxsize=32)
    def _cached_map_html(year_val: int | None, hl_key: tuple | None) -> str:
        highlight = None
        if hl_key is not None:
            highlight = {
                "lat": hl_key[0],
                "lon": hl_key[1],
                "ifa_score": hl_key[2],
                "aptitud_siembra": hl_key[3],
            }
        return build_fertility_folium_map(service.results_df, selected_year=year_val, highlight_point=highlight)

    initial_map_html = _cached_map_html(None, None)
    initial_comparison_fig = build_state_comparison_figure(service.results_df)
    initial_sarima_fig = build_climate_forecast_figure(service.sarima_forecasts, "Portuguesa")
    initial_prophet_fig = build_prophet_enso_plot(
        "Guárico", DEFAULT_PLANT_DATE, "precip_mm", default_oni, agent=prophet_agent
    )
    initial_stress_fig = build_stress_comparison_figure(0.65, 0.58, 165.0, -15.0, 28.5, 1.5)
    initial_ifa_gauge = build_ifa_gauge_figure(0.65)
    initial_prob_fig = build_probability_figure(
        {
            "Clase IV (Restringida)": 0.0,
            "Clase III (Moderada)": 0.0,
            "Clase II (Apta)": 0.0,
            "Clase I (Muy Apta)": 0.0,
        }
    )
    initial_kpis = _render_kpi_cards(0.65, "Moderadamente Apta", "—", default_oni)
    initial_prophet_html = _render_prophet_notice_html(
        "Presione 'Consultar Agente Prophet' o ajuste algún parámetro para actualizar."
    )
    initial_snapshot = telemetry.snapshot()
    initial_live_kpis = _render_live_kpi_cards(initial_snapshot)

    def on_filter_map(year_choice: str) -> str:
        year_val = None if year_choice.startswith("Todos") else int(year_choice)
        telemetry.record_event(f"Capa cartográfica actualizada · {year_choice}")
        return _cached_map_html(year_val, None)

    def on_change_forecast_state(estado: str) -> go.Figure:
        telemetry.record_event(f"Proyección SARIMA recalculada · {estado}")
        return build_climate_forecast_figure(service.sarima_forecasts, estado)

    def on_agent_analyze_coordinates(lat: float, lon: float, fecha_siembra: str):
        norm_date, _, is_valid = _parse_valid_date(fecha_siembra, fallback=DEFAULT_PLANT_DATE)
        date_warning = (
            f"Fecha '{fecha_siembra}' inválida; se usó '{norm_date}' (formato AAAA-MM-DD)."
            if not is_valid
            else ""
        )

        bundle = service.resolve_and_evaluate_site(
            lat=float(lat),
            lon=float(lon),
            target_date_str=norm_date,
        )
        s = bundle["sliders"]
        res = bundle["evaluacion"]
        telemetry.record_inference(
            res["latencia_ms"],
            f"Agente geoespacial · {res['municipio_cercano']} · IFA {float(res['ifa_score']):.4f}",
        )
        hl_key = (
            round(float(lat), 4),
            round(float(lon), 4),
            round(float(res["ifa_score"]), 4),
            str(res["aptitud_siembra"]),
        )
        updated_map = _cached_map_html(None, hl_key)
        banner = _format_verdict_banner(
            veredicto=bundle["veredicto_binario"],
            accion=bundle["accion_sugerida"],
            fuente=bundle["fuente_datos"],
            vocacion=bundle["vocacion_agricola"],
            res=res,
            prophet_note=bundle.get("prophet_advisory", ""),
            date_warning=date_warning,
        )
        kpis_html = _render_kpi_cards(
            ifa_score=float(res["ifa_score"]),
            aptitud=str(res["aptitud_siembra"]),
            latencia_ms=res["latencia_ms"],
            oni_val=default_oni,
        )
        stress_fig = build_stress_comparison_figure(
            ifa_base=float(res["ifa_agronomico"]),
            ifa_stress=float(res["ifa_score"]),
            precip_base=float(s["precip_mm"]),
            delta_precip_pct=float(s["delta_precip_pct"]),
            lst_base=float(s["lst_c"]),
            delta_temp_c=float(s["delta_temp_c"]),
        )
        gauge_fig = build_ifa_gauge_figure(float(res["ifa_score"]))
        return (
            norm_date,
            s["ndvi"],
            s["evi"],
            s["ndwi"],
            s["soc_g_kg"],
            s["ph_suelo"],
            s["cic_cmol_kg"],
            s["lst_c"],
            s["precip_mm"],
            s["delta_temp_c"],
            s["delta_precip_pct"],
            kpis_html,
            build_probability_figure(res["probabilidades_clase"]),
            banner,
            stress_fig,
            gauge_fig,
            updated_map,
        )

    def on_select_preset_and_autofill(mun_name: str, fecha_siembra: str):
        lat_val, lon_val = DEFAULT_LAT, DEFAULT_LON
        for m in GEO_CONFIG.municipalities:
            if m["municipio"] == mun_name:
                lat_val, lon_val = float(m["lat"]), float(m["lon"])
                break
        results = on_agent_analyze_coordinates(lat_val, lon_val, fecha_siembra)
        return (lat_val, lon_val, *results)

    def on_manual_override(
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
        delta_temp: float,
        delta_precip: float,
    ) -> Tuple[str, dict, str, go.Figure, go.Figure, str]:
        res = service.predict_point(
            lat=float(lat),
            lon=float(lon),
            ndvi=float(ndvi),
            evi=float(evi),
            ndwi=float(ndwi),
            lst_c=float(lst_c),
            precip_mm=float(precip_mm),
            soc_g_kg=float(soc_g_kg),
            ph_suelo=float(ph_suelo),
            cic_cmol_kg=float(cic_cmol_kg),
            delta_temp_c=float(delta_temp),
            delta_precip_pct=float(delta_precip),
        )
        telemetry.record_inference(
            res["latencia_ms"],
            f"Escenario manual · IFA {float(res['ifa_score']):.4f} · ΔT {float(delta_temp):+.1f}°C",
        )
        veredicto, accion = _classify_manual_ifa(float(res["ifa_score"]))
        hl_key = (
            round(float(lat), 4),
            round(float(lon), 4),
            round(float(res["ifa_score"]), 4),
            str(res["aptitud_siembra"]),
        )
        updated_map = _cached_map_html(None, hl_key)
        banner = _format_verdict_banner(
            veredicto=veredicto,
            accion=accion,
            fuente="Simulación Manual Interactiva",
            vocacion="Evaluación personalizada",
            res=res,
        )
        kpis_html = _render_kpi_cards(
            ifa_score=float(res["ifa_score"]),
            aptitud=str(res["aptitud_siembra"]),
            latencia_ms=res["latencia_ms"],
            oni_val=default_oni,
        )
        stress_fig = build_stress_comparison_figure(
            ifa_base=float(res["ifa_agronomico"]),
            ifa_stress=float(res["ifa_score"]),
            precip_base=float(precip_mm),
            delta_precip_pct=float(delta_precip),
            lst_base=float(lst_c),
            delta_temp_c=float(delta_temp),
        )
        gauge_fig = build_ifa_gauge_figure(float(res["ifa_score"]))
        return (
            kpis_html,
            build_probability_figure(res["probabilidades_clase"]),
            banner,
            stress_fig,
            gauge_fig,
            updated_map,
        )

    def on_apply_climate_preset(
        preset_name: str,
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
    ):
        presets = {
            "neutro": (0.0, 0.0),
            "nino": (1.8, -25.0),
            "nina": (-0.6, 20.0),
        }
        dt, dp = presets.get(preset_name, (0.0, 0.0))
        telemetry.record_event(f"Preset climático aplicado · {preset_name.upper()}")
        kpis_html, probs, banner, stress_fig, gauge_fig, map_out = on_manual_override(
            lat, lon, ndvi, evi, ndwi, lst_c, precip_mm, soc_g_kg, ph_suelo, cic_cmol_kg, dt, dp
        )
        return dt, dp, kpis_html, probs, banner, stress_fig, gauge_fig, map_out

    def on_query_prophet_agent(
        estado: str,
        fecha_str: str,
        var_plot: str,
        oni_val: float,
        current_fig: go.Figure | None,
    ):
        norm_date, _, is_valid = _parse_valid_date(fecha_str, fallback=DEFAULT_PLANT_DATE)
        if not is_valid:
            telemetry.record_error(f"Fecha inválida: {fecha_str}")
            err_html = _render_prophet_notice_html(
                f"Fecha inválida ('{fecha_str}'): use el formato AAAA-MM-DD (ej. {DEFAULT_PLANT_DATE}). "
                "Se conserva la última gráfica válida.",
                es_error=True,
            )
            return norm_date, err_html, current_fig or initial_prophet_fig

        t0 = time.perf_counter()
        try:
            res = prophet_agent.predict_exact_date(
                estado=estado,
                target_date_str=norm_date,
                future_oni=float(oni_val),
            )
            fig = build_prophet_enso_plot(
                estado=estado,
                target_date_str=norm_date,
                variable=var_plot,
                future_oni=float(oni_val),
                agent=prophet_agent,
            )
            html_out = _render_prophet_result_html(
                fecha_consultada=res["fecha_consultada"],
                estado=res["estado"],
                oni_aplicado=float(res["oni_aplicado"]),
                pronostico=res["pronostico"],
                recomendacion=res["recomendacion_tecnica"],
            )
            telemetry.record_inference(
                (time.perf_counter() - t0) * 1000.0,
                f"Prophet · {estado} · ONI {float(oni_val):+.2f} · {var_plot}",
            )
            return norm_date, html_out, fig
        except Exception as exc:
            telemetry.record_error(f"Prophet: {exc}")
            err_html = _render_prophet_notice_html(
                f"Error en consulta temporal: {exc}. Se conserva la última gráfica válida.",
                es_error=True,
            )
            return norm_date, err_html, current_fig or initial_prophet_fig

    def on_submit_feedback(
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
        delta_temp: float,
        delta_precip: float,
        clase_elegida: str,
        nota: str,
    ) -> str:
        """Registra una observación de campo que alimentará el próximo reentrenamiento."""
        params = {
            "lat": float(lat),
            "lon": float(lon),
            "ndvi": float(ndvi),
            "evi": float(evi),
            "ndwi": float(ndwi),
            "lst_c": float(lst_c),
            "precip_mm": float(precip_mm),
            "soc_g_kg": float(soc_g_kg),
            "ph_suelo": float(ph_suelo),
            "cic_cmol_kg": float(cic_cmol_kg),
            "delta_temp_c": float(delta_temp),
            "delta_precip_pct": float(delta_precip),
        }
        res = service.predict_point(**params)
        clase_predicha = str(res["aptitud_siembra"])
        clase_final = resolve_class_label(clase_elegida, clase_predicha)
        record = feedback_store.add(
            {
                "parametros": params,
                "prediccion": {
                    "ifa": float(res["ifa_score"]),
                    "clase": clase_predicha,
                    "probabilidades": res["probabilidades_clase"],
                },
                "clase_confirmada": clase_elegida,
                "clase_etiqueta": clase_final,
                "nota": (nota or "").strip()[:300],
                "usuario": (session_state.value or {}).get("email", "anónimo"),
            }
        )
        pendientes = feedback_store.count_pending()
        telemetry.record_event(f"Feedback registrado · {clase_final} · {record['id']}")
        return (
            f"✅ Muestra **{record['id']}** guardada como *{clase_final}*.\n\n"
            f"**{pendientes}** muestras pendientes. El autoaprendizaje dispara el reentrenamiento "
            "al alcanzar el umbral o al vencerse el ciclo semanal."
        )

    def _refresh_live_monitor(session: Any):
        """Callback del temporizador: publica telemetría viva solo con sesión activa."""
        if not session:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        snapshot = telemetry.snapshot()
        clock = f"Última actualización: {datetime.now():%H:%M:%S} · refresco automático cada 3 s"
        pending = feedback_store.count_pending()
        return (
            _render_live_kpi_cards(snapshot),
            build_live_performance_figure(snapshot),
            build_health_gauge_figure(snapshot["health"]),
            _render_live_events(snapshot["events"]),
            clock,
            f"🧠 **Feedback pendiente:** {pending} muestras · se reentrena al llegar al umbral o por ciclo semanal",
        )

    def on_retrain_now(session: Any) -> Tuple[str, str]:
        """Fuerza un reentrenamiento y devuelve el resultado audible."""
        pending_txt = f"🧠 **Feedback pendiente:** {feedback_store.count_pending()} muestras"
        if not session:
            return "⚠️ Inicie sesión para reentrenar.", pending_txt
        result = get_auto_learner().run_once(force=True)
        if result is None:
            return "ℹ️ Ya hay un reentrenamiento en curso.", pending_txt
        if result.get("status") == "SUCCESS":
            metrics = result.get("metricas_dl", {})
            detalle = (
                f"✅ **Reentrenamiento completado** `{result.get('retrain_id', '')}`\n\n"
                f"- RMSE: `{metrics.get('val_rmse')}` · R²: `{metrics.get('val_r2')}` · "
                f"Accuracy: `{metrics.get('val_accuracy')}`\n"
                f"- Registros: **{result.get('registros_entrenamiento')}** · "
                f"Feedback consumido: **{result.get('feedback_consumido', 0)}**\n"
                f"- Auditoría: `artifacts/retrain_history.jsonl`"
            )
        else:
            detalle = (
                f"⚠️ Reentrenamiento no completado: **{result.get('status')}** — "
                f"{result.get('reason', '')}"
            )
        telemetry.record_event(f"Reentrenamiento manual · {result.get('status')}")
        return detalle, f"🧠 **Feedback pendiente:** {feedback_store.count_pending()} muestras"

    with gr.Blocks(
        title="AgroMüröntö — Centro de Innovación para el Desarrollo",
        theme=gr.themes.Soft(primary_hue="sky", secondary_hue="cyan"),
        css=MURONTO_CSS,
    ) as demo:
        session_state = gr.State(value=None)
        login_container = gr.Column(visible=True, elem_classes=["muronto-card"])
        app_container = gr.Column(visible=False)

        with app_container:
            with gr.Row(elem_classes=["muronto-topbar"]):
                session_badge = gr.Markdown(visible=False, elem_classes=["session-badge"])
                logout_btn = gr.Button(
                    "🔒 Cerrar sesión",
                    variant="secondary",
                    size="sm",
                    visible=False,
                    elem_classes=["logout-btn"],
                )

            with gr.Tabs():
                # TAB 1: Zonificación Georreferenciada
                with gr.TabItem("🗺️ Zonificación Georreferenciada"):
                    with gr.Column(elem_classes=["muronto-card"]):
                        with gr.Row():
                            year_dropdown = gr.Dropdown(
                                choices=["Todos (2020-2025)", "2020", "2021", "2022", "2023", "2024", "2025"],
                                value="Todos (2020-2025)",
                                label="PERIODO SATELITAL",
                            )
                            refresh_map_btn = gr.Button(
                                "ACTUALIZAR CAPA CARTOGRÁFICA",
                                variant="primary",
                                elem_classes=["muronto-cta"],
                            )

                        map_html = gr.HTML(value=initial_map_html, label="Mapa Interactivo Folium")
                        comparison_plot = gr.Plot(
                            value=initial_comparison_fig,
                            label="Dinámica Comparativa Guárico vs. Portuguesa",
                        )
                        year_dropdown.change(fn=on_filter_map, inputs=[year_dropdown], outputs=[map_html])
                        refresh_map_btn.click(fn=on_filter_map, inputs=[year_dropdown], outputs=[map_html])

                # TAB 2: Simulador Agéntico y Escenarios
                with gr.TabItem("⚡ Simulador Agéntico de Parcela"):
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["muronto-card"]):
                            gr.Markdown("### 1. UBICACIÓN Y EXTRACCIÓN AGÉNTICA")
                            preset_mun = gr.Dropdown(
                                choices=node_names,
                                value=DEFAULT_MUNICIPALITY if DEFAULT_MUNICIPALITY in node_names else (node_names[0] if node_names else None),
                                label="NODO MUNICIPAL DE REFERENCIA",
                            )
                            with gr.Row():
                                lat_in = gr.Number(value=DEFAULT_LAT, label="LATITUD (°N)")
                                lon_in = gr.Number(value=DEFAULT_LON, label="LONGITUD (°W)")
                                target_plant_date = gr.Textbox(
                                    value=DEFAULT_PLANT_DATE,
                                    label="FECHA TENTATIVA (AAAA-MM-DD)",
                                )

                            agent_autofill_btn = gr.Button(
                                "CONSULTAR FUENTES (GEE/DATASET + PROPHET) Y EVALUAR",
                                variant="primary",
                                elem_classes=["muronto-cta"],
                            )

                            gr.Markdown("### 2. PARÁMETROS EDAFOCLIMÁTICOS")
                            with gr.Row():
                                ndvi_in = gr.Slider(0.10, 0.90, value=0.68, step=0.01, label="NDVI (VIGOR)")
                                evi_in = gr.Slider(0.05, 0.75, value=0.50, step=0.01, label="EVI")
                                ndwi_in = gr.Slider(-0.40, 0.60, value=0.22, step=0.01, label="NDWI (HUMEDAD)")

                            with gr.Row():
                                soc_in = gr.Slider(4.0, 35.0, value=22.5, step=0.5, label="CARBONO ORGÁNICO SOC (G/KG)")
                                ph_in = gr.Slider(4.2, 7.8, value=6.2, step=0.1, label="PH DEL SUELO")
                                cic_in = gr.Slider(4.0, 35.0, value=21.0, step=0.5, label="CIC (CMOL/KG)")

                            with gr.Row():
                                lst_in = gr.Slider(22.0, 40.0, value=28.5, step=0.2, label="TEMP. SUPERFICIAL LST (°C)")
                                precip_in = gr.Slider(0.0, 350.0, value=165.0, step=5.0, label="PRECIPITACIÓN BASE (MM/MES)")

                            gr.Markdown("### 3. ESCENARIO CLIMÁTICO Y PRESETS RÁPIDOS")
                            with gr.Row():
                                preset_neutral_btn = gr.Button("⚖️ Neutro (0°C / 0%)", size="sm")
                                preset_nino_btn = gr.Button("🔥 El Niño (+1.8°C / -25%)", size="sm")
                                preset_nina_btn = gr.Button("🌧️ La Niña (-0.6°C / +20%)", size="sm")

                            with gr.Row():
                                delta_t_in = gr.Slider(-1.5, 4.0, value=1.5, step=0.1, label="ANOMALÍA TÉRMICA ΔT (°C)")
                                delta_p_in = gr.Slider(-40.0, 30.0, value=-15.0, step=1.0, label="VARIACIÓN LLUVIA ΔP (%)")

                            predict_btn = gr.Button("RECALCULAR ESCENARIO MANUAL", variant="secondary")

                        with gr.Column(scale=1, elem_classes=["muronto-card"]):
                            kpi_box = gr.HTML(value=initial_kpis)
                            diagnosis_md = gr.Markdown(
                                "### Seleccione un municipio o pulse **Consultar Fuentes y Evaluar**."
                            )
                            stress_plot = gr.Plot(
                                value=initial_stress_fig,
                                label="Comparativa Base vs. Escenario Climático",
                            )
                            gauge_plot = gr.Plot(
                                value=initial_ifa_gauge,
                                label="Velocímetro IFA (Umbrales Agronómicos)",
                            )
                            prob_plot = gr.Plot(
                                value=initial_prob_fig,
                                label="Distribución de Probabilidad por Clase de Aptitud",
                            )
                            sim_map_html = gr.HTML(
                                value=initial_map_html,
                                label="Ubicación Georreferenciada de la Parcela",
                            )

                            gr.Markdown("### 4. FEEDBACK DE CAMPO (AUTOAPRENDIZAJE)")
                            gr.Markdown(
                                "Confirma el dictamen o corrige la clase con tu observación de campo. "
                                "Cada muestra se guarda y se usa en el próximo reentrenamiento."
                            )
                            feedback_choice = gr.Radio(
                                choices=list(CLASS_UI_OPTIONS.keys()),
                                value="Confirmar predicción",
                                label="¿EL DICTAMEN ES CORRECTO?",
                            )
                            feedback_note = gr.Textbox(
                                label="OBSERVACIÓN DE CAMPO (OPCIONAL)",
                                placeholder="Ej. Suelo encalado en 2025, humedad superior a la estimada...",
                                lines=2,
                            )
                            feedback_btn = gr.Button(
                                "💾 ENVIAR MUESTRA PARA REENTRENAMIENTO",
                                variant="secondary",
                            )
                            feedback_status = gr.Markdown(
                                f"Muestras pendientes: **{feedback_store.count_pending()}**"
                            )
                            feedback_btn.click(
                                fn=on_submit_feedback,
                                inputs=[
                                    lat_in, lon_in, ndvi_in, evi_in, ndwi_in, lst_in,
                                    precip_in, soc_in, ph_in, cic_in, delta_t_in,
                                    delta_p_in, feedback_choice, feedback_note,
                                ],
                                outputs=[feedback_status],
                            )

                    slider_and_output_targets = [
                        target_plant_date,
                        ndvi_in, evi_in, ndwi_in, soc_in, ph_in, cic_in,
                        lst_in, precip_in, delta_t_in, delta_p_in,
                        kpi_box, prob_plot, diagnosis_md, stress_plot, gauge_plot, sim_map_html,
                    ]

                    manual_inputs = [
                        lat_in, lon_in, ndvi_in, evi_in, ndwi_in,
                        lst_in, precip_in, soc_in, ph_in, cic_in,
                        delta_t_in, delta_p_in,
                    ]

                    preset_mun.change(
                        fn=on_select_preset_and_autofill,
                        inputs=[preset_mun, target_plant_date],
                        outputs=[lat_in, lon_in, *slider_and_output_targets],
                    )
                    agent_autofill_btn.click(
                        fn=on_agent_analyze_coordinates,
                        inputs=[lat_in, lon_in, target_plant_date],
                        outputs=slider_and_output_targets,
                    )
                    predict_btn.click(
                        fn=on_manual_override,
                        inputs=manual_inputs,
                        outputs=[kpi_box, prob_plot, diagnosis_md, stress_plot, gauge_plot, sim_map_html],
                    )

                    preset_neutral_btn.click(
                        fn=lambda *args: on_apply_climate_preset("neutro", *args),
                        inputs=[
                            lat_in, lon_in, ndvi_in, evi_in, ndwi_in,
                            lst_in, precip_in, soc_in, ph_in, cic_in,
                        ],
                        outputs=[delta_t_in, delta_p_in, kpi_box, prob_plot, diagnosis_md, stress_plot, gauge_plot, sim_map_html],
                    )
                    preset_nino_btn.click(
                        fn=lambda *args: on_apply_climate_preset("nino", *args),
                        inputs=[
                            lat_in, lon_in, ndvi_in, evi_in, ndwi_in,
                            lst_in, precip_in, soc_in, ph_in, cic_in,
                        ],
                        outputs=[delta_t_in, delta_p_in, kpi_box, prob_plot, diagnosis_md, stress_plot, gauge_plot, sim_map_html],
                    )
                    preset_nina_btn.click(
                        fn=lambda *args: on_apply_climate_preset("nina", *args),
                        inputs=[
                            lat_in, lon_in, ndvi_in, evi_in, ndwi_in,
                            lst_in, precip_in, soc_in, ph_in, cic_in,
                        ],
                        outputs=[delta_t_in, delta_p_in, kpi_box, prob_plot, diagnosis_md, stress_plot, gauge_plot, sim_map_html],
                    )

                # TAB 3: Pronósticos SARIMA
                with gr.TabItem("📈 Pronósticos Climáticos SARIMA"):
                    with gr.Column(elem_classes=["muronto-card"]):
                        state_selector = gr.Radio(
                            choices=["Portuguesa", "Guárico"],
                            value="Portuguesa",
                            label="ENTIDAD FEDERAL",
                        )
                        forecast_plot = gr.Plot(
                            value=initial_sarima_fig,
                            label="Series Temporales y Proyección SARIMA",
                        )
                        state_selector.change(
                            fn=on_change_forecast_state,
                            inputs=[state_selector],
                            outputs=[forecast_plot],
                        )

                # TAB 4: Agente Prophet + ENSO
                with gr.TabItem("🤖 Agente Prophet (Pronóstico Exacto ENSO)"):
                    with gr.Column(elem_classes=["muronto-card"]):
                        gr.Markdown(
                            "### CONSULTA TEMPORAL CONTINUA (PROPHET + REGRESOR ONI)\n"
                            "Evalúa la teleconexión histórica con El Niño / La Niña (NOAA ONI) y muestra la evolución temporal."
                        )
                        with gr.Row():
                            prophet_state = gr.Radio(
                                choices=["Portuguesa", "Guárico"],
                                value="Guárico",
                                label="ENTIDAD FEDERAL",
                            )
                            prophet_date = gr.Textbox(
                                value=DEFAULT_PLANT_DATE,
                                label="FECHA EXACTA OBJETIVO (AAAA-MM-DD)",
                            )
                            prophet_var = gr.Radio(
                                choices=[
                                    ("Precipitación (mm)", "precip_mm"),
                                    ("Temperatura LST (°C)", "lst_c"),
                                    ("Fertilidad (IFA)", "ifa"),
                                ],
                                value="precip_mm",
                                label="VARIABLE EN GRÁFICA",
                            )
                        with gr.Row():
                            prophet_oni_slider = gr.Slider(
                                minimum=-2.0,
                                maximum=2.5,
                                value=default_oni,
                                step=0.1,
                                label="ÍNDICE ONI PROYECTADO (°C) — EL NIÑO >= +0.5 | LA NIÑA <= -0.5",
                            )
                            prophet_btn = gr.Button(
                                "CONSULTAR AGENTE PROPHET",
                                variant="primary",
                                elem_classes=["muronto-cta"],
                            )

                        prophet_output_html = gr.HTML(value=initial_prophet_html)
                        prophet_plot = gr.Plot(
                            value=initial_prophet_fig,
                            label="Dinámica Temporal Ajustada por ENSO",
                        )

                        inputs_tab4 = [prophet_state, prophet_date, prophet_var, prophet_oni_slider, prophet_plot]
                        outputs_tab4 = [prophet_date, prophet_output_html, prophet_plot]
                        prophet_btn.click(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                        prophet_state.change(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                        prophet_var.change(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                        prophet_oni_slider.release(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)

                # TAB 5: Monitor de Rendimiento en Tiempo Real
                with gr.TabItem("📡 Monitor de Rendimiento en Tiempo Real"):
                    with gr.Column(elem_classes=["muronto-card"]):
                        gr.Markdown(
                            "### TELEMETRÍA EN VIVO\n"
                            "Latencia de inferencia, tasa de consultas y consumo de recursos del proceso. "
                            "Los gráficos se refrescan automáticamente cada 3 segundos."
                        )
                        live_clock = gr.Markdown(
                            f"Última actualización: {datetime.now():%H:%M:%S} · refresco automático cada 3 s",
                            elem_classes=["monitor-clock"],
                        )
                        feedback_pending_md = gr.Markdown(
                            f"🧠 **Feedback pendiente:** {feedback_store.count_pending()} muestras",
                            elem_classes=["monitor-clock"],
                        )
                        with gr.Row():
                            snapshot_file = gr.File(
                                label="Snapshot PRE-reentrenamiento (.zip)",
                                interactive=False,
                            )
                            with gr.Column():
                                snapshot_btn = gr.Button(
                                    "📦 Descargar datos e historial",
                                    variant="secondary",
                                )
                                retrain_now_btn = gr.Button(
                                    "🚀 Reentrenar ahora (forzar)",
                                    variant="primary",
                                    elem_classes=["muronto-cta"],
                                )
                        retrain_status_md = gr.Markdown(
                            "Descargue el snapshot si desea guardar el estado **antes** de reentrenar."
                        )
                        live_kpi_html = gr.HTML(value=initial_live_kpis)
                        with gr.Row():
                            with gr.Column(scale=3):
                                live_perf_plot = gr.Plot(
                                    value=build_live_performance_figure(initial_snapshot),
                                    label="Latencia y recursos en tiempo real",
                                )
                            with gr.Column(scale=1):
                                live_health_plot = gr.Plot(
                                    value=build_health_gauge_figure(initial_snapshot["health"]),
                                    label="Salud operativa",
                                )
                        live_log_md = gr.Markdown(
                            value=_render_live_events(initial_snapshot["events"]),
                            elem_classes=["monitor-log"],
                        )
                        gr.Markdown(
                            '<div class="monitor-hint">Las métricas de CPU/RAM usan <code>psutil</code> '
                            "cuando está disponible; en su defecto se reportan datos del proceso "
                            "desde <code>/proc</code>. El objetivo de latencia es &lt; 50 ms.</div>"
                        )
                        live_timer = gr.Timer(value=3.0, active=True)
                        live_timer.tick(
                            fn=_refresh_live_monitor,
                            inputs=[session_state],
                            outputs=[
                                live_kpi_html,
                                live_perf_plot,
                                live_health_plot,
                                live_log_md,
                                live_clock,
                                feedback_pending_md,
                            ],
                        )
                        snapshot_btn.click(
                            fn=build_pre_retrain_snapshot,
                            inputs=[],
                            outputs=[snapshot_file],
                        )
                        retrain_now_btn.click(
                            fn=on_retrain_now,
                            inputs=[session_state],
                            outputs=[retrain_status_md, feedback_pending_md],
                        )

        build_login_panel(
            session_state=session_state,
            login_container=login_container,
            app_container=app_container,
            session_badge=session_badge,
            logout_btn=logout_btn,
        )

        def _logout():
            return (
                None,
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(value="", visible=False),
                gr.update(visible=False),
            )

        logout_btn.click(
            fn=_logout,
            inputs=[],
            outputs=[session_state, login_container, app_container, session_badge, logout_btn],
        )

    return demo