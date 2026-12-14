# Python 3.10+ | Folium | Plotly | Pandas
from typing import Dict, Optional
import folium
import numpy as np
from folium.plugins import HeatMap
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import GEO_CONFIG


def _ifa_to_marker_color(ifa: float) -> str:
    if ifa >= 0.75:
        return "darkgreen"
    if ifa >= 0.60:
        return "green"
    if ifa >= 0.42:
        return "orange"
    return "red"


def build_fertility_folium_map(
    results_df: pd.DataFrame,
    selected_year: Optional[int] = None,
    highlight_point: Optional[Dict[str, object]] = None,
) -> str:
    """
    Construye un mapa interactivo Folium con:
    - Delimitación espacial de Guárico y Portuguesa
    - Capa de calor de Índice de Fertilidad Agronómica (IFA)
    - Marcadores georreferenciados con fichas técnicas por municipio
    - Marcador opcional para consulta puntual del usuario.
    """
    df_map = results_df.copy()
    if selected_year is not None and selected_year in df_map["anio"].unique():
        df_map = df_map[df_map["anio"] == selected_year]

    summary = (
        df_map.groupby(["estado", "municipio", "vocacion", "lat", "lon"], as_index=False)
        .agg(
            ifa_medio=("ifa_predicho", "mean"),
            ndvi_medio=("ndvi", "mean"),
            precip_media=("precip_mm", "mean"),
            lst_media=("lst_c", "mean"),
            soc_medio=("soc_g_kg", "mean"),
            ph_medio=("ph_suelo", "mean"),
        )
    )

    m = folium.Map(
        location=list(GEO_CONFIG.map_center),
        zoom_start=GEO_CONFIG.default_zoom,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # Capa adicional satelital Esri World Imagery para inspección de parcelas
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Vista Satelital (Esri)",
        overlay=False,
        control=True,
    ).add_to(m)

    # Rectángulo delimitador del área de estudio (Guárico + Portuguesa)
    min_lon, min_lat, max_lon, max_lat = GEO_CONFIG.bbox
    folium.Rectangle(
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        color="#1b4332",
        weight=2,
        fill=False,
        dash_array="6",
        tooltip="Área de Monitoreo AgroMüröntö IA (Guárico y Portuguesa)",
    ).add_to(m)

    # Mapa de calor ponderado por IFA
    heat_data = [
        [row["lat"], row["lon"], float(row["ifa_medio"])]
        for _, row in summary.iterrows()
    ]
    HeatMap(
        heat_data,
        name="Gradiente de Fertilidad (IFA)",
        radius=34,
        blur=24,
        max_zoom=10,
    ).add_to(m)

    # Marcadores municipales con ficha agronómica HTML
    fg_nodes = folium.FeatureGroup(name="Nodos Municipales Evaluados", show=True)
    for _, row in summary.iterrows():
        ifa_val = float(row["ifa_medio"])
        color = _ifa_to_marker_color(ifa_val)
        popup_html = f"""
        <div style="font-family: Arial, sans-serif; width: 255px; line-height: 1.4;">
            <h4 style="margin: 0 0 6px 0; color: #1b4332;">{row['municipio']}</h4>
            <b>Estado:</b> {row['estado']}<br>
            <b>Vocación:</b> {row['vocacion']}<br>
            <hr style="margin: 6px 0;">
            <b>IFA Predicho:</b> <span style="font-size: 14px; font-weight: bold;">{ifa_val:.3f}</span><br>
            <b>NDVI Medio:</b> {row['ndvi_medio']:.3f} | <b>SOC:</b> {row['soc_medio']:.1f} g/kg<br>
            <b>pH Suelo:</b> {row['ph_medio']:.2f} | <b>LST:</b> {row['lst_media']:.1f} °C<br>
            <b>Precipitación:</b> {row['precip_media']:.1f} mm/mes<br>
            <small style="color: #555;">Coord: ({row['lat']:.4f}, {row['lon']:.4f})</small>
        </div>
        """
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=10,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{row['municipio']} ({row['estado']}) — IFA: {ifa_val:.3f}",
        ).add_to(fg_nodes)
    fg_nodes.add_to(m)

    # Punto consultado en tiempo real si existe
    if highlight_point is not None:
        folium.Marker(
            location=[highlight_point["lat"], highlight_point["lon"]],
            popup=(
                f"<b>Parcela Evaluada</b><br>"
                f"IFA: <b>{highlight_point['ifa_score']:.4f}</b><br>"
                f"{highlight_point['aptitud_siembra']}"
            ),
            tooltip="Parcela Consultada (Inferencia < 50 ms)",
            icon=folium.Icon(color="blue", icon="leaf", prefix="fa"),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m._repr_html_()


def build_climate_forecast_figure(sarima_data: Dict[str, object], estado: str) -> go.Figure:
    """
    Genera gráfico interactivo Plotly con serie histórica (2020-2025) y proyección
    SARIMA (24 meses) con bandas de confianza del 95% para Precipitación, Temperatura e IFA.
    """
    state_info = sarima_data["estados"][estado]
    hist_dates = state_info["fechas_historicas"]
    fc_dates = state_info["fechas_pronostico"]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"Precipitación Mensual (mm) — {estado}",
            f"Temperatura Superficial LST (°C) — {estado}",
            f"Índice de Fertilidad Agronómica (IFA) — {estado}",
        ),
    )

    specs = [
        ("precip_mm", "Precipitación (mm)", "#0077b6", "rgba(0, 119, 182, 0.18)", 1),
        ("lst_c", "Temperatura (°C)", "#d95f02", "rgba(217, 95, 2, 0.18)", 2),
        ("ifa", "IFA [0-1]", "#2d6a4f", "rgba(45, 106, 79, 0.20)", 3),
    ]

    for key, label, line_color, fill_color, row_idx in specs:
        metric = state_info[key]
        # Histórico
        fig.add_trace(
            go.Scatter(
                x=hist_dates,
                y=metric["historico"],
                mode="lines",
                name=f"{label} (Histórico)",
                line=dict(color=line_color, width=2),
                showlegend=(row_idx == 1),
            ),
            row=row_idx,
            col=1,
        )
        # Pronóstico SARIMA
        fig.add_trace(
            go.Scatter(
                x=fc_dates,
                y=metric["pronostico"],
                mode="lines",
                name="Pronóstico SARIMA",
                line=dict(color=line_color, width=2.5, dash="dash"),
                showlegend=(row_idx == 1),
            ),
            row=row_idx,
            col=1,
        )
        # Banda IC 95%
        fig.add_trace(
            go.Scatter(
                x=fc_dates + fc_dates[::-1],
                y=metric["ic_superior"] + metric["ic_inferior"][::-1],
                fill="toself",
                fillcolor=fill_color,
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="IC 95%",
                showlegend=(row_idx == 1),
            ),
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        height=680,
        template="plotly_white",
        title_text=f"Proyección Agroclimática SARIMA (2026–2027) — Estado {estado}",
        hovermode="x unified",
        margin=dict(l=40, r=25, t=70, b=40),
    )
    return fig


def build_state_comparison_figure(results_df: pd.DataFrame) -> go.Figure:
    """Compara la evolución anual del IFA entre Guárico y Portuguesa."""
    annual = (
        results_df.groupby(["anio", "estado"], as_index=False)["ifa_predicho"]
        .mean()
        .sort_values("anio")
    )
    fig = go.Figure()
    palette = {"Guárico": "#e07a5f", "Portuguesa": "#2a9d8f"}

    for estado, grp in annual.groupby("estado"):
        fig.add_trace(
            go.Scatter(
                x=grp["anio"],
                y=grp["ifa_predicho"],
                mode="lines+markers",
                name=str(estado),
                line=dict(width=3, color=palette.get(str(estado), "#264653")),
                marker=dict(size=8),
            )
        )

    fig.update_layout(
        title="Evolución Comparativa de Fertilidad Agronómica (Guárico vs. Portuguesa)",
        xaxis_title="Año",
        yaxis_title="IFA Medio Predicho [0 - 1]",
        yaxis=dict(range=[0.3, 0.9]),
        template="plotly_white",
        height=380,
    )
    return fig


def build_fao_history_figure(serie: Dict[str, object]) -> go.Figure:
    """Gráfico dual de alto contraste: NDVI Sentinel-2 vs lluvia CHIRPS (60 meses)."""
    fechas = list(serie.get("fechas", []))
    ndvi = [float(v) for v in serie.get("ndvi_medio", [])]
    lluvia = [float(v) for v in serie.get("precipitacion_mm", [])]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.5, 0.5],
        subplot_titles=(
            "Vigor vegetativo — NDVI medio Sentinel-2 (libre de nubes)",
            "Respuesta climática — Precipitación mensual CHIRPS (mm)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=fechas,
            y=ndvi,
            mode="lines+markers",
            name="NDVI medio",
            line=dict(color="#065f46", width=3),
            marker=dict(size=5, color="#10b981", line=dict(width=1, color="#064e3b")),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=fechas,
            y=lluvia,
            name="Precipitación (mm)",
            marker=dict(color="#0369a1", line=dict(width=0)),
            opacity=0.85,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=55, r=25, t=70, b=35),
        font=dict(color="#0f172a", size=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
    )
    fig.update_yaxes(title_text="NDVI", row=1, col=1, range=[0, 1], gridcolor="#cbd5e1")
    fig.update_yaxes(title_text="mm", row=2, col=1, gridcolor="#cbd5e1")
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=10, color="#334155"), row=2, col=1)
    return fig


def build_pixel_folium_map(
    lat: float,
    lon: float,
    matriz: list[list[int]],
    colores: Dict[int, str],
    nombres: Dict[int, str],
    pixel_size_m: float = 10.0,
) -> str:
    """Mapa Folium con subpolígonos coloreados por cultivo detectado."""
    import folium

    m = folium.Map(location=[lat, lon], zoom_start=18, tiles="Esri World Imagery")
    filas = len(matriz)
    cols = len(matriz[0]) if filas else 0
    # 10 m ≈ 0.00009° de latitud en los Llanos
    dlat = (pixel_size_m / 111320.0)
    dlon = (pixel_size_m / (111320.0 * max(0.1, np.cos(np.radians(lat)))))
    lat0 = lat + (filas * dlat) / 2.0
    lon0 = lon - (cols * dlon) / 2.0
    for i, fila in enumerate(matriz):
        for j, code in enumerate(fila):
            color = colores.get(int(code), "#94a3b8")
            folium.Rectangle(
                bounds=[
                    [lat0 - i * dlat, lon0 + j * dlon],
                    [lat0 - (i + 1) * dlat, lon0 + (j + 1) * dlon],
                ],
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.55,
                weight=0,
                tooltip=nombres.get(int(code), str(code)),
            ).add_to(m)
    for code, nombre in nombres.items():
        folium.Marker(
            [lat + 0.0004 * code, lon + 0.0004 * code],
            icon=folium.Icon(color="white", icon_color=colores[code].lstrip("#"), icon="leaf"),
            tooltip=f"{code}: {nombre}",
        ).add_to(m)
    return m.get_root().render()


def build_zone_complete_history_figure(historial: Dict[str, object]) -> go.Figure:
    """Historial integrado de la zona: NDVI, IFA, lluvia y eventos de labranza."""
    fechas = list(historial.get("fechas", []))
    ndvi = [float(v) for v in historial.get("ndvi", [])]
    lluvia = [float(v) for v in historial.get("precipitacion_mm", [])]
    ifa = [float(v) for v in historial.get("ifa_estimado", [])]
    labrado = [bool(v) for v in historial.get("labrado_historico", [])]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fechas, y=ndvi, name="NDVI", mode="lines",
            line=dict(color="#065f46", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fechas, y=ifa, name="IFA estimado", mode="lines",
            line=dict(color="#7c3aed", width=2.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Bar(
            x=fechas, y=lluvia, name="Precipitación (mm)", yaxis="y2",
            marker=dict(color="#0284c7"), opacity=0.35,
        )
    )
    eventos_x = [f for f, flag in zip(fechas, labrado) if flag]
    if eventos_x:
        fig.add_trace(
            go.Scatter(
                x=eventos_x, y=[0.03] * len(eventos_x), name="Labranza histórica",
                mode="markers", marker=dict(symbol="triangle-up", size=10, color="#dc2626"),
                hovertemplate="Labranza detectada: %{x}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        height=420,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=50, r=60, t=65, b=35),
        font=dict(color="#0f172a", size=12),
        yaxis=dict(title="NDVI / IFA", range=[0, 1], gridcolor="#cbd5e1"),
        yaxis2=dict(title="Precipitación (mm)", overlaying="y", side="right", showgrid=False),
    )
    fig.update_xaxes(tickangle=-45, tickfont=dict(size=10, color="#334155"))
    return fig