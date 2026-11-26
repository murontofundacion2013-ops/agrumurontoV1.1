from typing import Tuple
import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import GEO_CONFIG
from src.models.predictor import get_predictor_service
from src.models.prophet_agent import ProphetForecastAgent
from src.ui.auth_view import build_login_panel
from src.ui.maps_plotter import (
    build_climate_forecast_figure,
    build_fertility_folium_map,
    build_state_comparison_figure,
)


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
    )

    meta = {
        "precip_mm": ("Precipitación Mensual Equiv. (mm)", "#1f77b4", "rgba(31, 119, 180, 0.16)"),
        "lst_c": ("Temperatura Superficial LST (°C)", "#d95f02", "rgba(217, 95, 2, 0.16)"),
        "ifa": ("Índice de Fertilidad Agronómica (IFA)", "#2a9d8f", "rgba(42, 157, 143, 0.18)"),
    }
    y_label, line_color, fill_color = meta.get(variable, meta["precip_mm"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.70, 0.30],
        subplot_titles=(
            f"Pronóstico Dinámico Ajustado por ENSO — {estado}",
            "Índice Oceánico ONI (NOAA Niño 3.4: El Niño >= +0.5 | La Niña <= -0.5)",
        ),
    )

    # 1. Banda de confianza 95%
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

    # 2. Línea base climatológica neutra (ONI = 0)
    fig.add_trace(
        go.Scatter(
            x=df_plot["ds"],
            y=df_plot["yhat_base"],
            mode="lines",
            line=dict(color="#7f7f7f", width=1.8, dash="dot"),
            name="Climatología Neutra (ONI = 0)",
        ),
        row=1,
        col=1,
    )

    # 3. Curva ajustada automáticamente con ONI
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

    # 4. Observaciones satelitales reales (CHIRPS / MODIS)
    obs = df_plot.dropna(subset=["y_obs"])
    fig.add_trace(
        go.Scatter(
            x=obs["ds"],
            y=obs["y_obs"],
            mode="markers",
            marker=dict(color="#111111", size=6, opacity=0.75),
            name="Observado Satelital",
        ),
        row=1,
        col=1,
    )

    # 5. Barras dinámicas del índice ONI por fase climática
    oni_colors = [
        "#e63946" if v >= 0.5 else ("#457b9d" if v <= -0.5 else "#adb5bd")
        for v in df_plot["oni"]
    ]
    fig.add_trace(
        go.Bar(
            x=df_plot["ds"],
            y=df_plot["oni"],
            marker_color=oni_colors,
            name="Anomalía ONI (°C)",
        ),
        row=2,
        col=1,
    )

    fig.add_hline(y=0.5, line_dash="dash", line_color="#e63946", line_width=1, row=2, col=1)
    fig.add_hline(y=-0.5, line_dash="dash", line_color="#457b9d", line_width=1, row=2, col=1)

    # 6. Marcador vertical en la fecha consultada
    try:
        target_ts = pd.to_datetime(target_date_str, format="%Y-%m-%d")
        fig.add_vline(x=target_ts.to_pydatetime(), line_width=2, line_dash="dash", line_color="#2a9d8f")
    except Exception:
        pass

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


def create_gradio_app() -> gr.Blocks:
    """
    Construciòn de la interfaz web completa AgroMüröntö IA en Gradio >= 4.20.
    Separa completamente la lógica de presentación de los modelos PyTorch/SARIMA/Prophet.
    """
    service = get_predictor_service()
    prophet_agent = ProphetForecastAgent()
    node_names = [m["municipio"] for m in GEO_CONFIG.municipalities]

    def on_filter_map(year_choice: str) -> str:
        year_val = None if year_choice == "Todos (2020-2025)" else int(year_choice)
        return build_fertility_folium_map(service.results_df, selected_year=year_val)

    def on_change_forecast_state(estado: str):
        return build_climate_forecast_figure(service.sarima_forecasts, estado)

    with gr.Blocks(
        title="AgroMüröntö — Monitoreo Edafoclimático Guárico y Portuguesa",
        theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="amber"),
    ) as demo:
        # Estado de sesión y contenedores de Login vs. Aplicación principal
        session_state = gr.State(value=None)
        login_container = gr.Column(visible=True)
        app_container = gr.Column(visible=False)

        with app_container:
            with gr.Row():
                session_badge = gr.Markdown("👤 Sesión no iniciada")
                logout_btn = gr.Button("Cerrar sesión", size="sm", variant="secondary")

            gr.Markdown(
                """
                # 🌱 AgroMüröntö — Sistema de Monitoreo de Suelos y Riesgo Climático
                Cobertura Geoespacial: Estados Guárico (Llanos Centrales) y Portuguesa (Llanos Occidentales), Venezuela.
                Información del sistema: Arquitectura Híbrida Google Earth Engine + SARIMA + Prophet-ENSO + PyTorch (AgroLSTM + HybridFertilityMLP) en Google Cloud Run.
                """
            )

            with gr.Tabs():
                # TAB 1: Mapa Georreferenciado de Aptitud
                with gr.TabItem("🗺️ Zonificación Georreferenciada de Siembra"):
                    with gr.Row():
                        year_dropdown = gr.Dropdown(
                            choices=["Todos (2020-2025)", "2020", "2021", "2022", "2023", "2024", "2025"],
                            value="Todos (2020-2025)",
                            label="Filtrar Periodo Satelital",
                        )
                        refresh_map_btn = gr.Button("Actualizar Capa Cartográfica", variant="primary")

                    map_html = gr.HTML(
                        value=build_fertility_folium_map(service.results_df),
                        label="Mapa Interactivo Folium",
                    )
                    comparison_plot = gr.Plot(
                        value=build_state_comparison_figure(service.results_df),
                        label="Dinámica Comparativa Guárico vs. Portuguesa",
                    )
                    refresh_map_btn.click(fn=on_filter_map, inputs=[year_dropdown], outputs=[map_html])

                # TAB 2: Simulador Agéntico de Parcela y Cambio Climático (< 50 ms)
                with gr.TabItem("⚡ Simulador Agéntico de Parcela y Cambio Climático (< 50 ms)"):
                    with gr.Row():
                        with gr.Column(scale=1):
                            gr.Markdown("### 1. Selección Geográfica y Extracción Agéntica")
                            preset_mun = gr.Dropdown(
                                choices=node_names,
                                value="Villa Bruzual (Turén)",
                                label="Nodo Municipal de Referencia",
                            )
                            with gr.Row():
                                lat_in = gr.Number(value=9.3303, label="Latitud (°N)")
                                lon_in = gr.Number(value=-69.1194, label="Longitud (°W)")
                                target_plant_date = gr.Textbox(
                                    value="2027-05-15",
                                    label="Fecha Tentativa de Siembra (AAAA-MM-DD)",
                                )

                            agent_autofill_btn = gr.Button(
                                "🤖 Consultar Fuentes (GEE/Dataset + Prophet) y Evaluar Siembra",
                                variant="primary",
                            )

                            gr.Markdown("### 2. Parámetros Edafoclimáticos (Autocompletados por el Agente)")
                            with gr.Row():
                                ndvi_in = gr.Slider(0.10, 0.90, value=0.68, step=0.01, label="NDVI (Vigor)")
                                evi_in = gr.Slider(0.05, 0.75, value=0.50, step=0.01, label="EVI")
                                ndwi_in = gr.Slider(-0.40, 0.60, value=0.22, step=0.01, label="NDWI (Humedad)")

                            with gr.Row():
                                soc_in = gr.Slider(4.0, 35.0, value=22.5, step=0.5, label="Carbono Orgánico SOC (g/kg)")
                                ph_in = gr.Slider(4.2, 7.8, value=6.2, step=0.1, label="pH del Suelo")
                                cic_in = gr.Slider(4.0, 35.0, value=21.0, step=0.5, label="CIC (cmol/kg)")

                            with gr.Row():
                                lst_in = gr.Slider(22.0, 40.0, value=28.5, step=0.2, label="Temp. Superficial LST (°C)")
                                precip_in = gr.Slider(0.0, 350.0, value=165.0, step=5.0, label="Precipitación Base (mm/mes)")

                            gr.Markdown("### 3. Escenario de Estrés Climático (Proyectado por Prophet / Manual)")
                            with gr.Row():
                                delta_t_in = gr.Slider(-1.5, 4.0, value=1.5, step=0.1, label="Anomalía Térmica ΔT (°C)")
                                delta_p_in = gr.Slider(-40.0, 30.0, value=-15.0, step=1.0, label="Variación Lluvia ΔP (%)")

                            predict_btn = gr.Button("Recalcular con Parámetros Manuales", variant="secondary")

                        with gr.Column(scale=1):
                            diagnosis_md = gr.Markdown(
                                "### Seleccione un municipio o pulse Consultar Fuentes y Evaluar Siembra."
                            )
                            prob_label = gr.Label(
                                num_top_classes=4,
                                label="Distribución de Probabilidad por Clase de Aptitud",
                            )
                            sim_map_html = gr.HTML(
                                value=build_fertility_folium_map(service.results_df),
                                label="Ubicación Georreferenciada de la Parcela",
                            )

                    def _format_verdict_banner(
                        veredicto: str,
                        accion: str,
                        fuente: str,
                        vocacion: str,
                        res: dict,
                        prophet_note: str = "",
                    ) -> str:
                        extra_prophet = f"\n- *Análisis Temporal Prophet:* {prophet_note}" if prophet_note else ""
                        return (
                            f"## {veredicto}\n"
                            f"*Dictamen Agronómico:* {accion}\n\n"
                            f"- *Clasificación:* {res['aptitud_siembra']} | *IFA Final:* {res['ifa_score']:.4f} "
                            f"(Neuronal: {res['ifa_neuronal']:.4f} | Biofísico: {res['ifa_agronomico']:.4f})\n"
                            f"- *Fuente de Datos Utilizada:* {fuente}\n"
                            f"- *Vocación Productiva Regional:* {vocacion}\n"
                            f"- *Nodo Cercano:* {res['municipio_cercano']} (*{res['estado_referencia']}*) | "
                            f"Latencia CPU: {res['latencia_ms']} ms"
                            f"{extra_prophet}"
                        )

                    def on_agent_analyze_coordinates(lat: float, lon: float, fecha_siembra: str):
                        try:
                            bundle = service.resolve_and_evaluate_site(
                                lat=float(lat),
                                lon=float(lon),
                                target_date_str=fecha_siembra.strip(),
                            )
                        except Exception:
                            bundle = service.resolve_and_evaluate_site(
                                lat=float(lat),
                                lon=float(lon),
                                target_date_str="2027-05-15",
                            )

                        s = bundle["sliders"]
                        res = bundle["evaluacion"]
                        highlight = {
                            "lat": float(lat),
                            "lon": float(lon),
                            "ifa_score": res["ifa_score"],
                            "aptitud_siembra": res["aptitud_siembra"],
                        }
                        updated_map = build_fertility_folium_map(service.results_df, highlight_point=highlight)
                        banner = _format_verdict_banner(
                            veredicto=bundle["veredicto_binario"],
                            accion=bundle["accion_sugerida"],
                            fuente=bundle["fuente_datos"],
                            vocacion=bundle["vocacion_agricola"],
                            res=res,
                            prophet_note=bundle["prophet_advisory"],
                        )
                        return (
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
                            res["probabilidades_clase"],
                            banner,
                            updated_map,
                        )

                    def on_select_preset_and_autofill(mun_name: str, fecha_siembra: str):
                        lat_val, lon_val = 9.3303, -69.1194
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
                    ) -> Tuple[dict, str, str]:
                        res = service.predict_point(
                            lat=lat,
                            lon=lon,
                            ndvi=ndvi,
                            evi=evi,
                            ndwi=ndwi,
                            lst_c=lst_c,
                            precip_mm=precip_mm,
                            soc_g_kg=soc_g_kg,
                            ph_suelo=ph_suelo,
                            cic_cmol_kg=cic_cmol_kg,
                            delta_temp_c=delta_temp,
                            delta_precip_pct=delta_precip,
                        )
                        ifa = float(res["ifa_score"])
                        if ifa >= 0.60:
                            veredicto = "✅ ÁREA APTA PARA SIEMBRA DIRECTA"
                            accion = "Los parámetros ajustados cumplen con el umbral agronómico óptimo."
                        elif ifa >= 0.42:
                            veredicto = "⚠️ ÁREA CONDICIONADA (APTA CON MANEJO/ENMIENDA)"
                            accion = "Se requiere manejo de suelos o riego suplementario según los parámetros simulados."
                        else:
                            veredicto = "❌ ÁREA NO APTA PARA SIEMBRA"
                            accion = "Los parámetros simulados indican alto riesgo edafoclimático."

                        highlight = {
                            "lat": lat,
                            "lon": lon,
                            "ifa_score": res["ifa_score"],
                            "aptitud_siembra": res["aptitud_siembra"],
                        }
                        updated_map = build_fertility_folium_map(service.results_df, highlight_point=highlight)
                        banner = _format_verdict_banner(
                            veredicto=veredicto,
                            accion=accion,
                            fuente="Simulación Manual del Usuario en Tablero",
                            vocacion="Evaluación personalizada",
                            res=res,
                        )
                        return res["probabilidades_clase"], banner, updated_map

                    slider_and_output_targets = [
                        ndvi_in, evi_in, ndwi_in, soc_in, ph_in, cic_in,
                        lst_in, precip_in, delta_t_in, delta_p_in,
                        prob_label, diagnosis_md, sim_map_html,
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
                        inputs=[
                            lat_in, lon_in, ndvi_in, evi_in, ndwi_in,
                            lst_in, precip_in, soc_in, ph_in, cic_in,
                            delta_t_in, delta_p_in,
                        ],
                        outputs=[prob_label, diagnosis_md, sim_map_html],
                    )

                # TAB 3: Pronósticos Climáticos SARIMA 2026-2027
                with gr.TabItem("📈 Pronósticos Climáticos SARIMA (2026–2027)"):
                    state_selector = gr.Radio(
                        choices=["Portuguesa", "Guárico"],
                        value="Portuguesa",
                        label="Seleccionar Entidad Federal",
                    )
                    forecast_plot = gr.Plot(
                        value=build_climate_forecast_figure(service.sarima_forecasts, "Portuguesa"),
                        label="Series Temporales y Proyección SARIMA",
                    )
                    state_selector.change(
                        fn=on_change_forecast_state,
                        inputs=[state_selector],
                        outputs=[forecast_plot],
                    )

                # TAB 4: Agente Prophet de Pronóstico Exacto por Fecha con Aprendizaje ENSO
                with gr.TabItem("🤖 Agente Prophet (Pronóstico por Fecha Exacta)"):
                    gr.Markdown(
                        "### Consulta Temporal Continua (Prophet + Regresor Automático ONI)\n"
                        "El agente aprende automáticamente la teleconexión histórica con El Niño / La Niña (NOAA ONI) y "
                        "permite visualizar la evolución temporal dinámica."
                    )
                    default_oni = prophet_agent.get_latest_oni()
                    with gr.Row():
                        prophet_state = gr.Radio(
                            choices=["Portuguesa", "Guárico"],
                            value="Guárico",
                            label="Entidad Federal",
                        )
                        prophet_date = gr.Textbox(
                            value="2026-05-15",
                            label="Fecha Exacta Objetivo (AAAA-MM-DD)",
                        )
                        prophet_var = gr.Radio(
                            choices=[
                                ("Precipitación (mm)", "precip_mm"),
                                ("Temperatura LST (°C)", "lst_c"),
                                ("Fertilidad (IFA)", "ifa"),
                            ],
                            value="precip_mm",
                            label="Variable en Gráfica",
                        )
                    with gr.Row():
                        prophet_oni_slider = gr.Slider(
                            minimum=-2.0,
                            maximum=2.5,
                            value=round(default_oni, 2),
                            step=0.1,
                            label="Índice ONI Proyectado (°C) — Inicializado con último dato NOAA (>= +0.5 El Niño | <= -0.5 La Niña)",
                        )
                        prophet_btn = gr.Button("Consultar Agente Prophet", variant="primary")

                    prophet_output_md = gr.Markdown(
                        "Presione Consultar Agente Prophet o cambie cualquier parámetro para actualizar."
                    )
                    prophet_plot = gr.Plot(
                        value=build_prophet_enso_plot("Guárico", "2026-05-15", "precip_mm", default_oni, agent=prophet_agent),
                        label="Dinámica Temporal Ajustada por ENSO",
                    )

                    def on_query_prophet_agent(estado: str, fecha_str: str, var_plot: str, oni_val: float):
                        try:
                            res = prophet_agent.predict_exact_date(
                                estado=estado,
                                target_date_str=fecha_str.strip(),
                                future_oni=oni_val,
                            )
                            p = res["pronostico"]
                            fig = build_prophet_enso_plot(
                                estado=estado,
                                target_date_str=fecha_str.strip(),
                                variable=var_plot,
                                future_oni=oni_val,
                                agent=prophet_agent,
                            )
                            md = (
                                f"### 📊 Pronóstico Exacto para {res['fecha_consultada']} — Estado *{res['estado']}* (ONI: {res['oni_aplicado']:+.2f})\n"
                                f"| Variable Agroclimática | Valor Esperado | Intervalo de Confianza 95% |\n"
                                f"| :--- | :--- | :--- |\n"
                                f"| *Índice de Fertilidad (IFA)* | {p['ifa']['valor']:.4f} | [{p['ifa']['ic_95_min']:.4f} , {p['ifa']['ic_95_max']:.4f}] |\n"
                                f"| *Precipitación Mensual Equiv.* | {p['precip_mm']['valor']:.2f} mm | [{p['precip_mm']['ic_95_min']:.2f} , {p['precip_mm']['ic_95_max']:.2f}] mm |\n"
                                f"| *Temperatura Superficial (LST)* | {p['lst_c']['valor']:.2f} °C | [{p['lst_c']['ic_95_min']:.2f} , {p['lst_c']['ic_95_max']:.2f}] °C |\n\n"
                                f"> {res['recomendacion_tecnica']}"
                            )
                            return md, fig
                        except Exception as exc:
                            err_md = f"*Error en consulta temporal:* Verifique el formato AAAA-MM-DD. Detalle: {exc}"
                            return err_md, go.Figure()

                    inputs_tab4 = [prophet_state, prophet_date, prophet_var, prophet_oni_slider]
                    outputs_tab4 = [prophet_output_md, prophet_plot]
                    prophet_btn.click(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                    prophet_state.change(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                    prophet_var.change(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)
                    prophet_oni_slider.release(fn=on_query_prophet_agent, inputs=inputs_tab4, outputs=outputs_tab4)

        # Conectar el panel de login interactivo
        build_login_panel(
            session_state=session_state,
            login_container=login_container,
            app_container=app_container,
            session_badge=session_badge,
        )

        # Conectar cierre de sesión
        def _logout():
            return None, gr.update(visible=True), gr.update(visible=False), "👤 Sesión no iniciada"

        logout_btn.click(
            fn=_logout,
            inputs=[],
            outputs=[session_state, login_container, app_container, session_badge],
        )

    return demo