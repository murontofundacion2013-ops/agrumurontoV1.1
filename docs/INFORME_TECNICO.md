# Informe técnico del sistema AgroMüröntö IA

**Sistema de monitoreo de aptitud de suelo, pronóstico agroclimático y autoaprendizaje**
Guárico y Portuguesa, Venezuela · Python 3.11 · Gradio 4.38 · PyTorch · Google Earth Engine

> 📘 **Manual de uso**: [docs/MANUAL_DE_USO.md](MANUAL_DE_USO.md)  
> 📗 **Guía de sistema**: [docs/GUIA_DEL_SISTEMA.md](GUIA_DEL_SISTEMA.md)  
> 📊 **Cronograma actualizado (mismas fechas, stack real)**: [docs/cronograma_actualizado.xlsx](cronograma_actualizado.xlsx)

**Nivel de madurez: 7 / 9 — producción inicial.** Ver sección 9 para las brechas restantes hacia nivel 8.

---

## 1. Propósito

El sistema responde tres preguntas operativas para una parcela, zona o estado:

1. **¿El suelo es apto para sembrar?** → IFA (0–1), clase agronómica I–IV y dictamen APTO / CONDICIONADO / NO APTO.
2. **¿Qué clima se espera?** → pronóstico mensual a 24 meses y pronóstico en fecha exacta con ENSO (El Niño / La Niña).
3. **¿Cuándo labrar?** → estado actual del suelo y ventana de mecanización a 30 días.

Además, incorpora un circuito de **autoaprendizaje**: las validaciones de campo del usuario y los datos reales recogidos por un agente IA alimentan el reentrenamiento semanal de las redes neuronales.

---

## 2. Arquitectura general

```
┌────────────────────────── Capa de datos ──────────────────────────┐
│ GEE (Sentinel-2, CHIRPS, MODIS, ERA5, OpenLandMap, SRTM)          │
│ NOAA CPC (ONI Niño 3.4) · Dataset calibrado · Feedback JSONL      │
└──────────────────────────────┬─────────────────────────────────────┘
                               ▼
┌───────────────────────── Capa de modelos ─────────────────────────┐
│ AgroLSTM → HybridFertilityMLP → IFA + clases                      │
│ SARIMA (24 m) · Prophet+ENSO (fecha exacta) · FAO · Labranza      │
│ AgroResearchAIAgent (LLM + tools) · Clasificación píxel 10 m      │
└──────────────────────────────┬─────────────────────────────────────┘
                               ▼
┌─────────────────────── Orquestación y MLOps ──────────────────────┐
│ AgroSystemOrchestrator · FeedbackStore · AutoLearningScheduler    │
│ WeeklyModelRetrainer (backup, quality gates, rollback, auditoría) │
│ ReportExporter (XLSX/PDF)                                         │
└──────────────────────────────┬─────────────────────────────────────┘
                               ▼
┌─────────────────────────── Interfaz ──────────────────────────────┐
│ Gradio (6 pestañas) · Folium · Plotly · gr.State compartido       │
│ app.py (puerto 7860, endpoints /admin/*)                          │
└────────────────────────────────────────────────────────────────────┘
```

---

## 3. Componentes del sistema

### 3.1 Configuración

| Archivo | Función |
|---|---|
| `config/settings.py` | Rutas de artefactos, umbrales IFA, municipios, `FAO_CROPS_CONFIG_PATH`, `GCP_PROJECT_ID`. |
| `config/fao_crops_config.json` | Umbrales FAO S1/S2/S3/N por factor y cultivo, rendimientos potenciales, pisos térmicos. |
| `config/verified_sources.json` | URLs oficiales (NOAA CPC) que el agente IA descarga para extraer eventos reales. |
| `.env` / `.env.example` | Claves Gemini/OpenAI, Project ID de GEE, parámetros de autoaprendizaje. Ignorado por Git. |

### 3.2 Capa de datos

| Módulo | Qué hace |
|---|---|
| `src/etl/gee_connector.py` | Autenticación GEE: service account JSON, ADC o credenciales locales. Nunca lanza excepción: devuelve `False` y activa fallback. |
| `src/etl/extract_data.py` | Extracción GEE o generación calibrada IDW del dataset agroclimático. |
| `src/models/ai_data_harvester.py` | Agente investigador: series 2020–hoy, NOAA, suelos y boletines; consolida `historical_master.parquet`. |

**Colecciones GEE usadas (verificadas en producción):**

- `COPERNICUS/S2_SR_HARMONIZED` (NDVI, EVI, NDWI, LSWI, NDTI, BSI, NDRE)
- `UCSB-CHG/CHIRPS/DAILY` (precipitación)
- `ECMWF/ERA5_LAND/MONTHLY_AGGR` (humedad `volumetric_soil_water_layer_1`, ETP `total_evaporation_sum`)
- `USGS/SRTMGL1_003` (elevación y pendiente; GLO30 está deprecado)
- `OpenLandMap/SOL/...` (arena, arcilla, pH, SOC; el limo se deriva por diferencia)

### 3.3 Modelos predictivos

#### Red neuronal AgroLSTM
`src/models/architectures.py` · 2 capas LSTM, 48 neuronas ocultas, ventanas de 12 meses → vector latente de 48 dimensiones.

#### RED NEURONAL PERCEPTRÓN MULTICAPA (MLP)
`HybridFertilityMLP` · **58 entradas** (10 variables + 48 del LSTM) → capas 96 y 48 con LayerNorm/SiLU/Dropout → dos cabezas:
- **Regresora**: IFA ∈ [0,1] (Sigmoid).
- **Clasificadora**: 4 logits → clases IV, III, II, I.

Pesos: `artifacts/lstm_agromuronto.pth` y `artifacts/mlp_agromuronto.pth`, cargados con `load_state_dict`.

#### Fusión y dictamen
`src/models/predictor.py`:

```
IFA final = 0.70 × IFA red neuronal + 0.30 × IFA biofísico
```

Umbrales: ≥0.75 I, ≥0.60 II, ≥0.42 III, <0.42 IV. Dictamen binario: APTO (≥0.60), CONDICIONADA (≥0.42), NO APTO (<0.42).

#### SARIMA
`src/models/train_pipeline.py` · `(1,0,1)(1,1,0)[12]` por estado y variable, horizonte 24 meses con IC 95 %. Respaldo estacional si falla el ajuste.

#### Prophet + ENSO
`src/models/prophet_agent.py` · regresor **ONI** de NOAA CPC. En este entorno corre con el motor `fourier_enso` (tendencia + armónicos + ONI) porque cmdstan no está disponible. Devuelve IFA, lluvia y LST en fecha exacta con IC 95 % y recomendación agronómica.

- ONI ≥ +0.5 → El Niño
- ONI ≤ −0.5 → La Niña
- −0.5 a +0.5 → Neutro

#### Evaluación FAO
`src/models/fao_evaluator.py` · triángulo textural USDA (12 clases), ZHM, clases S1–N2, factor limitante, puntaje ponderado y rendimiento:

```
Rendimiento = potencial × coef_suelo × coef_hidrico × coef_clima_altitud
```

Serie histórica de 60 meses en una sola petición GEE con cloud-masking y gap-filling.

#### Labranza
`src/models/tillage_analyzer.py` · índices NDTI, BSI, NDVI, NDWI, LSWI y NDRE; clasificación adaptativa píxel a píxel (10 m) con colores únicos por cultivo; pronóstico de labranza a 30 días cruzando Prophet/SARIMA.

### 3.4 Agente IA de datos reales

`AgroResearchAIAgent`:

- **LLM opcional**: Gemini (primero), OpenAI (respaldo), Ollama (tercero), `temperature=0.0`, salida Pydantic.
- **Tools**: `fetch_gee_satellite_series`, `fetch_noaa_oni_history`, `fetch_soilgrids_fao`, `fetch_url` y `search_and_parse_agro_bulletins`.
- **Boletines reales**: descarga las URLs de `config/verified_sources.json` y Gemini extrae eventos **solo del texto descargado**; normaliza fechas en español/inglés y tipos. URL y fuente se asignan desde el documento, nunca desde el LLM.
- **Anti-alucinación**: cada registro exige `fuente`, `fecha_observacion`, `url_o_coleccion`, `verificado`; rangos pH [3.5, 9.5], índices [-1,1], ONI [-5,5], lluvia ≥ 0. Sin evidencia → `fallback_calibrado`.
- **Idempotencia**: `backfill_historico_2020()` bloquea 2020–2025 en `artifacts/ingestion_state.json`; `ingesta_incremental()` corre semanalmente y bajo demanda.

### 3.5 Orquestador, MLOps y reportes

| Módulo | Función |
|---|---|
| `system_orchestrator.py` | Une todos los modelos; `evaluar_por_zona`, `evaluar_por_estado` (con `desglose_zonas`) y `sincronizar_y_reentrenar_manual`. |
| `feedback_store.py` | `artifacts/user_feedback.jsonl`, retrocompatible; zona/estado, cultivo, labranza, vector de 10 características y trazabilidad. |
| `auto_learning.py` | Scheduler cada 3600 s; dispara por 20 feedbacks o 7 días; `get_auto_learner()` compartido. |
| `scripts/retrain_weekly.py` | Backup → dataset local + máster real + feedback → reentrena → compuertas (`RMSE ≤ 0.085`, `R² ≥ 0.70`) → rollback si falla. |
| `report_exporter.py` | XLSX (Resumen, Serie 2020–hoy, Desglose) y PDF técnico con reportlab. |

---

## 4. Flujo de una evaluación

```
Coordenadas / GeoJSON + fecha + cultivo
        │
        ├─► GEE / dataset local ──► 10 variables ──┬──► AgroLSTM (12 m → 48)
        │                                          │            ▼
        │                                          │   PERCEPTRÓN MULTICAPA
        │                                          │   IFA + 4 clases
        │                                          │            │
        │                                          └──► Fórmula biofísica
        │                                                70% / 30% ┘
        ├─► Prophett + ONI ──► fecha exacta, IC 95 %, El Niño/La Niña
        ├─► SARIMA ──────────► 24 meses
        ├─► FAO ─────────────► S1–N2, factor limitante, kg/ha
        └─► Labranza ────────► estado actual + ventana a 30 días
                                       ▼
                     Dictamen APTO/CONDICIONADO/NO APTO + pronóstico
                                       ▼
                     Feedback de campo → autoaprendizaje
```

---

## 5. Guía de uso

| Pestaña | Uso |
|---|---|
| 🗺️ **Zonificación** | Mapa Folium, filtro anual y comparativa Guárico/Portuguesa. |
| ⚡ **Simulador** | Consulta agéntica, 10 parámetros, presets ENSO, KPIs, velocímetro, probabilidades y envío de feedback. |
| 📈 **SARIMA** | Series y proyección a 24 meses por estado. |
| 🤖 **Prophet + ENSO** | Fecha exacta, variable, ONI proyectado e interpretación. |
| 📡 **Monitor** | Telemetría en vivo, ingesta IA, botón de prueba LLM, reentrenamiento forzado, snapshot. |
| 🌾 **Evaluación FAO** | GeoJSON/punto, tipo de suelo USDA+WRB, mapa píxel a píxel, rendimiento, descargas XLSX/PDF y validación unificada. |

**Acceso:** http://localhost:7860 · demo `investigador@agromuronto.com` / `123456`.

**Comandos:**

```powershell
.\.venv\Scripts\python.exe app.py
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 6. Autoaprendizaje

1. El usuario valida clase y labranza en el panel unificado.
2. La muestra se guarda en `artifacts/user_feedback.jsonl` con vector de 10 características.
3. El scheduler revisa cada hora; dispara con **20 muestras** o **7 días**.
4. El agente IA ingiere datos reales y el retrainer entrena LSTM/MLP/SARIMA/Prophet.
5. Se valida con `RMSE ≤ 0.085` y `R² ≥ 0.70`; si falla hay rollback.
6. Se registra auditoría en `artifacts/retrain_history.jsonl` y las muestras se marcan consumidas.

**También hay modo manual** desde el monitor (o `POST /admin/retrain` con token).

---

## 7. Estado verificado (diciembre 2026)

| Item | Estado |
|---|---|
| GEE | ✅ Conectado (`agrumurontoproto`, plan Comunidad) |
| Sentinel-2 | ✅ 379.522 imágenes disponibles |
| NOAA ONI | ✅ 82 registros 2020–2026 (último +2.73) |
| Boletines NOAA | ✅ 2 fuentes descargadas y 2 eventos extraídos por Gemini |
| Gemini | ✅ Conectado (descubrimiento automático de modelos de texto) |
| OpenAI | Placeholder en `.env`: ignorado automáticamente |
| Maestro histórico | ✅ 166 registros reales, `verificado=True`, `fallback=False` |
| Red neuronal | ✅ IFA 0.71, latencia ~1.4 ms |
| Último reentrenamiento | ✅ `20261209T152543Z` · RMSE 0.01983 · R² 0.9703 · accuracy 0.9094 |
| Filas reales en entrenamiento | ✅ 74 satelitales de 1426 totales (sin duplicados) |
| Muestras de feedback | 0 pendientes / 0 consumidas |
| CI/CD | ✅ GitHub Actions (`pytest` + `compileall`) |
| Drift | ✅ PSI en vivo en el monitor (aviso 0.10 / crítico 0.20) |
| Champion / Challenger | ✅ No se promueve un modelo peor que el campeón (tolerancia 0.05) |
| Healthcheck | ✅ `GET /health` |
| Municipios | ✅ 16 nodos con IFA, dictamen, clase FAO, cultivo detectado y coordenadas |
| Refresco de municipios | ✅ Manual + `gr.Timer` automático cada 10 min |
| Tests | 36/36 en ~31 s |

---

## 8. Seguridad

- Las claves van en `.env`, ignorado por Git.
- `AGRO_ADMIN_TOKEN` protege los endpoints `/admin/*`.
- GEE usa permisos IAM: *Service Usage Consumer* + *Earth Engine Resource Viewer*.
- Nunca se suben llaves privadas ni tokens al repositorio.

---

## 9. Limitaciones

- La precisión agronómica real aún no está validada en campo; las métricas altas miden coherencia con las etiquetas del dataset.
- El reentrenamiento usa el dataset local + `historical_master.parquet`, no una extracción GEE masiva (evita ~1300 llamadas secuenciales).
- Prophet corre con el fallback `fourier_enso`, no Facebook Prophet completo.
- El aprendizaje es por ciclos, no por clic.
- La autenticación sigue siendo de demostración (PBKDF2 + usuario demo); para producción externa se recomienda Identity Platform/OAuth.
- Las alertas de drift son visuales en el monitor; no hay aún notificación externa (email/Telegram).
- El plan Comunidad de GEE limita a 150 h/mes de cómputo.

---

## 10. Mantenimiento

```powershell
# Estado del autoaprendizaje
.\.venv\Scripts\python.exe -c "from src.models.auto_learning import get_auto_learner; print(get_auto_learner().status())"

# Auditoría
Get-Content artifacts\retrain_history.jsonl -Tail 5

# Feedback
Get-Content artifacts\user_feedback.jsonl

# Conexión GEE
.\.venv\Scripts\python.exe -c "from src.models.ai_data_harvester import load_env_file; load_env_file(); import ee,os; ee.Initialize(project=os.getenv('GCP_PROJECT_ID')); print('GEE OK')"
```
