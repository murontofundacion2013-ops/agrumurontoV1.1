# Guía completa del sistema AgroMüröntö IA

**Sistema de monitoreo de aptitud de suelo y pronóstico agrícola** para Guárico y Portuguesa (Venezuela).

Esta guía explica **de qué está compuesto el sistema**, **qué predice cada parte**, **cómo usarlo** y **cómo se mantiene actualizado**. Para el resumen ejecutivo, ver el [README](../README.md).

---

## 1. Propósito

El sistema responde dos preguntas para una parcela y una fecha:

1. **¿El suelo es apto para sembrar?** → dictamen **APTO / CONDICIONADO / NO APTO**, IFA (0–1) y clase I–IV.
2. **¿Qué clima se espera?** → pronóstico mensual a 24 meses y pronóstico en una fecha exacta ajustado por **El Niño / La Niña**.

Todo lo demás (mapas, monitor de rendimiento, feedback, reentrenamiento) existe para soportar esas dos salidas.

---

## 2. De qué está compuesto el sistema

### 2.1 Capa de datos

| Fuente | Qué entrega |
|---|---|
| Google Earth Engine (MODIS, CHIRPS, OpenLandMap) | NDVI, EVI, LST, lluvia, carbono orgánico y pH en vivo |
| Dataset satelital calibrado + interpolación **IDW** | Las mismas 10 variables cuando no hay credenciales GEE |
| NOAA CPC (tabla ONI Niño 3.4) | Índice oceánico histórico y más reciente |

Las 10 variables de entrada son: **latitud, longitud, NDVI, EVI, NDWI, LST, precipitación, SOC, pH y CIC**.

### 2.2 Red neuronal AgroLSTM

Red recurrente **LSTM** (`src/models/architectures.py`):

- 2 capas, **48 neuronas ocultas**, dropout 0.15.
- Entrada: ventanas de **12 meses** por municipio (12 pasos × 10 variables).
- Salida: vector latente de **48 dimensiones** que resume la memoria fenológica e hídrica.
- Cabeza propia: `Linear(48→24) → GELU → Linear(24→1) → Sigmoid`, que estima un IFA auxiliar.

Pesos: `artifacts/lstm_agromuronto.pth`.

### 2.3 RED NEURONAL PERCEPTRÓN MULTICAPA (MLP)

Es una **red neuronal artificial del tipo perceptrón multicapa** (*Multi-Layer Perceptron*, MLP), implementada en la clase `HybridFertilityMLP`. Es **híbrida** porque fusiona dos fuentes:

- las **10 variables** edafoclimáticas instantáneas, y
- los **48 valores latentes** producidos por el AgroLSTM.

Arquitectura exacta:

```
58 entradas (10 + 48)
   │
   ▼
Linear(58 → 96) → LayerNorm(96) → SiLU → Dropout(0.1)
   │
   ▼
Linear(96 → 48) → SiLU
   │
   ├──► ifa_regressor:   Linear(48 → 1) + Sigmoid   → IFA (0–1)
   └──► aptitude_classifier: Linear(48 → 4)          → 4 logits de clase
```

**Qué predice:** el **Índice de Fertilidad Agronómica (IFA)** y la probabilidad de cada clase de aptitud (IV, III, II, I).

Pesos: `artifacts/mlp_agromuronto.pth`. Se cargan con `load_state_dict` al arrancar; si los pesos no coinciden con la arquitectura, la app falla en el arranque (*fail-fast*). En inferencia se usa `.eval()` + `torch.inference_mode()`, con latencia real de 1–5 ms.

### 2.4 Fórmula biofísica y fusión

`compute_fertility_index` es una fórmula determinista con pesos:

| Variable | Peso |
|---|---|
| NDVI | 0.25 |
| NDWI | 0.20 |
| SOC | 0.25 |
| pH | 0.15 |
| Clima (LST + lluvia) | 0.15 |

El **IFA final** que decide el dictamen es:

```
IFA final = 0.70 × IFA de la red MLP + 0.30 × IFA biofísico
```

### 2.5 SARIMA — pronóstico climático mensual

- Modelo por estado (Guárico / Portuguesa) y variable (lluvia, LST, IFA).
- Orden `(1,0,1)` estacional `(1,1,0)[12]`.
- Horizonte: **24 meses**, con intervalo de confianza del 95 %.
- Si falla el ajuste, usa como respaldo la repetición de la cola estacional de 12 meses.
- Salida: `artifacts/sarima_pronosticos.json`, visible en la pestaña 📈.

### 2.6 Agente Prophet + ENSO — pronóstico a fecha exacta

Modelo temporal con **regresor ONI** (`src/models/prophet_agent.py`):

- Estacionalidad anual; modo multiplicativo para lluvia y aditivo para temperatura/IFA.
- `changepoint_prior_scale=0.08`, `seasonality_prior_scale=10`, `interval_width=0.95`.
- Regresor **ONI estandarizado**: para fechas pasadas usa el ONI observado de NOAA; para futuras, el último valor o el que indique el usuario en el slider.
- Horizonte de serialización: **730 días**.
- Consulta una **fecha concreta** y devuelve IFA, lluvia y LST con IC 95 % más una recomendación técnica.

En este entorno los artefactos usan el motor **`fourier_enso`**, un fallback de series de Fourier con el regresor ONI, porque cmdstan no está disponible. La funcionalidad (fecha exacta, IC, ONI) se conserva.

**El Niño / La Niña:**

| ONI | Fase | Efecto típico en el simulador |
|---|---|---|
| ≥ +0.5 °C | El Niño | Preset `+1.8 °C / −25 %` de lluvia |
| −0.5 a +0.5 °C | Neutro | Sin anomalía |
| ≤ −0.5 °C | La Niña | Preset `−0.6 °C / +20 %` de lluvia |

### 2.7 Dashboard, monitor y autoaprendizaje

- **Gradio 4.38** con tema propio, login y 5 pestañas.
- **Plotly** para gráficas y **Folium** para mapas.
- **Telemetría**: `gr.Timer` cada 3 s con latencia, P95, tasa, CPU/RAM (psutil), errores y salud operativa.
- **Feedback + reentrenamiento**: ver §5.

---

## 3. Cómo se arma una predicción

```
Coordenadas + fecha de siembra
        │
        ├─► Datos (GEE / IDW) ──► 10 variables ──┬──► AgroLSTM (12 meses → 48)
        │                                        │            │
        │                                        │            ▼
        │                                        │   RED NEURONAL MLP
        │                                        │   (IFA + 4 clases)
        │                                        │            │
        │                                        └──► Fórmula biofísica
        │                                                     │
        │                                          70% / 30% ──┘
        │                                                     ▼
        ├─► Prophet + ONI ──► fecha exacta, IC 95 %, El Niño/La Niña
        └─► SARIMA ─────────► 24 meses
                                                     ▼
                         IFA final → APTO / CONDICIONADO / NO APTO
                         + pronóstico + recomendación de manejo
```

Las anomalías que calcula Prophet (`ΔT`, `ΔP`) se inyectan al escenario antes de la inferencia, de modo que el dictamen final ya incluye el efecto ENSO esperado para esa fecha.

---

## 4. Dictamen y clases

| IFA | Clase | Dictamen | Acción |
|---|---|---|---|
| ≥ 0.75 | I — Muy Apta | Apta | Alto rendimiento |
| ≥ 0.60 | II — Apta | **✅ Apta para siembra directa** | Manejo estándar |
| 0.42 – 0.60 | III — Moderadamente Apta | **⚠️ Condicionada** | Encalar si pH < 5.5 o riego suplementario |
| < 0.42 | IV — Restringida | **❌ No apta en esta fecha** | Reprogramar o destinar a pasturas/barbecho |

> La **distribución de probabilidades** que muestra el dashboard sale de la cabecera clasificadora de la red MLP. El **dictamen final** usa el IFA fusionado y sus umbrales. Pueden diferir (p. ej. el softmax favorece IV y el dictamen dice III) y es comportamiento esperado.

---

## 5. Guía de uso por pestaña

### 🗺️ Zonificación Georreferenciada
Mapa Folium de los 16 nodos municipales, filtro por año (2020–2025), botón de actualización y gráfica comparativa Guárico vs. Portuguesa.

### ⚡ Simulador Agéntico de Parcela
1. Elige municipio o escribe lat/lon y fecha.
2. Pulsa **Consultar fuentes y evaluar**: el agente obtiene parámetros por GEE o IDW, consulta Prophet para la fecha y calcula las anomalías.
3. Ajusta los 10 parámetros si lo necesitas.
4. Aplica un preset climático (Neutro / El Niño / La Niña) o mueve ΔT y ΔP.
5. Lee KPIs, dictamen, velocímetro IFA, comparativa y probabilidades.
6. Envía feedback de campo (sección 4).

### 📈 Pronósticos Climáticos SARIMA
Series históricas y proyección a 24 meses; alterna entre Portuguesa y Guárico.

### 🤖 Agente Prophet (Pronóstico Exacto ENSO)
Elige estado, fecha exacta, variable y ONI proyectado. Muestra serie ajustada, climatología neutra, IC 95 %, observaciones satelitales, barras ONI y recomendación agronómica.

### 📡 Monitor de Rendimiento en Tiempo Real
KPIs vivos, gráfico de latencia y recursos, velocímetro de salud, log de eventos, contador de feedback y botones de snapshot / reentrenamiento.

---

## 6. Autoaprendizaje (ciclo completo)

1. En el simulador, sección **4. FEEDBACK DE CAMPO**, confirma el dictamen o corrige la clase y escribe una nota opcional.
2. La muestra se guarda en `artifacts/user_feedback.jsonl` con parámetros, predicción, usuario y `consumed: false`.
3. El scheduler revisa **cada hora** y dispara cuando:
   - hay **≥ 20 muestras** pendientes (`AGRO_FEEDBACK_THRESHOLD`), o
   - pasaron **7 días** (`AGRO_RETRAIN_MAX_AGE_DAYS`).
4. `WeeklyModelRetrainer.execute()`:
   - crea backup,
   - inyecta el feedback al dataset,
   - reentrena SARIMA, **AgroLSTM**, **red MLP** y Prophet,
   - aplica compuertas: `RMSE ≤ 0.085` y `R² ≥ 0.70`,
   - escribe `artifacts/retrain_history.jsonl`,
   - marca las muestras como `consumed: true`,
   - si falla, restaura el backup (**rollback**).
5. Reparto del feedback: **80 % entrenamiento / 20 % validación**.

Si confirmas, se conserva el IFA predicho. Si corriges la clase, se usa el IFA representativo: 0.80 / 0.675 / 0.51 / 0.21 para I / II / III / IV.

**No aprende por clic**: aprende por ciclos.

---

## 7. Snapshot y reentrenamiento manual

En el monitor:

- **📦 Descargar datos e historial** → ZIP en `%TEMP%\agromuronto_snapshots\` con dataset, resultados, SARIMA, feedback, historial de reentrenamientos, `artifacts_manifest.json` (hashes, tamaños, estado) y README del snapshot.
- **🚀 Reentrenar ahora (forzar)** → ejecuta la pipeline y muestra RMSE, R², accuracy, registros y feedback consumido.

Endpoints (si `AGRO_ADMIN_TOKEN` está definido):

- `POST /admin/retrain` — disparo forzado, cabecera `x-admin-token`.
- `GET /admin/auto-learn-status` — estado y último resultado.

Ejemplo local:

```powershell
.\scripts\trigger_retrain.ps1 -Url http://localhost:7860 -Token "tu-token"
```

---

## 8. Puesta en marcha

```powershell
.\.venv\Scripts\python.exe app.py
```

http://localhost:7860 — usuario demo `investigador@agromuronto.com` / `123456`.

Si faltan artefactos, `ensure_artifacts_ready()` entrena al arrancar.

## 9. Configuración

| Variable | Default | Uso |
|---|---|---|
| `AGRO_AUTO_LEARN` | `1` | Activa el scheduler embebido |
| `AGRO_FEEDBACK_THRESHOLD` | `20` | Muestras que disparan reentrenamiento |
| `AGRO_RETRAIN_MAX_AGE_DAYS` | `7` | Días máximos sin reentrenar |
| `AGRO_AUTO_CHECK_INTERVAL_S` | `3600` | Frecuencia de revisión |
| `AGRO_ADMIN_TOKEN` | — | Habilita `/admin/*` |
| `PORT` | `7860` | Puerto HTTP |

## 10. Despliegue en Google Cloud Run

El `Dockerfile` instala dependencias, entrena artefactos en el build y lanza `app.py`.

En Cloud Run con scale-to-zero, el hilo embebido no garantiza el ciclo. Usar Cloud Scheduler:

```bash
gcloud run services update agromuronto --region us-central1 --timeout=600
export SERVICE_URL=https://agromuronto-xxxx.a.run.app
export AGRO_ADMIN_TOKEN="mi-token-secreto"
bash scripts/deploy_cloud_scheduler.sh
```

Job resultante: **domingos 03:00 (America/Caracas)** → `POST /admin/retrain`.

---

## 11. Estructura de archivos

```
app.py                       arranque, scheduler, endpoints admin
README.md                    resumen ejecutivo
config/settings.py           rutas, umbrales, municipios
src/ui/dashboard.py          5 pestañas, callbacks, feedback, monitor
src/ui/auth_view.py          login/registro
src/ui/maps_plotter.py       mapas y gráficas
src/models/architectures.py  AgroLSTM + HybridFertilityMLP (RED MLP)
src/models/predictor.py      fusión 70/30 y dictamen
src/models/train_pipeline.py SARIMA + LSTM + MLP + validación temporal
src/models/prophet_agent.py  pronóstico exacto con ONI
src/models/feedback_store.py almacenamiento JSONL de feedback
src/models/auto_learning.py  scheduler, umbrales y compuertas
src/models/snapshot_exporter.py exportación ZIP
scripts/retrain_weekly.py    backup, calidad, rollback, auditoría
scripts/deploy_cloud_scheduler.sh
scripts/trigger_retrain.ps1
tests/                       9 pruebas
docs/AUTO_LEARNING.md        detalle del ciclo de aprendizaje
docs/GUIA_DEL_SISTEMA.md     esta guía
artifacts/                   modelos, pronósticos, auditoría, backups
data/processed/              dataset y usuarios
```

---

## 12. Verificación

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Get-Content artifacts\retrain_history.jsonl -Tail 5
Get-Content artifacts\user_feedback.jsonl
```

Último reentrenamiento registrado: `2026-12-01T13:49:25Z` — RMSE **0.0133**, R² **0.9926**, accuracy **0.9743**, 1344 registros, 0 muestras de feedback consumidas.

---

## 13. Limitaciones y precisiones

- Sin credenciales GEE los datos son **calibrados/sintéticos**: las métricas altas miden coherencia con la fórmula de etiquetado, no precisión agronómica de campo.
- El feedback es **observación de usuario**, no medición de laboratorio.
- Prophet aquí corre con el motor `fourier_enso`, no Facebook Prophet completo.
- El scheduler embebido depende de que la instancia esté viva; en Cloud Run usar Cloud Scheduler.
- Se conservan solo los **4 backups** más recientes.

---

## 14. Preguntas frecuentes

**¿El sistema aprende al instante?** No. Acumula muestras y reentrena por ciclo (20 muestras o 7 días).

**¿Por qué el dictamen dice Clase III y la gráfica de probabilidades dice Clase IV?** Porque son dos salidas distintas: el dictamen usa el IFA fusionado y umbrales; la gráfica es la cabecera clasificadora de la red MLP.

**¿Dónde veo si el modelo está funcionando?** En el monitor: latencia real, tasa de inferencias, CPU/RAM y log de eventos.

**¿Puedo forzar un reentrenamiento?** Sí, con el botón del monitor, el endpoint `/admin/retrain` o `scripts/trigger_retrain.ps1`.
