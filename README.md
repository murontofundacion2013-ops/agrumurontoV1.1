# AgroMüröntö IA — Sistema de monitoreo de aptitud de suelo y pronóstico agrícola

> 📘 **Guía completa del sistema** (componentes, modelos, uso, autoaprendizaje y despliegue): [docs/GUIA_DEL_SISTEMA.md](docs/GUIA_DEL_SISTEMA.md)

## Propósito

El sistema responde dos preguntas para una parcela de Guárico o Portuguesa (Venezuela):

1. **¿El suelo es apto para sembrar?** → dictamen **APTO / CONDICIONADO / NO APTO**, con IFA y clase (I–IV).
2. **¿Qué clima se espera?** → pronóstico mensual a 24 meses y pronóstico en una fecha exacta ajustado por **El Niño / La Niña**.

Todo lo demás (mapas, monitor, feedback) existe para soportar esas dos salidas y mantenerlas actualizadas.

---

## Componentes del sistema

### 1. Capa de datos
Google Earth Engine (MODIS, CHIRPS, OpenLandMap) si hay credenciales; si no, interpolación espacial **IDW** desde el dataset satelital calibrado. Entrega 10 variables: NDVI, EVI, NDWI, LST, precipitación, SOC, pH, CIC, latitud y longitud.

### 2. Red neuronal AgroLSTM
Red recurrente **LSTM** de 2 capas y 48 neuronas ocultas. Procesa ventanas de **12 meses** y extrae un vector latente de 48 dimensiones con la memoria fenológica e hídrica de la parcela.

### 3. RED NEURONAL PERCEPTRÓN MULTICAPA (MLP) — el cerebro agronómico
Es una **red neuronal artificial del tipo perceptrón multicapa** (*Multi-Layer Perceptron*, MLP), implementada en la clase `HybridFertilityMLP` (`src/models/architectures.py`). Es **híbrida** porque recibe dos fuentes:

- las **10 variables** edafoclimáticas de la parcela, y
- los **48 valores latentes** que produce el AgroLSTM.

Arquitectura:

```
58 entradas (10 + 48)
   ↓
Capa oculta 96 neuronas → LayerNorm → activación SiLU → Dropout 10%
   ↓
Capa oculta 48 neuronas → activación SiLU
   ↓
┌──────────────────────┬────────────────────────────┐
│ Cabecera regresora   │ Cabecera clasificadora     │
│ Linear(48→1)+Sigmoid │ Linear(48→4) → 4 clases    │
│ → IFA (0–1)          │ → probabilidades I–IV      │
└──────────────────────┴────────────────────────────┘
```

**Qué predice:** el **Índice de Fertilidad Agronómica (IFA)** y la probabilidad de cada clase de aptitud. Sus pesos se guardan en `artifacts/mlp_agromuronto.pth` y se cargan con `load_state_dict` al arrancar.

### 4. Fórmula biofísica y fusión
`compute_fertility_index` calcula un IFA determinista con pesos NDVI 0.25, NDWI 0.20, SOC 0.25, pH 0.15 y clima 0.15. El **IFA final** es:

```
IFA final = 0.70 × IFA de la red neuronal + 0.30 × IFA biofísico
```

### 5. SARIMA — pronóstico climático mensual
Modelo `(1,0,1)(1,1,0)[12]` ajustado por estado (Guárico y Portuguesa) para lluvia, temperatura e IFA. Genera **24 meses** de pronóstico con intervalo de confianza del 95 %. Si falla el ajuste, cae a repetir la estacionalidad histórica.

### 6. Agente Prophet + ENSO (El Niño / La Niña) — pronóstico a fecha exacta
Modelo temporal con **regresor ONI** (Índice Oceánico Niño 3.4 de NOAA). Predice IFA, lluvia y temperatura para **una fecha concreta**, con IC 95 % y una recomendación agronómica.

- **ONI ≥ +0.5 °C** → El Niño
- **ONI ≤ −0.5 °C** → La Niña
- **−0.5 a +0.5 °C** → Neutro

El índice ONI modifica la predicción: por eso el simulador ofrece los presets **El Niño (+1.8 °C / −25 % de lluvia)** y **La Niña (−0.6 °C / +20 % de lluvia)**. En este entorno el agente usa el motor `fourier_enso` (fallback seguro cuando cmdstan no está disponible).

### 7. Dashboard, monitor y autoaprendizaje
Gradio + Plotly + Folium. Incluye telemetría en vivo, feedback de campo y reentrenamiento automático (20 muestras o 7 días).

---

## Flujo de una consulta

```
Coordenadas + fecha
   │
   ├─ Datos (GEE / IDW) ──► 10 variables ──┬──► AgroLSTM (12 meses → 48)
   │                                       │            │
   │                                       │            ▼
   │                                       │   RED NEURONAL MLP
   │                                       │   (IFA + 4 clases)
   │                                       │            │
   │                                       └──► Fórmula biofísica
   │                                                    │
   │                                          70% / 30% ─┘
   │                                                    ▼
   ├─ Prophet + ONI ──► fecha exacta, IC 95 %, El Niño/La Niña
   └─ SARIMA ─────────► 24 meses
                                                    ▼
                    IFA final → APTO / CONDICIONADO / NO APTO
                    + pronóstico + recomendación de manejo
```

---

## Dictamen según IFA

| IFA | Dictamen | Acción |
|---|---|---|
| ≥ 0.75 | Clase I — Muy Apta | Alto rendimiento |
| ≥ 0.60 | Clase II — Apta | Manejo estándar · **APTA DIRECTA** |
| 0.42 – 0.60 | Clase III — Moderadamente Apta | **CONDICIONADA**: encalar si pH < 5.5 o riego suplementario |
| < 0.42 | Clase IV — Restringida | **NO APTA en esa fecha**: reprogramar o destinar a pasturas |

> La probabilidad de clase mostrada en el dashboard sale de la cabecera clasificadora de la red MLP; el dictamen final usa el IFA fusionado y sus umbrales. Pueden diferir y es esperado.

---

## Arranque

```powershell
cd C:\Users\muronto\Desktop\fran
.\.venv\Scripts\python.exe app.py
```

Abrir http://localhost:7860. Usuario demo: `investigador@agromuronto.com` / `123456`.

## Pestañas

| Pestaña | Función |
|---|---|
| 🗺️ Zonificación | Mapa Folium de los 16 nodos, filtro por año y comparativa entre estados |
| ⚡ Simulador | Evalúa una parcela, ajusta parámetros y escenarios climáticos, envía feedback |
| 📈 SARIMA | Series y proyección climática a 24 meses |
| 🤖 Prophet + ENSO | Pronóstico en fecha exacta ajustado por ONI |
| 📡 Monitor | Métricas en vivo, snapshot y reentrenamiento manual |

---

## Autoaprendizaje

1. En el simulador, sección **4. FEEDBACK DE CAMPO**, confirma o corrige la clase.
2. La muestra se guarda en `artifacts/user_feedback.jsonl`.
3. Cada hora el scheduler revisa: dispara al llegar a **20 muestras** o a los **7 días**.
4. `WeeklyModelRetrainer`: backup → datos + feedback → reentrena **LSTM y MLP** → compuertas (`RMSE ≤ 0.085`, `R² ≥ 0.70`) → auditoría → muestras consumidas. Si falla, rollback.
5. Reparto: 80 % entrenamiento / 20 % validación.

**No aprende por clic**: aprende por ciclos.

## Snapshot y reentrenamiento manual

En el monitor: **📦 Descargar datos e historial** genera un ZIP con dataset, resultados, SARIMA, feedback, auditoría y hashes de los modelos; **🚀 Reentrenar ahora (forzar)** ejecuta la pipeline.

```powershell
.\scripts\trigger_retrain.ps1 -Url http://localhost:7860 -Token "tu-token"
```

---

## Configuración

| Variable | Default | Uso |
|---|---|---|
| `AGRO_AUTO_LEARN` | `1` | Activa el scheduler embebido |
| `AGRO_FEEDBACK_THRESHOLD` | `20` | Muestras que disparan reentrenamiento |
| `AGRO_RETRAIN_MAX_AGE_DAYS` | `7` | Días máximos sin reentrenar |
| `AGRO_AUTO_CHECK_INTERVAL_S` | `3600` | Frecuencia de revisión |
| `AGRO_ADMIN_TOKEN` | — | Habilita `/admin/retrain` y `/admin/auto-learn-status` |
| `PORT` | `7860` | Puerto |

## Despliegue

`Dockerfile` instala dependencias, entrena en el build y lanza la app. En Cloud Run con scale-to-zero usa Cloud Scheduler:

```bash
gcloud run services update agromuronto --region us-central1 --timeout=600
export SERVICE_URL=https://agromuronto-xxxx.a.run.app
export AGRO_ADMIN_TOKEN="mi-token-secreto"
bash scripts/deploy_cloud_scheduler.sh
```

Job dominical a las 03:00 (America/Caracas).

## Estructura

```
app.py                       arranque, scheduler, endpoints
config/settings.py           rutas, umbrales, municipios
src/ui/dashboard.py          5 pestañas, callbacks, feedback, monitor
src/ui/auth_view.py          login/registro
src/ui/maps_plotter.py       mapas y gráficas
src/models/architectures.py  AgroLSTM + HybridFertilityMLP (RED MLP)
src/models/predictor.py      fusión y dictamen
src/models/train_pipeline.py SARIMA + LSTM + MLP + validación
src/models/prophet_agent.py  pronóstico exacto con ONI (El Niño/La Niña)
src/models/feedback_store.py feedback JSONL
src/models/auto_learning.py  scheduler y compuertas
src/models/snapshot_exporter.py ZIP pre-reentrenamiento
scripts/                     reentrenamiento y despliegue
tests/                       9 pruebas
artifacts/                   modelos, pronósticos, auditoría, backups
docs/AUTO_LEARNING.md        detalle del autoaprendizaje
```

## Verificación

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Get-Content artifacts\retrain_history.jsonl -Tail 5
```

Último reentrenamiento: `2026-12-01T13:49:25Z` — RMSE 0.0133, R² 0.9926, accuracy 0.9743.

## Limitaciones

- Sin credenciales GEE los datos son calibrados/sintéticos: las métricas altas miden coherencia interna, no precisión agronómica real.
- El feedback es observación de usuario, no verdad de laboratorio.
- Prophet aquí usa el motor `fourier_enso`, no Facebook Prophet completo.
- Se conservan solo los 4 backups más recientes.
