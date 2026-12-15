# Manual de uso — AgroMüröntö IA

Sistema de monitoreo de aptitud de suelo, pronóstico agroclimático y autoaprendizaje para Guárico y Portuguesa, Venezuela.

---

## 1. Acceso

```powershell
cd C:\Users\muronto\Desktop\fran
.\.venv\Scripts\python.exe app.py
```

Abre **http://localhost:7860**.

| Campo | Valor demo |
|---|---|
| Correo | `investigador@agromuronto.com` |
| Contraseña | `123456` |

También puedes crear una cuenta en la pestaña **Crear Cuenta**. Para salir, pulsa **🔒 Cerrar sesión** arriba a la derecha.

---

## 2. Estructura de la interfaz

La barra superior muestra tu sesión y el botón de cierre. Las pestañas son:

| Pestaña | Para qué sirve |
|---|---|
| 🗺️ **Zonificación Georreferenciada** | Mapa de los 16 nodos municipales, filtro por año y comparativa entre estados |
| ⚡ **Simulador Agéntico de Parcela** | Evaluar una parcela con parámetros manuales y escenarios climáticos |
| 📈 **Pronósticos Climáticos SARIMA** | Series y proyección a 24 meses por estado |
| 🤖 **Agente Prophet (Pronóstico Exacto ENSO)** | Pronóstico para una fecha concreta ajustado por ONI |
| 📡 **Monitor de Rendimiento en Tiempo Real** | Métricas vivas, ingesta IA, reentrenamiento y prueba de LLM |
| 🌾 **Evaluación FAO y Parcela** | Panel unificado: zona/estado, suelo, labranza, descargas y validación de campo |

El **contexto de zona/estado se comparte** entre pestañas mediante un estado global: lo que selecciones en el panel unificado se conserva al navegar.

---

## 3. Flujo A — Evaluar una parcela

1. Ve a **🌾 Evaluación FAO y Parcela**.
2. En la sección *EVALUACIÓN FAO Y CARACTERIZACIÓN DE PARCELA*:
   - Sube un **`.geojson`** con el polígono, **o** deja el GeoJSON vacío y usa **latitud / longitud + buffer** (100–5000 m).
   - Elige el cultivo: `Auto según piso térmico`, Maíz, Arroz, Sorgo, Caña de azúcar o Café.
3. Pulsa **EVALUAR APTITUD FAO**.
4. Verás:
   - **Tarjeta FAO**: altitud, pendiente, piso térmico, textura USDA, pH, humedad, balance hídrico, ZHM, clase FAO, factor limitante, puntaje, rendimiento estimado.
   - **Gráfico dual**: NDVI vs. lluvia de los últimos 5 años.
   - **Mapa píxel a píxel**: cada cultivo/cobertura con su color y tooltip.
   - **Descarga del JSON** completo si lo necesitas.

### Cómo leer la tarjeta

| Dato | Interpretación |
|---|---|
| **IFA** | 0–1. ≥0.60 apto, 0.42–0.60 condicionado, <0.42 no apto |
| **Clase FAO S1–N2** | S1 sin restricciones; N1/N2 no apta. Si un factor cae en N, la clase global es No Apta (Ley del Mínimo) |
| **Factor limitante** | El factor que más penaliza; por ahí debe empezar el manejo |
| **Rendimiento estimado** | `potencial × coef_suelo × coef_hidrico × coef_clima_altitud` |
| **Origen de datos** | `gee` = satélite real; `fallback_calibrado` = estimación local |

---

## 4. Flujo B — Evaluar por Zona o por Estado

En el **panel unificado** de la pestaña FAO:

1. En *ALCANCE DE LA EVALUACIÓN* elige:
   - **Por zona**: expediente de la parcela/nodo seleccionado.
   - **Por estado**: agregación de los 8 municipios de Guárico o Portuguesa.
2. Selecciona el **estado** y el **cultivo**.
3. Pulsa **EVALUAR Y SINCRONIZAR CONTEXTO**.

### Por zona

Muestra el expediente completo: tipo de suelo (textura USDA + taxonomía WRB + % arena/limo/arcilla + drenaje), tarjeta de labranza a 30 días y el **gráfico histórico integrado** con NDVI, IFA, lluvia y marcadores de labranza histórica.

### Por estado

Muestra IFA medio estatal, distribución de clases I–IV y FAO S1–N2, **zonas aptas / no aptas**, porcentaje labrado vs. no labrado, pronóstico consolidado y la tabla `desglose_zonas` con: municipio, tipo de suelo predominante, cultivo recomendado, cultivo detectado, aptitud y estado de labranza.

### Selector de municipios (arriba de la pestaña FAO)

Antes del GeoJSON aparece un panel con:

- **Filtro por estado**: `Todos`, `Guárico` o `Portuguesa`. Al elegir un estado se selecciona y evalúa automáticamente su primer municipio (Guárico → Calabozo, Portuguesa → Acarigua), con coordenadas reales. `Todos` mantiene la parcela actual.
- **CARGAR EVALUACIÓN DE MUNICIPIOS**: fuerza un recálculo en tiempo real (limpia caché) y aplica el mismo cambio de estado.
- **Tabla de los 16 municipios**: estado, municipio, latitud, longitud, IFA, **dictamen** (✅ APTO / ⚠️ CONDICIONADO / ❌ NO APTO), clase IA, clase FAO, **cultivo detectado** y labranza. Muestra la hora de actualización.
- **Dropdown «MUNICIPIO A EVALUAR»**: al elegir uno se rellenan automáticamente latitud y longitud; luego pulsa **EVALUAR APTITUD FAO**.

La tabla también se **refresca automáticamente cada 10 minutos** mediante un temporizador interno. El botón manual permite refrescar antes.

---

## 5. Flujo C — Sincronizar datos reales y reentrenar

En el panel unificado o en el **📡 Monitor**:

1. Pulsa **🔄 Buscar Actualización de Datos Reales y Reentrenar Ahora**.
2. El agente IA ejecuta en este orden:
   - Descarga series **Sentinel-2, CHIRPS, MODIS, ERA5 y OpenLandMap** desde GEE.
   - Descarga la serie oficial **ONI de NOAA CPC**.
   - Descarga boletines oficiales y Gemini extrae eventos verificados.
   - Consolida todo en `artifacts/historical_master.parquet`.
   - Dispara el reentrenamiento con `force=True`.
3. El indicador muestra:
   - Fecha de última sincronización (2020–hoy).
   - Cantidad de registros reales extraídos.
   - Próximo ciclo automático (7 días o 20 feedbacks).
   - RMSE y R² del último entrenamiento.

**Resultado esperado actual:** 166 registros reales, 2 eventos NOAA verificados, `fallback_calibrado: False`, pesos actualizados.

También puedes hacerlo por HTTP (con `AGRO_ADMIN_TOKEN`):

```powershell
.\scripts\trigger_retrain.ps1 -Url http://localhost:7860 -Token "tu-token"
```

---

## 6. Flujo D — Validar campo y alimentar el autoaprendizaje

1. En el panel unificado, sección **✅ VALIDACIÓN DE CAMPO UNIFICADA**:
   - **APTITUD OBSERVADA**: elige *Confirmar predicción* o correge la clase.
   - **LABRANZA OBSERVADA**: elige *Confirmar detectado* o indica el estado real.
2. Pulsa **💾 VALIDAR Y ENVIAR AL AUTOAPRENDIZAJE**.
3. Verás el contador de muestras pendientes y verificadas.

**Qué ocurre después:**

- La muestra se guarda en `artifacts/user_feedback.jsonl` con el vector de 10 variables, zona, estado, cultivo y labranza.
- El scheduler revisa cada hora.
- Al llegar a **20 muestras** o a los **7 días**, se reentrena el modelo.
- Si un evento de campo contradice al modelo, esa corrección entra al entrenamiento.

> El sistema **no aprende por clic**: aprende por ciclos.

**Estado real del ciclo (09-12-2026):**

- El agente IA descargó **166 registros** (GEE + NOAA) y **2 eventos de boletines** con Gemini.
- El último reentrenamiento (`20261209T152543Z`) integró **74 filas satelitales reales** de 1426 totales, sin duplicados.
- Métricas: RMSE 0.01983 · R² 0.9703 · accuracy 0.9094 · modelo **promovido**.
- Las muestras de feedback de campo siguen en **0**: cuando envíes validaciones, se sumarán al siguiente ciclo.

---

## 7. Flujo E — Descargar reportes

En el panel unificado:

- **📥 Descargar Historial Excel (.xlsx)**: 3 hojas (Resumen Ejecutivo, Serie Histórica 2020–Actual, Desglose de Cultivos/Píxeles).
- **📄 Descargar Reporte PDF (.pdf)**: documento técnico con KPIs, perfil edáfico, labranza, tabla de cultivos e histórico resumido.

Los archivos se guardan en `artifacts/exports/`.

---

## 8. Flujo F — Probar el LLM

Pulsa **🔌 Probar conexión Gemini / OpenAI** en el Monitor o en el panel FAO.

- Si conecta: muestra proveedor, modelo y latencia.
- Si no: muestra el error por proveedor y una sugerencia (clave inválida, modelo no disponible, etc.).

El proveedor activo también aparece en el indicador de sincronización, p. ej. `LLM: gemini`.

---

## 9. Flujo G — Simulador y pronósticos

### Simulador (⚡)

1. Elige un municipio o escribe lat/lon y fecha.
2. Pulsa **CONSULTAR FUENTES (GEE/DATASET + PROPHET) Y EVALUAR**.
3. Ajusta los 10 parámetros edafoclimáticos y los presets ENSO.
4. Lee KPIs, velocímetro IFA, comparativa base/escenario y probabilidades.

### Prophet (🤖)

Elige estado, fecha exacta, variable y ONI proyectado. Muestra el valor esperado con IC 95 % y la recomendación de ventana de siembra.

### SARIMA (📈)

Alterna entre Guárico y Portuguesa para ver la serie histórica y 24 meses de pronóstico.

---

## 10. Interpretación rápida

| Concepto | Regla |
|---|---|
| IFA ≥ 0.75 | Clase I — Muy Apta |
| IFA ≥ 0.60 | Clase II — Apta |
| IFA 0.42–0.60 | Clase III — Condicionada |
| IFA < 0.42 | Clase IV — Restringida |
| ONI ≥ +0.5 | El Niño (más calor, patrón de lluvia alterado) |
| ONI ≤ −0.5 | La Niña |
| NDTI > 0 | Rastrojo / barbecho |
| BSI alto + NDVI bajo | Suelo labrado |
| NDVI alto | Cultivo en pie / cobertura |

**Colores del mapa píxel a píxel:**

| Código | Cultivo / cobertura | Color |
|---|---|---|
| 0 | Suelo labrado | `#A0522D` |
| 1 | Rastrojo / barbecho | `#708090` |
| 2 | Maíz | `#FFD700` |
| 3 | Arroz | `#00C853` |
| 4 | Sorgo | `#FF6D00` |
| 5 | Caña de azúcar | `#1B5E20` |
| 6 | Pasturas / vegetación natural | `#26A69A` |

---

## 11. Configuración (.env)

```env
GCP_PROJECT_ID=agrumurontoproto
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.0-flash
OPENAI_API_KEY=...        # opcional, respaldo
LLM_PROVIDER=gemini,openai
AGRO_FEEDBACK_THRESHOLD=20
AGRO_RETRAIN_MAX_AGE_DAYS=7
AGRO_AUTO_LEARN=1
AGRO_ADMIN_TOKEN=...      # opcional, habilita /admin/*
```

El archivo `.env` está ignorado por Git: **nunca subas tus claves**.

---

## 12. Solución de problemas

| Síntoma | Causa probable | Acción |
|---|---|---|
| `LLM no conectado` | Clave inválida o modelo inexistente | Revisar `.env` y pulsar *Probar conexión* |
| `GEE no disponible` | Proyecto no registrado | Verificar `GCP_PROJECT_ID` y registro en Earth Engine |
| `boletines sin evidencia` | Sin fuentes verificables | Revisar `config/verified_sources.json` |
| Datos `fallback_calibrado` | GEE/NOAA caídos | Sincronizar de nuevo |
| Reentrenamiento no dispara | Lock o umbral no alcanzado | Revisar contador y `artifacts/.retrain.lock` |
| Contador de feedback en 0 | Aún no envías validaciones | Usar el botón de validación unificada |

---

## 13. Comandos útiles

```powershell
# Pruebas
.\.venv\Scripts\python.exe -m pytest -q

# Estado del autoaprendizaje
.\.venv\Scripts\python.exe -c "from src.models.auto_learning import get_auto_learner; print(get_auto_learner().status())"

# Auditoría
Get-Content artifacts\retrain_history.jsonl -Tail 5

# Feedback
Get-Content artifacts\user_feedback.jsonl

# GEE
.\.venv\Scripts\python.exe -c "from src.models.ai_data_harvester import load_env_file; load_env_file(); import ee,os; ee.Initialize(project=os.getenv('GCP_PROJECT_ID')); print('GEE OK')"
```

---

## 14. Glosario

| Término | Significado |
|---|---|
| **IFA** | Índice de Fertilidad Agronómica (0–1) |
| **LSTM / MLP** | Red recurrente y perceptrón multicapa que predicen IFA y clase |
| **FAO S1–N2** | Clases de aptitud agronómica |
| **ZHM** | Zona Homogénea de Manejo |
| **ONI** | Índice Oceánico Niño 3.4 (ENSO) |
| **NDTI / BSI** | Índices de rastrojo y suelo preparado |
| **WRB / USDA** | Taxonomía de suelos y triángulo textural |
| **Autoaprendizaje** | Reentrenamiento por ciclos con datos reales y feedback |
