# Autoaprendizaje AgroMüröntö

Circuit completo de retroalimentación: el usuario confirma/corrige un dictamen en el dashboard,
la muestra se persiste, y el pipeline se reentrena automáticamente con esas muestras.

## Flujo

1. **Feedback en el dashboard** — pestaña *⚡ Simulador Agéntico de Parcela*, sección
   *4. FEEDBACK DE CAMPO*. Puedes confirmar la predicción o elegir otra clase y añadir una nota.
2. **Persistencia** — `artifacts/user_feedback.jsonl` (JSONL, concurrente, con `consumed`).
3. **Motor de autoaprendizaje** — `src/models/auto_learning.py` revisa periódicamente:
   - `AGRO_FEEDBACK_THRESHOLD` (por defecto **20** muestras pendientes), o
   - `AGRO_RETRAIN_MAX_AGE_DAYS` (por defecto **7** días desde el último reentrenamiento).
4. **Reentrenamiento** — `WeeklyModelRetrainer`: backup → datos + feedback → SARIMA/LSTM/MLP/Prophet
   → compuertas de calidad (`RMSE <= 0.085`, `R² >= 0.70`) → auditoría en
   `artifacts/retrain_history.jsonl` → muestras marcadas como consumidas. Si falla, **rollback**.
5. **Reparto del feedback**: 80 % entra al entrenamiento y 20 % a la validación temporal.

## Variables de entorno

| Variable | Default | Uso |
|---|---|---|
| `AGRO_AUTO_LEARN` | `1` | Activa/desactiva el hilo scheduler embebido (`0` para desactivar). |
| `AGRO_FEEDBACK_THRESHOLD` | `20` | Muestras pendientes que disparan reentrenamiento. |
| `AGRO_RETRAIN_MAX_AGE_DAYS` | `7` | Días máximos sin reentrenar. |
| `AGRO_AUTO_CHECK_INTERVAL_S` | `3600` | Frecuencia de revisión del scheduler embebido. |
| `AGRO_ADMIN_TOKEN` | — | Habilita los endpoints `/admin/*` y protege el disparo HTTP. |

## Endpoints (cuando `AGRO_ADMIN_TOKEN` está definido)

- `POST /admin/retrain` — dispara un reentrenamiento forzado. Cabecera: `x-admin-token: <token>`.
- `GET /admin/auto-learn-status` — estado (pendientes, umbral, último reentrenamiento, último resultado).

Ejemplo local:

```powershell
.\.venv\Scripts\python.exe app.py
# En otra terminal:
.\scripts\trigger_retrain.ps1 -Url http://localhost:7860 -Token "mi-token-secreto"
```

## Google Cloud Run + Cloud Scheduler

El hilo embebido es útil en local o en instancias que permanecen vivas. En Cloud Run
(scale-to-zero) usa el endpoint con Cloud Scheduler:

```bash
gcloud run services update agromuronto --region us-central1 --timeout=600
export SERVICE_URL=https://agromuronto-xxxx.a.run.app
export AGRO_ADMIN_TOKEN="mi-token-secreto"
bash scripts/deploy_cloud_scheduler.sh
```

El job queda programado por defecto los domingos a las 03:00 (America/Caracas).

## Descarga y reentrenamiento manual desde el dashboard

En el tab *📡 Monitor de Rendimiento en Tiempo Real* hay dos botones:

- **📦 Descargar datos e historial**: genera un ZIP `snapshot_pre_retrain_<fecha>.zip` en
  `%TEMP%/agromuronto_snapshots` con el dataset, resultados, pronósticos SARIMA, feedback,
  historial de reentrenamientos y un `artifacts_manifest.json` con hashes/tamaños de los
  modelos y el estado del autoaprendizaje. Es el estado **antes** de entrenar.
- **🚀 Reentrenar ahora (forzar)**: ejecuta la misma pipeline con `force=True` y muestra
  RMSE, R², accuracy, registros y feedback consumido. El contador de feedback se refresca.

Orden recomendado: descargar el snapshot → enviar muestras de campo → reentrenar.

## Verificación

- Ver el estado en el tab *📡 Monitor de Rendimiento en Tiempo Real* (contador de feedback).
- Revisar `artifacts/retrain_history.jsonl`: cada línea incluye `feedback_consumido` y métricas.
- Probar el circuito: `pytest -q tests/test_auto_learning.py`.

## Limitación importante

Las muestras de feedback son **observaciones de usuario**, no mediciones de laboratorio.
El reentrenamiento mejora la coherencia del modelo con esas observaciones; no sustituye
validación agronómica real. Las etiquetas de clase se convierten en IFA representativo
(0.80 / 0.675 / 0.51 / 0.21) salvo cuando se confirma el dictamen, que conserva el IFA predicho.
