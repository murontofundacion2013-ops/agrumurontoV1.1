#!/usr/bin/env bash
# Programa el reentrenamiento semanal en Google Cloud Scheduler.
# Requiere: gcloud CLI autenticado, Cloud Run desplegado y AGRO_ADMIN_TOKEN configurado.
set -euo pipefail

: "${SERVICE_URL:?Debes definir SERVICE_URL con la URL de Cloud Run}"
: "${AGRO_ADMIN_TOKEN:?Debes definir AGRO_ADMIN_TOKEN (el mismo que en Cloud Run)}"

LOCATION="${LOCATION:-us-central1}"
SCHEDULE="${SCHEDULE:-0 3 * * 0}"
TIME_ZONE="${TIME_ZONE:-America/Caracas}"

gcloud scheduler jobs delete agromuronto-weekly-retrain \
  --location="$LOCATION" --quiet 2>/dev/null || true

gcloud scheduler jobs create http agromuronto-weekly-retrain \
  --location="$LOCATION" \
  --schedule="$SCHEDULE" \
  --time-zone="$TIME_ZONE" \
  --uri="${SERVICE_URL%/}/admin/retrain" \
  --http-method=POST \
  --headers="x-admin-token=${AGRO_ADMIN_TOKEN}" \
  --attempt-deadline=540s

echo "Cloud Scheduler creado: agromuronto-weekly-retrain ($SCHEDULE, $TIME_ZONE)"
