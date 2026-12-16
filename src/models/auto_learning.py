# Python 3.11 | Motor de autoaprendizaje: dispara reentrenamientos por feedback o ciclo
"""Scheduler embebido y compuertas de activación del reentrenamiento.

La app en producción no entrena en cada request: este módulo decide cuándo
ejecutar la pipeline (por volumen de feedback o por antigüedad) y expone un
método `run_once` que también puede llamar un Cloud Scheduler mediante HTTP.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config.settings import ARTIFACTS_DIR
from scripts.retrain_weekly import AUDIT_LOG_PATH, WeeklyModelRetrainer
from src.models.feedback_store import FeedbackStore

logger = logging.getLogger("agromuronto.auto-learning")

LOCK_FILE = ARTIFACTS_DIR / ".retrain.lock"

_scheduler_singleton: AutoLearningScheduler | None = None


def get_auto_learner() -> "AutoLearningScheduler":
    """Instancia compartida por la app, el dashboard y los endpoints admin."""
    global _scheduler_singleton
    if _scheduler_singleton is None:
        _scheduler_singleton = AutoLearningScheduler()
    return _scheduler_singleton


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


class AutoLearningScheduler:
    """Vigía feedback y antigüedad; lanza `WeeklyModelRetrainer` cuando corresponde."""

    def __init__(
        self,
        store: FeedbackStore | None = None,
        retrainer: WeeklyModelRetrainer | None = None,
        *,
        check_interval_s: int | None = None,
        min_feedback: int | None = None,
        max_age_days: int | None = None,
        audit_path: Path = AUDIT_LOG_PATH,
        harvester: Any | None = None,
    ) -> None:
        self.store = store or FeedbackStore()
        self.retrainer = retrainer or WeeklyModelRetrainer(store=self.store, harvester=harvester)
        self.check_interval_s = check_interval_s or _env_int("AGRO_AUTO_CHECK_INTERVAL_S", 3600)
        self.min_feedback = min_feedback or _env_int("AGRO_FEEDBACK_THRESHOLD", 20)
        self.max_age_days = max_age_days or _env_int("AGRO_RETRAIN_MAX_AGE_DAYS", 7)
        self.audit_path = Path(audit_path)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._trigger_lock = threading.Lock()
        self._last_result: dict[str, Any] | None = None

    def last_success(self) -> datetime | None:
        if not self.audit_path.exists():
            return None
        latest: datetime | None = None
        with self.audit_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("status") != "SUCCESS":
                    continue
                try:
                    ts = datetime.strptime(record["timestamp_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
                        tzinfo=timezone.utc
                    )
                except (KeyError, ValueError, TypeError):
                    continue
                if latest is None or ts > latest:
                    latest = ts
        return latest

    def status(self) -> dict[str, Any]:
        pending = self.store.count_pending()
        last = self.last_success()
        now = datetime.now(timezone.utc)
        days = (now - last).days if last else self.max_age_days
        due = pending >= self.min_feedback or days >= self.max_age_days
        if pending >= self.min_feedback:
            reason = f"{pending} muestras de feedback pendientes (umbral {self.min_feedback})"
        elif days >= self.max_age_days:
            reason = f"{days} días sin reentrenar (ciclo {self.max_age_days} días)"
        else:
            reason = f"{pending}/{self.min_feedback} feedback · {days}/{self.max_age_days} días"
        return {
            "due": due,
            "reason": reason,
            "pending_feedback": pending,
            "feedback_threshold": self.min_feedback,
            "days_since_retrain": days,
            "last_retrain_utc": last.strftime("%Y-%m-%dT%H:%M:%SZ") if last else None,
            "last_result": self._last_result,
        }

    def run_once(
        self, force: bool = False, ingesta_ya_realizada: bool = False
    ) -> dict[str, Any] | None:
        status = self.status()
        if not force and not status["due"]:
            return None
        with self._trigger_lock:
            if LOCK_FILE.exists():
                logger.warning("Reentrenamiento ya en curso; se omite disparo automático.")
                skipped = {"status": "SKIPPED", "reason": "reentrenamiento en curso"}
                self._last_result = skipped
                return skipped
            logger.info("Disparando reentrenamiento automático: %s", status["reason"])
            try:
                audit = self.retrainer.execute(
                    ingesta_ya_realizada=ingesta_ya_realizada
                )
                self._last_result = audit
                return audit
            except Exception as exc:  # el retrainer ya hizo rollback
                logger.error("Fallo en reentrenamiento automático: %s", exc)
                failed = {"status": "FAILED", "reason": str(exc)}
                self._last_result = failed
                return failed

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        def _loop() -> None:
            while not self._stop.is_set():
                try:
                    self.run_once()
                except Exception as exc:  # pragma: no cover - hilo daemon
                    logger.exception("Error en ciclo de autoaprendizaje: %s", exc)
                self._stop.wait(max(30, self.check_interval_s))

        self._thread = threading.Thread(
            target=_loop, name="agromuronto-auto-learning", daemon=True
        )
        self._thread.start()
        logger.info(
            "Autoaprendizaje activo: revisión cada %ss, umbral %s feedbacks, ciclo %s días.",
            self.check_interval_s,
            self.min_feedback,
            self.max_age_days,
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
