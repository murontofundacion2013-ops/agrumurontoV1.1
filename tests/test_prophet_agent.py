# Python 3.11 | Pytest | Verificación de Agente Prophet y Reentrenamiento Semanal
import scripts.retrain_weekly as modulo_retrain
from scripts.retrain_weekly import WeeklyModelRetrainer
from src.models.prophet_agent import ProphetForecastAgent


def test_weekly_retraining_and_prophet_exact_date(monkeypatch) -> None:
    """Valida reentrenamiento completo, compuertas de calidad y consulta exacta en Prophet."""
    # Escenario fresco: se aísla del campeón acumulado en auditorías anteriores
    monkeypatch.setattr(modulo_retrain, "_mejor_score_anterior", lambda: None)
    retrainer = WeeklyModelRetrainer(epochs=10)
    audit = retrainer.execute()

    assert audit["status"] == "SUCCESS"
    assert audit["registros_entrenamiento"] >= 1152

    agent = ProphetForecastAgent()
    res = agent.predict_exact_date(estado="Guárico", target_date_str="2027-06-15")

    assert res["estado"] == "Guárico"
    assert res["fecha_consultada"] == "2027-06-15"
    assert 0.0 <= res["pronostico"]["ifa"]["valor"] <= 1.0
    assert res["pronostico"]["precip_mm"]["valor"] >= 0.0
    assert "Ventana Agronómica" in res["recomendacion_tecnica"]