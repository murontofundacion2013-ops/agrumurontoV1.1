# Python 3.11 | Pruebas unitarias del evaluador FAO (sin conexión a internet)
from src.models.fao_evaluator import (
    aplicar_ley_del_minimo,
    calcular_rendimiento,
    clasificar_textura_usda,
    evaluate_fao,
    load_crops_config,
)


def test_triangulo_textural_usda() -> None:
    """Casos canónicos del triángulo textural USDA."""
    assert clasificar_textura_usda(40, 40, 20) == "Franco"
    assert clasificar_textura_usda(55, 30, 15) == "Franco-arenoso"
    assert clasificar_textura_usda(90, 7, 3) == "Arenoso"
    assert clasificar_textura_usda(8, 52, 40) == "Arcilloso-limoso"
    assert clasificar_textura_usda(30, 25, 45) == "Arcilloso"
    assert clasificar_textura_usda(45, 10, 45) == "Arcilloso-arenoso"
    assert clasificar_textura_usda(20, 60, 20) == "Franco-limoso"
    # Se normalizan fracciones que no suman 100
    assert clasificar_textura_usda(4, 4, 2) == "Franco"


def test_ley_del_minimo() -> None:
    """Un factor N1/N2 convierte la clase global en No Apta."""
    base = {
        "pendiente_pct": "S1",
        "ph": "S2",
        "textura": "S1",
        "altitud_msnm": "S1",
        "balance_hidrico_mm": "S2",
    }

    clase, factor = aplicar_ley_del_minimo({**base, "ph": "N1"})
    assert (clase, factor) == ("N1", "ph")

    clase, factor = aplicar_ley_del_minimo({**base, "textura": "N2"})
    assert (clase, factor) == ("N2", "textura")

    # Sin factores restrictivos, gana la peor clase S
    clase, factor = aplicar_ley_del_minimo({**base, "pendiente_pct": "S3"})
    assert (clase, factor) == ("S3", "pendiente_pct")


def test_calculo_rendimiento() -> None:
    """R = potencial * coef_suelo * coef_hidrico * coef_clima_altitud."""
    resultado = calcular_rendimiento(7500.0, 0.8, 0.5, 1.0)
    assert resultado["rendimiento_estimado_kg_ha"] == 3000.0
    assert resultado["porcentaje_alcanzado"] == 40.0


def test_config_cultivos() -> None:
    """El JSON incluye al menos cinco cultivos con rendimiento potencial."""
    config = load_crops_config()
    assert {"maiz", "arroz", "sorgo", "cana_de_azucar", "cafe"}.issubset(config["cultivos"])
    for cultivo in config["cultivos"].values():
        assert cultivo["rendimiento_potencial_kg_ha"] > 0


def test_evaluacion_offline_esquema_y_determinismo() -> None:
    """Sin GEE: 4 secciones, 60 meses y resultado reproducible."""
    resultado = evaluate_fao(
        lat=9.3303, lon=-69.1194, cultivo="maiz", forzar_fallback=True
    )
    assert set(resultado) == {
        "caracterizacion_fisica_suelo_hidrico",
        "zonificacion_aptitud_fao",
        "rendimiento_estimado",
        "serie_historica_5_anios",
    }
    assert resultado["caracterizacion_fisica_suelo_hidrico"]["origen_datos"] == "fallback_calibrado"
    assert resultado["caracterizacion_fisica_suelo_hidrico"]["advertencias"]
    serie = resultado["serie_historica_5_anios"]
    assert serie["meses"] == 60
    assert len(serie["fechas"]) == len(serie["ndvi_medio"]) == len(serie["precipitacion_mm"]) == 60
    assert all(0.0 <= v <= 1.0 for v in serie["ndvi_medio"])

    otro = evaluate_fao(lat=9.3303, lon=-69.1194, cultivo="maiz", forzar_fallback=True)
    assert otro == resultado
