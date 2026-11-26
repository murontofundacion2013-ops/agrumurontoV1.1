# Python 3.10+ | Pytest | Suite de Verificación Ingenieril AgroMüröntö IA
import numpy as np
import pytest
import torch

from config.settings import AGRO_CONFIG, RESULTS_CSV_PATH
from src.etl.extract_data import AgroDataExtractor, compute_fertility_index
from src.models.architectures import AgroLSTM, HybridFertilityMLP
from src.models.predictor import AgroPredictorService
from src.models.train_pipeline import AgroTrainingPipeline
from src.ui.maps_plotter import build_fertility_folium_map


def test_fertility_index_bounds_and_monotonicity() -> None:
    """Verifica que el IFA respete [0, 1] y responda positivamente al vigor y carbono."""
    ifa_low = compute_fertility_index(
        ndvi=np.array([0.20]),
        ndwi=np.array([-0.25]),
        soc_g_kg=np.array([7.0]),
        ph_suelo=np.array([4.6]),
        lst_c=np.array([35.0]),
        precip_mm=np.array([25.0]),
    )[0]
    ifa_high = compute_fertility_index(
        ndvi=np.array([0.78]),
        ndwi=np.array([0.30]),
        soc_g_kg=np.array([26.0]),
        ph_suelo=np.array([6.3]),
        lst_c=np.array([27.5]),
        precip_mm=np.array([180.0]),
    )[0]

    assert 0.0 <= ifa_low <= 1.0
    assert 0.0 <= ifa_high <= 1.0
    assert ifa_high > ifa_low


def test_pytorch_architectures_tensor_shapes() -> None:
    """Valida dimensiones de salida de AgroLSTM y HybridFertilityMLP."""
    batch_size = 4
    seq_len = AGRO_CONFIG.sequence_length
    feat_dim = len(AGRO_CONFIG.feature_columns)

    lstm = AgroLSTM(input_dim=feat_dim, hidden_dim=48, num_layers=2)
    mlp = HybridFertilityMLP(spatial_dim=feat_dim, latent_dim=48, num_classes=4)

    x_seq = torch.randn(batch_size, seq_len, feat_dim)
    x_curr = torch.randn(batch_size, feat_dim)

    z = lstm.encode(x_seq)
    ifa_lstm = lstm(x_seq)
    ifa_mlp, logits = mlp(x_curr, z)

    assert z.shape == (batch_size, 48)
    assert ifa_lstm.shape == (batch_size, 1)
    assert ifa_mlp.shape == (batch_size, 1)
    assert logits.shape == (batch_size, 4)


def test_end_to_end_training_and_low_latency_inference() -> None:
    """
    Prueba de integración completa:
    1. Entrena SARIMA + AgroLSTM + HybridFertilityMLP.
    2. Verifica métricas mínimas de calidad (R2 > 0.70, RMSE < 0.08).
    3. Verifica el SLA estricto de inferencia < 50 ms en CPU.
    """
    metrics = AgroTrainingPipeline(epochs=15).run(force_etl=False)
    assert metrics["val_rmse"] < 0.08
    assert metrics["val_r2"] > 0.70

    service = AgroPredictorService()
    result = service.predict_point(
        lat=9.3303,
        lon=-69.1194,
        ndvi=0.65,
        evi=0.48,
        ndwi=0.20,
        lst_c=28.8,
        precip_mm=155.0,
        soc_g_kg=21.0,
        ph_suelo=6.1,
        cic_cmol_kg=19.5,
        delta_temp_c=1.2,
        delta_precip_pct=-10.0,
    )

    assert 0.0 <= result["ifa_score"] <= 1.0
    assert result["estado_referencia"] == "Portuguesa"
    assert result["latencia_ms"] < 50.0, f"Latencia excedió SLA: {result['latencia_ms']} ms"


def test_folium_map_html_generation() -> None:
    """Asegura que el generador cartográfico produzca HTML válido con marcadores."""
    if not RESULTS_CSV_PATH.exists():
        AgroTrainingPipeline(epochs=10).run()
    import pandas as pd
    df = pd.read_csv(RESULTS_CSV_PATH)
    html_out = build_fertility_folium_map(df, selected_year=2025)
    assert "<div" in html_out
    assert "Calabozo" in html_out
    assert "Acarigua" in html_out