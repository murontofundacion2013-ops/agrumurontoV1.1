# Python 3.10+ | PyTorch >= 2.1 | Statsmodels >= 0.14 | Scikit-Learn
import json
import logging
import pickle
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import (
    AGRO_CONFIG,
    LSTM_MODEL_PATH,
    MLP_MODEL_PATH,
    RESULTS_CSV_PATH,
    SARIMA_FORECAST_PATH,
    SCALER_PATH,
)
from src.etl.extract_data import AgroDataExtractor, classify_suitability
from src.models.architectures import AgroLSTM, HybridFertilityMLP

logger = logging.getLogger(__name__)

CLASS_MAP: Dict[str, int] = {
    "Restringida (Clase IV - Riesgo Edafoclimático)": 0,
    "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)": 1,
    "Apta (Clase II - Manejo Estándar)": 2,
    "Muy Apta (Clase I - Alto Rendimiento)": 3,
}


class AgroTrainingPipeline:
    """
    Orquesta el entrenamiento secuencial en 3 etapas (SRP):
    1. SARIMA por estado (Guárico y Portuguesa) para pronóstico climático 2026-2027.
    2. AgroLSTM sobre ventanas deslizantes de 12 meses para dinámica fenológica.
    3. HybridFertilityMLP fusionando vectores espaciales + embeddings LSTM.
    """

    def __init__(self, epochs: int = 35, batch_size: int = 32, lr: float = 1e-3) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cpu")  # Garantiza paridad determinista con Cloud Run CPU

    def _fit_sarima_forecasts(self, df: pd.DataFrame) -> Dict[str, object]:
        """Ajusta modelos SARIMA(1,0,1)(1,1,0)[12] para precipitación y temperatura por estado."""
        forecasts: Dict[str, object] = {"horizon_months": AGRO_CONFIG.forecast_horizon, "estados": {}}
        horizon = AGRO_CONFIG.forecast_horizon

        for estado, group in df.groupby("estado"):
            monthly = (
                group.groupby("fecha", as_index=False)[["precip_mm", "lst_c", "ifa"]]
                .mean()
                .sort_values("fecha")
            )
            future_dates = pd.date_range(
                start=pd.to_datetime(monthly["fecha"].iloc[-1]) + pd.DateOffset(months=1),
                periods=horizon,
                freq="MS",
            ).strftime("%Y-%m-%d").tolist()

            state_payload: Dict[str, object] = {
                "fechas_historicas": monthly["fecha"].tolist(),
                "fechas_pronostico": future_dates,
            }

            for col in ("precip_mm", "lst_c", "ifa"):
                series = monthly[col].astype(float).to_numpy()
                try:
                    model = SARIMAX(
                        series,
                        order=(1, 0, 1),
                        seasonal_order=(1, 1, 0, 12),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit(disp=False)
                    pred = res.get_forecast(steps=horizon)
                    mean_fc = np.round(pred.predicted_mean, 3).tolist()
                    conf_int = np.round(pred.conf_int(alpha=0.05), 3)
                    lower_fc = conf_int[:, 0].tolist()
                    upper_fc = conf_int[:, 1].tolist()
                except Exception as exc:
                    logger.warning("SARIMA fallback estacional para %s-%s: %s", estado, col, exc)
                    seasonal_tail = series[-12:]
                    mean_fc = np.round(np.tile(seasonal_tail, 2)[:horizon], 3).tolist()
                    std_val = float(np.std(series)) * 0.5
                    lower_fc = np.round(np.array(mean_fc) - std_val, 3).tolist()
                    upper_fc = np.round(np.array(mean_fc) + std_val, 3).tolist()

                state_payload[col] = {
                    "historico": np.round(series, 3).tolist(),
                    "pronostico": mean_fc,
                    "ic_inferior": lower_fc,
                    "ic_superior": upper_fc,
                }

            forecasts["estados"][str(estado)] = state_payload

        with open(SARIMA_FORECAST_PATH, "w", encoding="utf-8") as f:
            json.dump(forecasts, f, ensure_ascii=False, indent=2)
        logger.info("Pronósticos SARIMA guardados en %s", SARIMA_FORECAST_PATH)
        return forecasts

    def _build_sequences(
        self, df: pd.DataFrame, scaler: StandardScaler
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """Construye tensores de secuencias temporales por municipio manteniendo orden cronológico."""
        seq_len = AGRO_CONFIG.sequence_length
        feat_cols = list(AGRO_CONFIG.feature_columns)

        X_seq_list: List[np.ndarray] = []
        X_curr_list: List[np.ndarray] = []
        y_ifa_list: List[float] = []
        y_cls_list: List[int] = []
        meta_rows: List[pd.Series] = []

        for _, m_df in df.sort_values(["municipio", "fecha"]).groupby("municipio"):
            scaled_feats = scaler.transform(m_df[feat_cols].to_numpy(dtype=np.float32))
            ifas = m_df["ifa"].to_numpy(dtype=np.float32)
            classes = m_df["aptitud_siembra"].map(CLASS_MAP).fillna(1).to_numpy(dtype=np.int64)

            for idx in range(seq_len, len(m_df)):
                X_seq_list.append(scaled_feats[idx - seq_len : idx])
                X_curr_list.append(scaled_feats[idx])
                y_ifa_list.append(float(ifas[idx]))
                y_cls_list.append(int(classes[idx]))
                meta_rows.append(m_df.iloc[idx])

        return (
            np.asarray(X_seq_list, dtype=np.float32),
            np.asarray(X_curr_list, dtype=np.float32),
            np.asarray(y_ifa_list, dtype=np.float32).reshape(-1, 1),
            np.asarray(y_cls_list, dtype=np.int64),
            pd.DataFrame(meta_rows).reset_index(drop=True),
        )

    def run(self, force_etl: bool = False) -> Dict[str, float]:
        """Ejecuta el pipeline completo y guarda artefactos listos para Cloud Run."""
        torch.manual_seed(42)
        np.random.seed(42)

        df = AgroDataExtractor().run(force_refresh=force_etl)
        self._fit_sarima_forecasts(df)

        # En src/models/train_pipeline.py (importar ProphetForecastAgent arriba)
        from src.models.prophet_agent import ProphetForecastAgent

        # Dentro de AgroTrainingPipeline.run():
        df = AgroDataExtractor().run(force_refresh=force_etl)
        self._fit_sarima_forecasts(df)
        ProphetForecastAgent().fit_and_serialize(df)

        feat_cols = list(AGRO_CONFIG.feature_columns)
        scaler = StandardScaler()
        scaler.fit(df[feat_cols].to_numpy(dtype=np.float32))
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)

        X_seq, X_curr, y_ifa, y_cls, meta_df = self._build_sequences(df, scaler)

        # División temporal estricta (80% entrenamiento histórico, 20% validación reciente)
        split_idx = int(len(X_seq) * 0.80)
        train_ds = TensorDataset(
            torch.tensor(X_seq[:split_idx]),
            torch.tensor(X_curr[:split_idx]),
            torch.tensor(y_ifa[:split_idx]),
            torch.tensor(y_cls[:split_idx]),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        # Etapa 2: Entrenamiento AgroLSTM
        input_dim = len(feat_cols)
        lstm_model = AgroLSTM(input_dim=input_dim, hidden_dim=48, num_layers=2).to(self.device)
        opt_lstm = torch.optim.AdamW(lstm_model.parameters(), lr=self.lr, weight_decay=1e-4)
        mse_loss = nn.MSELoss()

        lstm_model.train()
        for _ in range(self.epochs):
            for bx_seq, _, by_ifa, _ in train_loader:
                opt_lstm.zero_grad()
                pred_ifa = lstm_model(bx_seq)
                loss = mse_loss(pred_ifa, by_ifa)
                loss.backward()
                opt_lstm.step()

        torch.save(lstm_model.state_dict(), LSTM_MODEL_PATH)

        # Etapa 3: Entrenamiento HybridFertilityMLP con embeddings temporales congelados
        lstm_model.eval()
        mlp_model = HybridFertilityMLP(spatial_dim=input_dim, latent_dim=48, num_classes=4).to(self.device)
        opt_mlp = torch.optim.AdamW(mlp_model.parameters(), lr=self.lr, weight_decay=1e-4)
        ce_loss = nn.CrossEntropyLoss()

        mlp_model.train()
        for _ in range(self.epochs):
            for bx_seq, bx_curr, by_ifa, by_cls in train_loader:
                with torch.no_grad():
                    z_temp = lstm_model.encode(bx_seq)
                opt_mlp.zero_grad()
                pred_ifa, pred_logits = mlp_model(bx_curr, z_temp)
                loss = mse_loss(pred_ifa, by_ifa) + 0.25 * ce_loss(pred_logits, by_cls)
                loss.backward()
                opt_mlp.step()

        torch.save(mlp_model.state_dict(), MLP_MODEL_PATH)

        # Evaluación integral y generación de tabla georreferenciada de resultados
        mlp_model.eval()
        with torch.inference_mode():
            all_z = lstm_model.encode(torch.tensor(X_seq))
            all_ifa_pred, all_logits = mlp_model(torch.tensor(X_curr), all_z)
            ifa_hat = all_ifa_pred.squeeze(-1).numpy()
            cls_hat = torch.argmax(all_logits, dim=-1).numpy()

        val_ifa_true = y_ifa[split_idx:].squeeze(-1)
        val_ifa_pred = ifa_hat[split_idx:]
        val_cls_true = y_cls[split_idx:]
        val_cls_pred = cls_hat[split_idx:]

        rmse = float(np.sqrt(mean_squared_error(val_ifa_true, val_ifa_pred)))
        r2 = float(r2_score(val_ifa_true, val_ifa_pred))
        acc = float(accuracy_score(val_cls_true, val_cls_pred))

        meta_df["ifa_predicho"] = np.round(ifa_hat, 4)
        meta_df["error_absoluto"] = np.round(np.abs(meta_df["ifa"] - meta_df["ifa_predicho"]), 4)
        meta_df["aptitud_predicha"] = meta_df["ifa_predicho"].apply(classify_suitability)
        meta_df.to_csv(RESULTS_CSV_PATH, index=False)

        metrics = {"val_rmse": round(rmse, 5), "val_r2": round(r2, 4), "val_accuracy": round(acc, 4)}
        logger.info("Entrenamiento completado con métricas: %s", metrics)
        return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    AgroTrainingPipeline().run()