# Python 3.10+ | PyTorch >= 2.1 | Statsmodels >= 0.14 | Scikit-Learn
import json
import logging
import pickle
from typing import Any, Dict, List, Optional, Tuple
# torch primero: evita conflictos de DLL en Windows al importar pandas/pyarrow antes
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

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
from src.models.prophet_agent import ProphetForecastAgent

logger = logging.getLogger(__name__)

CLASS_MAP: Dict[str, int] = {
    "Restringida (Clase IV - Riesgo Edafoclimático)": 0,
    "Moderadamente Apta (Clase III - Requiere Enmienda/Riego)": 1,
    "Apta (Clase II - Manejo Estándar)": 2,
    "Muy Apta (Clase I - Alto Rendimiento)": 3,
}


class AgroTrainingPipeline:
    """
    Orquesta el entrenamiento secuencial en 3 etapas:
    1. SARIMA por estado (Guárico y Portuguesa) para pronóstico climático.
    2. AgroLSTM sobre ventanas deslizantes temporales para dinámica fenológica.
    3. HybridFertilityMLP fusionando vectores espaciales + embeddings LSTM.
    """

    def __init__(self, epochs: int = 35, batch_size: int = 32, lr: float = 1e-3) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cpu")

    def _fit_sarima_forecasts(self, df: pd.DataFrame) -> Dict[str, object]:
        """Ajusta modelos SARIMA(1,0,1)(1,1,0)[12] para precipitación, temperatura e IFA por estado."""
        forecasts: Dict[str, object] = {"horizon_months": AGRO_CONFIG.forecast_horizon, "estados": {}}
        horizon = AGRO_CONFIG.forecast_horizon

        for estado, group in df.groupby("estado"):
            monthly = (
                group.groupby("fecha", as_index=False)[["precip_mm", "lst_c", "ifa"]]
                .mean()
                .sort_values("fecha")
            )
            future_dates = (
                pd.date_range(
                    start=pd.to_datetime(monthly["fecha"].iloc[-1]) + pd.DateOffset(months=1),
                    periods=horizon,
                    freq="MS",
                )
                .strftime("%Y-%m-%d")
                .tolist()
            )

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
            m_df = m_df.sort_values("fecha").reset_index(drop=True)
            scaled_feats = scaler.transform(m_df[feat_cols].to_numpy(dtype=np.float32))
            ifas = m_df["ifa"].to_numpy(dtype=np.float32)
            classes = m_df["aptitud_siembra"].map(CLASS_MAP).fillna(1).to_numpy(dtype=np.int64)

            for idx in range(seq_len, len(m_df)):
                X_seq_list.append(scaled_feats[idx - seq_len : idx])
                X_curr_list.append(scaled_feats[idx])
                y_ifa_list.append(float(ifas[idx]))
                y_cls_list.append(int(classes[idx]))
                meta_rows.append(m_df.iloc[idx])

        if not X_seq_list:
            raise ValueError("No hay suficientes registros para construir secuencias temporales.")

        return (
            np.asarray(X_seq_list, dtype=np.float32),
            np.asarray(X_curr_list, dtype=np.float32),
            np.asarray(y_ifa_list, dtype=np.float32).reshape(-1, 1),
            np.asarray(y_cls_list, dtype=np.int64),
            pd.DataFrame(meta_rows).reset_index(drop=True),
        )

    def run(
        self,
        force_etl: bool = False,
        feedback_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Ejecuta el pipeline completo e inyecta muestras de feedback cuando hay."""
        torch.manual_seed(42)
        np.random.seed(42)

        df = AgroDataExtractor().run(force_refresh=force_etl)
        if feedback_rows:
            fb_df = pd.DataFrame(feedback_rows)
            df = pd.concat([df, fb_df], ignore_index=True, sort=False)
            logger.info("Inyectadas %d muestras de feedback en el entrenamiento.", len(fb_df))
        self._fit_sarima_forecasts(df)
        ProphetForecastAgent().fit_and_serialize(df)

        feat_cols = list(AGRO_CONFIG.feature_columns)

        # Ajustar el escalador solo con la porción temporal inicial para evitar fuga de datos
        sorted_dates = sorted(df["fecha"].unique())
        cutoff_idx = max(1, int(len(sorted_dates) * 0.80))
        cutoff_date = sorted_dates[cutoff_idx - 1]

        train_df = df[df["fecha"] <= cutoff_date]
        if train_df.empty:
            train_df = df

        scaler = StandardScaler()
        scaler.fit(train_df[feat_cols].to_numpy(dtype=np.float32))
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(scaler, f)

        X_seq, X_curr, y_ifa, y_cls, meta_df = self._build_sequences(df, scaler)

        # Máscara temporal estricta sobre meta_df para separar entrenamiento y validación reciente
        val_mask = (meta_df["fecha"] > cutoff_date).to_numpy()
        train_mask = ~val_mask

        if not np.any(train_mask) or not np.any(val_mask):
            split_idx = max(1, int(len(X_seq) * 0.80))
            train_mask = np.zeros(len(X_seq), dtype=bool)
            train_mask[:split_idx] = True
            val_mask = ~train_mask

        # El feedback de campo debe influir en el modelo: 80% entrena, 20% valida
        if "_feedback" in meta_df.columns:
            fb_idx = np.flatnonzero(meta_df["_feedback"].eq(True).to_numpy(dtype=bool))
            if fb_idx.size:
                n_train = max(1, int(round(0.8 * fb_idx.size)))
                fb_train = fb_idx[:n_train]
                fb_val = fb_idx[n_train:]
                train_mask[fb_train] = True
                val_mask[fb_train] = False
                if fb_val.size:
                    val_mask[fb_val] = True
                    train_mask[fb_val] = False
                logger.info(
                    "Feedback repartido: %d para entrenamiento, %d para validación.",
                    len(fb_train),
                    len(fb_val),
                )

        train_ds = TensorDataset(
            torch.tensor(X_seq[train_mask]),
            torch.tensor(X_curr[train_mask]),
            torch.tensor(y_ifa[train_mask]),
            torch.tensor(y_cls[train_mask]),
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

        val_ifa_true = y_ifa[val_mask].squeeze(-1)
        val_ifa_pred = ifa_hat[val_mask]
        val_cls_true = y_cls[val_mask]
        val_cls_pred = cls_hat[val_mask]

        rmse = float(np.sqrt(mean_squared_error(val_ifa_true, val_ifa_pred)))
        r2 = float(r2_score(val_ifa_true, val_ifa_pred))
        acc = float(accuracy_score(val_cls_true, val_cls_pred))

        meta_df["ifa_predicho"] = np.round(ifa_hat, 4)
        meta_df["error_absoluto"] = np.round(np.abs(meta_df["ifa"] - meta_df["ifa_predicho"]), 4)
        meta_df["aptitud_predicha"] = meta_df["ifa_predicho"].apply(classify_suitability)
        meta_df.to_csv(RESULTS_CSV_PATH, index=False)

        metrics = {
            "val_rmse": round(rmse, 5),
            "val_r2": round(r2, 4),
            "val_accuracy": round(acc, 4),
            "feedback_samples": len(feedback_rows or []),
        }
        logger.info("Entrenamiento completado con métricas: %s", metrics)
        return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    AgroTrainingPipeline().run()