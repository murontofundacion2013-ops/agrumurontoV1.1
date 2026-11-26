# Python 3.11 | Prophet == 1.1.5 | Agente Temporal con Regresor ENSO (ONI) y Detección Segura de CmdStan
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from urllib.error import URLError
from urllib.request import Request, urlopen
import io

import numpy as np
import pandas as pd

from config.settings import (
    DATASET_PATH,
    PROPHET_FORECAST_PATH,
    PROPHET_MODELS_DIR,
)
from src.etl.extract_data import classify_suitability

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

SEASON_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}


def fetch_noaa_oni_table(timeout: int = 10) -> pd.DataFrame:
    """Descarga y parsea el índice oceánico ONI (Niño 3.4) oficial desde NOAA CPC."""
    req = Request(NOAA_ONI_URL, headers={"User-Agent": "AgroMuronto/2.0"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"No fue posible descargar NOAA ONI: {exc}") from exc

    df_oni = pd.read_csv(io.StringIO(raw_text), sep=r"\s+")
    required_cols = {"SEAS", "YR", "ANOM"}
    if not required_cols.issubset(df_oni.columns):
        raise ValueError(f"Formato inesperado en tabla ONI; columnas: {list(df_oni.columns)}")

    df_oni["month"] = df_oni["SEAS"].map(SEASON_TO_MONTH)
    df_oni = df_oni.rename(columns={"YR": "year", "ANOM": "oni"})
    df_oni["year"] = pd.to_numeric(df_oni["year"], errors="coerce")
    df_oni["oni"] = pd.to_numeric(df_oni["oni"], errors="coerce")
    return df_oni[["year", "month", "oni"]].dropna()


def attach_oni_column(df: pd.DataFrame, oni_table: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Cruza automáticamente la columna 'oni' por año y mes con respaldo offline."""
    out = df.copy()
    date_series = out["ds"] if "ds" in out.columns else out["fecha"]
    ds_col = pd.to_datetime(date_series, errors="coerce")
    out["_year"] = ds_col.dt.year
    out["_month"] = ds_col.dt.month

    had_existing_oni = "oni" in out.columns
    if had_existing_oni:
        out = out.drop(columns=["oni"])

    try:
        tbl = oni_table if oni_table is not None else fetch_noaa_oni_table()
        if tbl is None or tbl.empty:
            raise ValueError("Tabla ONI vacía")
        out = out.merge(tbl, left_on=["_year", "_month"], right_on=["year", "month"], how="left")
        out["oni"] = pd.to_numeric(out["oni"], errors="coerce").ffill().bfill().fillna(0.0)
        out = out.drop(columns=["year", "month"], errors="ignore")
    except Exception as exc:
        logger.warning("Sin conexión a NOAA ONI, usando respaldo offline (0.0): %s", exc)
        out["oni"] = 0.0

    return out.drop(columns=["_year", "_month"], errors="ignore")


def _is_cmdstan_ready() -> bool:
    """Comprueba si los binarios compilados de CmdStan están instalados en el entorno."""
    try:
        import cmdstanpy
        path = cmdstanpy.cmdstan_path()
        return bool(path) and Path(path).exists()
    except Exception:
        return False


class _FourierTimeSeriesModel:
    """
    Motor matemático de descomposición temporal (tendencia lineal + armónicos de Fourier + regresor ONI)
    con intervalos de confianza del 95% y API compatible con Prophet (.fit / .predict).
    """

    def __init__(self, is_multiplicative: bool = False) -> None:
        self.is_multiplicative = is_multiplicative
        self.t0: pd.Timestamp = pd.Timestamp("2020-01-01")
        self.beta: np.ndarray = np.zeros(7, dtype=float)
        self.residual_std: float = 0.05

    def _design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        t_days = (pd.to_datetime(df["ds"]) - self.t0).dt.days.to_numpy(dtype=float)
        t_years = t_days / 365.25
        w = 2.0 * np.pi * t_years
        oni = df["oni"].to_numpy(dtype=float) if "oni" in df.columns else np.zeros_like(t_years)
        return np.column_stack([
            np.ones_like(t_years),
            t_years,
            np.sin(w),
            np.cos(w),
            np.sin(2.0 * w),
            np.cos(2.0 * w),
            oni,
        ])

    def fit(self, df: pd.DataFrame) -> "_FourierTimeSeriesModel":
        ds_parsed = pd.to_datetime(df["ds"])
        self.t0 = ds_parsed.min()
        work_df = df.assign(ds=ds_parsed)
        X = self._design_matrix(work_df)
        y = work_df["y"].to_numpy(dtype=float)
        self.beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        preds = X @ self.beta
        self.residual_std = float(np.std(y - preds)) + 1e-4
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        work_df = df.assign(ds=pd.to_datetime(df["ds"]))
        X = self._design_matrix(work_df)
        yhat = X @ self.beta
        margin = 1.96 * self.residual_std
        return pd.DataFrame({
            "ds": work_df["ds"],
            "yhat": yhat,
            "yhat_lower": yhat - margin,
            "yhat_upper": yhat + margin,
        })

    def to_dict(self) -> Dict[str, object]:
        return {
            "engine": "fourier_enso",
            "is_multiplicative": self.is_multiplicative,
            "t0": self.t0.strftime("%Y-%m-%d"),
            "beta": self.beta.tolist(),
            "residual_std": self.residual_std,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "_FourierTimeSeriesModel":
        obj = cls(is_multiplicative=bool(payload.get("is_multiplicative", False)))
        obj.t0 = pd.Timestamp(str(payload["t0"]))
        beta = np.asarray(payload["beta"], dtype=float)
        if beta.size == 6:
            beta = np.append(beta, 0.0)
        obj.beta = beta
        obj.residual_std = float(payload["residual_std"])
        return obj


class ProphetForecastAgent:
    """Agente especialista en pronóstico temporal continuo con aprendizaje ENSO para Guárico y Portuguesa."""

    TARGET_VARIABLES: tuple[str, ...] = ("precip_mm", "lst_c", "ifa")

    def __init__(
        self,
        models_dir: Path = PROPHET_MODELS_DIR,
        summary_path: Path = PROPHET_FORECAST_PATH,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.summary_path = Path(summary_path)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        self._loaded_models: Dict[str, object] = {}
        self._oni_cache: Optional[pd.DataFrame] = None

    def _get_oni_table(self) -> Optional[pd.DataFrame]:
        if self._oni_cache is None:
            try:
                self._oni_cache = fetch_noaa_oni_table()
            except Exception as exc:
                logger.warning("No se pudo cargar tabla ONI en caché: %s", exc)
                self._oni_cache = pd.DataFrame(columns=["year", "month", "oni"])
        return self._oni_cache if not self._oni_cache.empty else None

    def get_latest_oni(self) -> float:
        tbl = self._get_oni_table()
        if tbl is not None and not tbl.empty:
            return float(tbl["oni"].iloc[-1])
        return 0.0

    @staticmethod
    def _model_key(estado: str, variable: str) -> str:
        safe = (
            estado.lower()
            .replace("á", "a")
            .replace("é", "e")
            .replace("í", "i")
            .replace("ó", "o")
            .replace("ú", "u")
            .replace(" ", "_")
        )
        return f"prophet_{safe}_{variable}"

    def _create_model(self, variable: str):
        is_rain = variable == "precip_mm"
        if _is_cmdstan_ready():
            from prophet import Prophet
            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode="multiplicative" if is_rain else "additive",
                changepoint_prior_scale=0.08,
                seasonality_prior_scale=10.0,
                interval_width=0.95,
            )
            m.add_regressor("oni", standardize=True)
            return m
        return _FourierTimeSeriesModel(is_multiplicative=is_rain)

    def fit_and_serialize(self, df: pd.DataFrame, horizon_days: int = 730) -> Dict[str, object]:
        oni_tbl = self._get_oni_table()
        latest_oni = float(oni_tbl["oni"].iloc[-1]) if (oni_tbl is not None and not oni_tbl.empty) else 0.0

        summary_payload: Dict[str, object] = {
            "ultima_actualizacion": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "horizonte_dias": horizon_days,
            "ultimo_oni_noaa": latest_oni,
            "estados": {},
        }

        work_df = df.copy()
        work_df["fecha_dt"] = pd.to_datetime(work_df["fecha"], errors="coerce")
        work_df = work_df.dropna(subset=["fecha_dt", "estado"])

        for estado, group in work_df.groupby("estado"):
            estado_str = str(estado)
            monthly = (
                group.groupby("fecha_dt", as_index=False)[list(self.TARGET_VARIABLES)]
                .mean()
                .sort_values("fecha_dt")
                .rename(columns={"fecha_dt": "ds"})
            )
            monthly = attach_oni_column(monthly, oni_tbl)
            state_dict: Dict[str, object] = {}

            for var in self.TARGET_VARIABLES:
                train_df = monthly[["ds", var, "oni"]].rename(columns={var: "y"}).dropna()
                if train_df.empty:
                    logger.warning("Sin datos válidos para %s - %s; se omite.", estado_str, var)
                    continue

                model = self._create_model(var)
                model.fit(train_df)

                key = self._model_key(estado_str, var)
                model_file = self.models_dir / f"{key}.json"

                if isinstance(model, _FourierTimeSeriesModel):
                    model_file.write_text(json.dumps(model.to_dict()), encoding="utf-8")
                    future_dates = pd.date_range(
                        start=monthly["ds"].min(),
                        end=monthly["ds"].max() + pd.Timedelta(days=horizon_days),
                        freq="D",
                    )
                    future_df = pd.DataFrame({"ds": future_dates})
                else:
                    from prophet.serialize import model_to_json
                    model_file.write_text(model_to_json(model), encoding="utf-8")
                    future_df = model.make_future_dataframe(periods=horizon_days, freq="D")

                future_df = attach_oni_column(future_df, oni_tbl)
                self._loaded_models[key] = model
                fc = model.predict(future_df)

                if var == "precip_mm":
                    fc[["yhat", "yhat_lower", "yhat_upper"]] = fc[
                        ["yhat", "yhat_lower", "yhat_upper"]
                    ].clip(lower=0.0)
                elif var == "ifa":
                    fc[["yhat", "yhat_lower", "yhat_upper"]] = fc[
                        ["yhat", "yhat_lower", "yhat_upper"]
                    ].clip(lower=0.0, upper=1.0)

                sampled = fc.iloc[::7].copy()
                state_dict[var] = {
                    "fechas": sampled["ds"].dt.strftime("%Y-%m-%d").tolist(),
                    "yhat": np.round(sampled["yhat"], 4).tolist(),
                    "yhat_lower": np.round(sampled["yhat_lower"], 4).tolist(),
                    "yhat_upper": np.round(sampled["yhat_upper"], 4).tolist(),
                }

            summary_payload["estados"][estado_str] = state_dict

        self.summary_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary_payload

    def _get_model(self, estado: str, variable: str):
        key = self._model_key(estado, variable)
        if key not in self._loaded_models:
            model_file = self.models_dir / f"{key}.json"
            if not model_file.exists():
                self.fit_and_serialize(pd.read_csv(DATASET_PATH))
            if model_file.exists():
                raw_text = model_file.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict) and parsed.get("engine") in ("fourier", "fourier_enso"):
                    self._loaded_models[key] = _FourierTimeSeriesModel.from_dict(parsed)
                else:
                    from prophet.serialize import model_from_json
                    self._loaded_models[key] = model_from_json(raw_text)
            else:
                raise FileNotFoundError(f"No se pudo generar ni cargar el modelo: {model_file}")
        return self._loaded_models[key]

    def _resolve_oni_for_dates(self, dates: pd.Series, future_oni: Optional[float] = None) -> np.ndarray:
        """Asigna ONI histórico observado para fechas pasadas y latest_oni (o future_oni) para futuras."""
        dt_series = pd.to_datetime(dates)
        tbl = self._get_oni_table()
        default_fut = self.get_latest_oni() if future_oni is None else float(future_oni)
        if tbl is None or tbl.empty:
            return np.full(len(dt_series), default_fut, dtype=float)

        df_tmp = pd.DataFrame({"_year": dt_series.dt.year, "_month": dt_series.dt.month})
        merged = df_tmp.merge(tbl, left_on=["_year", "_month"], right_on=["year", "month"], how="left")
        if future_oni is not None:
            merged["oni"] = merged["oni"].fillna(float(future_oni))
        else:
            merged["oni"] = merged["oni"].ffill().fillna(default_fut)
        return merged["oni"].to_numpy(dtype=float)

    def _generate_agronomic_advisory(
        self, estado: str, target_date: pd.Timestamp, precip: float, lst_c: float, ifa: float, oni_val: float
    ) -> str:
        ciclo = (
            "Ciclo Invierno (Siembra de secano / temporal)"
            if 5 <= target_date.month <= 10
            else "Ciclo Norte-Verano (Requiere riego suplementario)"
        )
        fase_enso = (
            f"El Niño (ONI = {oni_val:+.2f})"
            if oni_val >= 0.5
            else (f"La Niña (ONI = {oni_val:+.2f})" if oni_val <= -0.5 else f"Fase Neutra (ONI = {oni_val:+.2f})")
        )
        alerts: List[str] = [f"Ventana Agronómica: {ciclo} en {estado} | Condición ENSO: {fase_enso}."]
        if precip < 60.0:
            alerts.append(
                f"Déficit hídrico proyectado ({precip:.1f} mm/mes): priorizar cultivos con riego o variedades tolerantes a sequía (sorgo)."
            )
        elif precip > 240.0:
            alerts.append(
                f"Alta lámina pluviométrica ({precip:.1f} mm/mes): verificar drenajes superficiales para evitar anegamiento radicular."
            )
        else:
            alerts.append(
                f"Disponibilidad hídrica óptima ({precip:.1f} mm/mes) para desarrollo vegetativo de maíz y arroz."
            )
        if lst_c > 32.5:
            alerts.append(
                f"Estrés térmico moderado-alto ({lst_c:.1f} °C): aplicar cobertura vegetal (mulching)."
            )
        alerts.append(f"Clasificación de Aptitud Proyectada: {classify_suitability(ifa)}.")
        return " ".join(alerts)

    def predict_exact_date(
        self, estado: str, target_date_str: str, future_oni: Optional[float] = None
    ) -> Dict[str, object]:
        target_ts = pd.to_datetime(target_date_str, format="%Y-%m-%d", errors="raise")
        oni_arr = self._resolve_oni_for_dates(pd.Series([target_ts]), future_oni=future_oni)
        oni_val = float(oni_arr[0])
        query_df = pd.DataFrame({"ds": [target_ts], "oni": [oni_val]})

        predictions: Dict[str, Dict[str, float]] = {}
        for var in self.TARGET_VARIABLES:
            model = self._get_model(estado, var)
            fc = model.predict(query_df).iloc[0]
            val, low, high = float(fc["yhat"]), float(fc["yhat_lower"]), float(fc["yhat_upper"])
            if var == "precip_mm":
                val, low, high = max(0.0, val), max(0.0, low), max(0.0, high)
            elif var == "ifa":
                val = float(np.clip(val, 0.0, 1.0))
                low = float(np.clip(low, 0.0, 1.0))
                high = float(np.clip(high, 0.0, 1.0))

            decimals = 4 if var == "ifa" else 2
            predictions[var] = {
                "valor": round(val, decimals),
                "ic_95_min": round(low, decimals),
                "ic_95_max": round(high, decimals),
            }

        advisory = self._generate_agronomic_advisory(
            estado=estado,
            target_date=target_ts,
            precip=predictions["precip_mm"]["valor"],
            lst_c=predictions["lst_c"]["valor"],
            ifa=predictions["ifa"]["valor"],
            oni_val=oni_val,
        )
        return {
            "agente": "ProphetForecastAgent v2.0 (ENSO-Aware)",
            "estado": estado,
            "fecha_consultada": target_ts.strftime("%Y-%m-%d"),
            "oni_aplicado": round(oni_val, 2),
            "pronostico": predictions,
            "aptitud_proyectada": classify_suitability(predictions["ifa"]["valor"]),
            "recomendacion_tecnica": advisory,
        }

    def get_series_for_plot(
        self,
        estado: str,
        variable: str = "precip_mm",
        horizon_days: int = 540,
        future_oni: Optional[float] = None,
    ) -> pd.DataFrame:
        """Genera la serie histórica + futura con ajuste ENSO y línea base neutra para Plotly."""
        df_raw = pd.read_csv(DATASET_PATH)
        sub = df_raw[df_raw["estado"] == estado].copy()
        sub["ds"] = pd.to_datetime(sub["fecha"], errors="coerce")
        sub = sub.dropna(subset=["ds"])

        monthly = (
            sub.groupby("ds", as_index=False)[list(self.TARGET_VARIABLES)]
            .mean()
            .sort_values("ds")
        )
        start_dt = monthly["ds"].min()
        end_dt = max(monthly["ds"].max() + pd.Timedelta(days=horizon_days), pd.Timestamp("2027-12-31"))
        grid_dates = pd.date_range(start=start_dt, end=end_dt, freq="7D")
        oni_vals = self._resolve_oni_for_dates(pd.Series(grid_dates), future_oni=future_oni)

        df_enso = pd.DataFrame({"ds": grid_dates, "oni": oni_vals})
        df_base = pd.DataFrame({"ds": grid_dates, "oni": np.zeros(len(grid_dates))})

        model = self._get_model(estado, variable)
        fc_enso = model.predict(df_enso)
        fc_base = model.predict(df_base)

        out = pd.DataFrame({
            "ds": grid_dates,
            "oni": oni_vals,
            "yhat_enso": fc_enso["yhat"].to_numpy(),
            "yhat_lower": fc_enso["yhat_lower"].to_numpy(),
            "yhat_upper": fc_enso["yhat_upper"].to_numpy(),
            "yhat_base": fc_base["yhat"].to_numpy(),
        })
        if variable == "precip_mm":
            for c in ("yhat_enso", "yhat_lower", "yhat_upper", "yhat_base"):
                out[c] = out[c].clip(lower=0.0)
        elif variable == "ifa":
            for c in ("yhat_enso", "yhat_lower", "yhat_upper", "yhat_base"):
                out[c] = out[c].clip(lower=0.0, upper=1.0)

        obs = monthly[["ds", variable]].rename(columns={variable: "y_obs"})
        return pd.merge_asof(
            out.sort_values("ds"),
            obs.sort_values("ds"),
            on="ds",
            tolerance=pd.Timedelta(days=4),
            direction="nearest",
        )