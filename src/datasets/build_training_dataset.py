"""Build calendar-aligned training and rolling one-step evaluation sequences."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.eda.analyze_features import encode_features
from src.eda.analyze_temporal import feature_sets
from src.eda.eda_train import FEATURE_GROUPS
from src.paths import PROCESSED_DATA_DIR


INPUT_PATH = PROCESSED_DATA_DIR / "extended_daily.csv"
LOG_COLUMNS = {
    "LOG0": (),
    "LOG1": ("PM10",),
    "LOG2": ("precipitation",),
    "LOG3": ("PM10", "precipitation"),
}
SCALERS = {"standard": StandardScaler, "robust": RobustScaler}


@dataclass(frozen=True)
class DataConfig:
    train_start: str = "2015-01-01"
    train_end: str = "2022-12-31"
    validation_start: str = "2023-01-01"
    validation_end: str = "2023-12-31"
    feature_set: str = "F3"
    lookback: int = 3
    forward_fill_limit: int = 2
    log_transform: str = "LOG0"
    scaler: str = "standard"


@dataclass(frozen=True)
class SequenceData:
    X_raw: np.ndarray
    X_transformed: np.ndarray
    X_scaled: np.ndarray
    y: np.ndarray
    target_dates: pd.DatetimeIndex
    input_end_dates: pd.DatetimeIndex
    feature_names: tuple[str, ...]
    persistence: np.ndarray
    evening_persistence: np.ndarray
    coverage: dict

    def flatten(self, *, scaled: bool) -> np.ndarray:
        values = self.X_scaled if scaled else self.X_transformed
        return values.reshape(len(values), len(self.feature_names) * values.shape[1])


@dataclass(frozen=True)
class TrainingDataset:
    train: SequenceData
    validation: SequenceData
    scaler: StandardScaler | RobustScaler
    scaler_fit_dates: pd.DatetimeIndex
    test: SequenceData | None = None


def load_daily_data(start: str, end: str, path=INPUT_PATH) -> pd.DataFrame:
    """Read the schema and dates, then interpret observations only in the requested range."""
    source = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    columns = [name for group in FEATURE_GROUPS.values() for name in group]
    if source.columns.tolist() != ["date", *columns]:
        raise ValueError(f"Unexpected input columns or order: {source.columns.tolist()}")
    dates = pd.to_datetime(source["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any():
        raise ValueError("Missing input date")
    in_scope = dates.between(start, end)
    frame = source.loc[in_scope, columns].apply(pd.to_numeric, errors="raise").astype("float64")
    frame.index = pd.DatetimeIndex(dates.loc[in_scope], name="date")
    if not frame.index.equals(pd.date_range(start, end, freq="D")):
        raise ValueError("Expected unique, sorted, continuous calendar dates in the requested range")
    if np.isinf(frame.to_numpy()).any():
        raise ValueError("Infinite observation in the requested range")
    return frame


def prepare_inputs(features: pd.DataFrame, limit: int) -> pd.DataFrame:
    if limit not in (0, 1, 2):
        raise ValueError("Forward-fill limit must be 0, 1, or 2 calendar days")
    if limit == 0:
        return features.copy()
    columns = features.columns.difference(["precipitation"], sort=False)
    prepared = features.copy()
    prepared[columns] = features[columns].ffill(limit=limit)
    return prepared


def build_training_dataset(
    frame: pd.DataFrame, config: DataConfig, *, test_period: tuple[str, str] | None = None
) -> TrainingDataset:
    train_start, train_end, val_start, val_end = map(pd.Timestamp, (
        config.train_start, config.train_end, config.validation_start, config.validation_end,
    ))
    if not train_start <= train_end < val_start <= val_end:
        raise ValueError("Train must precede Validation")
    end = val_end
    if test_period is not None:
        test_start, test_end = map(pd.Timestamp, test_period)
        if not val_end < test_start <= test_end:
            raise ValueError("Validation must precede Test")
        end = test_end
    daily = frame.loc[train_start:end]
    dates = daily.index
    if not dates.equals(pd.date_range(train_start, end, freq="D")):
        raise ValueError("The requested calendar must be ordered, continuous, and fully available")
    lookback = config.lookback
    if not isinstance(lookback, int) or not 1 <= lookback < len(dates):
        raise ValueError("Lookback must be a positive integer smaller than the calendar")

    encoded = encode_features(daily)
    names = tuple(feature_sets(encoded)[config.feature_set])
    original = encoded[list(names)]
    raw = prepare_inputs(original, config.forward_fill_limit)
    transformed = raw.copy()
    for name in LOG_COLUMNS[config.log_transform]:
        if raw[name].lt(0).any():
            raise ValueError(f"Negative value in {name} for {config.log_transform}")
        transformed[name] = np.log1p(raw[name])

    observed = daily["PM25"].to_numpy()
    evening = daily["pm25_evening"].to_numpy()
    ends = np.arange(lookback - 1, len(dates) - 1)
    target_dates = dates[ends + 1]
    complete_day = np.isfinite(transformed.to_numpy()).all(axis=1)
    complete_input = sliding_window_view(complete_day, lookback)[:-1].all(axis=1)
    observed_target = np.isfinite(observed[ends + 1])
    observed_persistence = np.isfinite(observed[ends])
    keep = observed_target & complete_input & observed_persistence
    train_period = (target_dates >= train_start) & (target_dates <= train_end)
    val_period = (target_dates >= val_start) & (target_dates <= val_end)
    train_ends = ends[train_period & keep]
    if not len(train_ends):
        raise ValueError("No eligible training sequences")

    # A difference array marks the union of dates covered by retained training sequences.
    changes = np.zeros(len(dates) + 1, dtype=int)
    np.add.at(changes, train_ends - lookback + 1, 1)
    np.add.at(changes, train_ends + 1, -1)
    fit_mask = changes[:-1].cumsum() > 0
    fit_dates = dates[fit_mask]
    if not ((fit_dates >= train_start) & (fit_dates < train_end)).all():
        raise ValueError("Scaler fit dates must be training input dates")
    scaler = SCALERS[config.scaler]()
    scaler.fit(transformed.to_numpy()[fit_mask])

    raw_windows = sliding_window_view(raw.to_numpy(), lookback, axis=0).swapaxes(1, 2)[:-1]
    transformed_windows = sliding_window_view(transformed.to_numpy(), lookback, axis=0).swapaxes(1, 2)[:-1]

    def split(period):
        retained = period & keep
        cut = ends[retained]
        X_raw = raw_windows[retained]
        X_transformed = transformed_windows[retained]
        y = observed[cut + 1]
        X_scaled = (
            scaler.transform(X_transformed.reshape(-1, len(names))).reshape(X_transformed.shape)
            if len(cut) else X_transformed.copy()
        )
        if X_raw.shape != (len(y), lookback, len(names)) or not all(
            np.isfinite(values).all() for values in (X_raw, X_transformed, X_scaled, y, observed[cut])
        ):
            raise ValueError("Sequence shape or finite-value check failed")
        output_dates = target_dates[retained]
        end_dates = dates[cut]
        if not output_dates.is_monotonic_increasing or not ((output_dates - end_dates).days == 1).all():
            raise ValueError("Expected increasing target dates one day after the input cutoff")

        calendar = int(period.sum())
        valid_targets = int((period & observed_target).sum())
        no_persistence = int((period & observed_target & complete_input).sum())
        missing_input = valid_targets - no_persistence
        first_input = ends[period][0] - lookback + 1 if calendar else 0
        last_input = ends[period][-1] + 1 if calendar else 0
        filled = (original.isna() & raw.notna()).iloc[first_input:last_input]
        coverage = {
            "calendar_candidates": calendar,
            "observed_targets": valid_targets,
            "complete_input_windows": int((period & complete_input).sum()),
            "samples_without_persistence": no_persistence,
            "final_samples": len(y),
            "retention_pct": 100 * len(y) / calendar if calendar else 0.0,
            "excluded_missing_target": calendar - valid_targets,
            "excluded_missing_input_after_target": missing_input,
            "excluded_by_persistence": no_persistence - len(y),
            "filled_input_cells": int(filled.to_numpy().sum()),
        }
        return SequenceData(X_raw, X_transformed, X_scaled, y, output_dates, end_dates,
                            names, observed[cut], evening[cut], coverage)

    train, validation = split(train_period), split(val_period)
    if len(train.target_dates.intersection(validation.target_dates)):
        raise ValueError("Train and Validation targets overlap")
    # Reuse the scaler fitted above on retained training input dates only.
    test = split((target_dates >= test_start) & (target_dates <= test_end)) if test_period is not None else None
    return TrainingDataset(train, validation, scaler, fit_dates, test=test)


def main():
    config = DataConfig()
    data = build_training_dataset(load_daily_data(config.train_start, config.validation_end), config)
    for name, split in (("Train", data.train), ("Validation", data.validation)):
        print(f"{name}: X={split.X_scaled.shape}, y={split.y.shape}, coverage={split.coverage}")
    print(f"Scaler fit: {len(data.scaler_fit_dates)} unique training input dates")


if __name__ == "__main__":
    main()
