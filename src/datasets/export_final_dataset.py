"""Export the frozen C19 training package and store the 2024 holdout separately."""

from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from src.datasets.build_training_dataset import (
    DataConfig,
    INPUT_PATH,
    build_training_dataset,
    load_daily_data,
)
from src.eda.eda_train import FEATURE_GROUPS
from src.paths import DATA_DIR, PROJECT_ROOT, RESULTS_DIR


OUTPUT = DATA_DIR / "final"
PRELIMINARY = RESULTS_DIR / "experiments" / "data_config_search"
METRICS_SOURCE = PROJECT_ROOT / "src" / "evaluation" / "metrics.py"
ZIP_NAME = "PM25_Common_Training_Dataset_C19.zip"
TEAM_FILES = (
    "train.npz", "val.npz", "scaler.json", "dataset_config.json",
    "feature_names.json", "sample_coverage.csv", "metrics.py", "README.md",
)
CONFIG = DataConfig(feature_set="F2", lookback=3, forward_fill_limit=2, log_transform="LOG1", scaler="standard")
TEST_PERIOD = ("2024-01-01", "2024-12-31")
ADDITIONAL_PERIOD = ("2025-01-01", "2026-06-30")
FLOAT_KEYS = ("X_raw", "X_transformed", "X_scaled", "y", "persistence", "evening_persistence")


def arrays_for(split):
    return {
        **{key: getattr(split, key) for key in FLOAT_KEYS},
        "target_dates": split.target_dates.to_numpy(dtype="datetime64[D]"),
        "input_end_dates": split.input_end_dates.to_numpy(dtype="datetime64[D]"),
        "feature_names": np.asarray(split.feature_names, dtype=str),
    }


def check_arrays(expected, observed):
    if set(expected) != set(observed):
        raise ValueError("Unexpected NPZ array names")
    for key, original in expected.items():
        restored = observed[key]
        np.testing.assert_equal(restored.dtype, original.dtype, err_msg=key)
        np.testing.assert_array_equal(restored, original, err_msg=key)


def write_npz(path, arrays):
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as restored:
        check_arrays(arrays, restored)


def scaler_metadata(dataset):
    scaler = dataset.scaler
    days = dataset.scaler_fit_dates.strftime("%Y-%m-%d").tolist()
    return {
        "type": type(scaler).__name__,
        "feature_names": list(dataset.train.feature_names),
        "with_mean": scaler.with_mean,
        "with_std": scaler.with_std,
        "mean_": scaler.mean_.tolist(),
        "var_": scaler.var_.tolist(),
        "scale_": scaler.scale_.tolist(),
        "n_features_in_": int(scaler.n_features_in_),
        "n_samples_seen_": int(scaler.n_samples_seen_),
        "fit_date_count": len(days),
        "fit_start": days[0],
        "fit_end": days[-1],
        "fit_dates": days,
    }


def check_preliminary(train, validation, scaler):
    files = [
        PRELIMINARY / "recommended_dataset_config.json",
        PRELIMINARY / "sample_coverage.csv",
        PRELIMINARY / "predictions" / "C19_seed42.csv",
    ]
    if not all(path.is_file() for path in files):
        print("Historical artifact comparison unavailable. Frozen C19 settings and shape checks still apply.")
        return
    recommendation = json.loads(files[0].read_text(encoding="utf-8"))
    if recommendation["experiment_id"] != "C19" or recommendation["data_config"] != asdict(CONFIG):
        raise ValueError("Frozen C19 configuration differs from the preliminary run")
    np.testing.assert_equal(list(train.feature_names), recommendation["feature_names"])
    np.testing.assert_equal(list(train.X_raw.shape), recommendation["train_shape"])
    np.testing.assert_equal(list(validation.X_raw.shape), recommendation["validation_shape"])

    coverage = pd.read_csv(files[1])
    historical = coverage.loc[coverage["experiment_id"].eq("C19")].set_index("split")
    for name, split in (("train", train), ("validation", validation)):
        for key, value in split.coverage.items():
            np.testing.assert_allclose(value, historical.at[name, key], rtol=0, atol=1e-12, err_msg=f"{name}: {key}")
        np.testing.assert_equal(scaler["fit_date_count"], historical.at[name, "scaler_fit_date_count"])
        np.testing.assert_equal(scaler["fit_start"], historical.at[name, "scaler_fit_start"])
        np.testing.assert_equal(scaler["fit_end"], historical.at[name, "scaler_fit_end"])

    # Read the stored decimal strings without a second inference or rounding step.
    saved = pd.read_csv(files[2], dtype=str)
    validation_arrays = arrays_for(validation)
    for key, column in (
        ("target_dates", "target_date"), ("input_end_dates", "input_end_date"),
        ("y", "actual_pm25"), ("persistence", "persistence"), ("evening_persistence", "evening_persistence"),
    ):
        actual = validation_arrays[key]
        np.testing.assert_array_equal(actual, saved[column].to_numpy(dtype=actual.dtype), err_msg=key)
    print("Historical C19 coverage, feature order, Validation dates and actual values match.")


def validate_dataset(baseline, expanded, splits):
    for before, after in ((baseline.train, expanded.train), (baseline.validation, expanded.validation)):
        check_arrays(arrays_for(before), arrays_for(after))
        if before.coverage != after.coverage:
            raise ValueError("Train/Validation coverage changed after extending to Test")
    before = scaler_metadata(baseline)
    after = scaler_metadata(expanded)
    if before != after or after["fit_date_count"] != 2792 or after["fit_end"] >= CONFIG.train_end:
        raise ValueError("Expected unchanged scaler statistics fitted on 2,792 training input dates")
    np.testing.assert_equal(expanded.train.X_raw.shape, (2736, 3, 21))
    np.testing.assert_equal(expanded.validation.X_raw.shape, (308, 3, 21))

    for name, split in splits.items():
        arrays = arrays_for(split)
        count = len(split.y)
        for key in FLOAT_KEYS:
            values = arrays[key]
            shape = (count, 3, 21) if key.startswith("X_") else (count,)
            if values.shape != shape or values.dtype != np.float64:
                raise ValueError(f"{name}: unexpected shape or precision for {key}")
            if np.isinf(values).any() or (key != "evening_persistence" and np.isnan(values).any()):
                raise ValueError(f"{name}: invalid values in {key}")
        if split.feature_names != expanded.train.feature_names:
            raise ValueError(f"{name}: feature order differs from Train")
        np.testing.assert_array_equal(arrays["target_dates"] - arrays["input_end_dates"], np.timedelta64(1, "D"))
        if not split.target_dates.is_unique or not split.target_dates.is_monotonic_increasing:
            raise ValueError(f"{name}: target dates must be unique and sorted")
        for scaled in (True, False):
            np.testing.assert_equal(split.flatten(scaled=scaled).shape, (count, 63))
    for first, second in combinations(splits.values(), 2):
        if len(first.target_dates.intersection(second.target_dates)):
            raise ValueError("Target-date overlap across splits")
    if not expanded.test.target_dates.to_series().between(*TEST_PERIOD).all() or not len(expanded.test.y):
        raise ValueError("Expected eligible 2024 Test targets")
    return after


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def team_readme(names):
    feature_details = {name: details for group in FEATURE_GROUPS.values() for name, details in group.items()}
    feature_details.update({
        "wind_sin": ("16방위 중심각의 sin", "무차원"),
        "wind_cos": ("16방위 중심각의 cos", "무차원"),
    })
    rows = "\n".join(
        f"| {number} | `{name}` | {feature_details[name][0]} | {feature_details[name][1]} |"
        for number, name in enumerate(names, start=1)
    )
    return f"""# PM2.5 공통 학습 데이터셋 C19

당일 관측이 모두 확보된 뒤 최근 3일의 관측으로 다음 날 실제 일평균 PM2.5 농도 하나를 예측합니다. 목표값 단위는 µg/m³이며 로그 변환과 스케일링을 적용하지 않습니다.

## 분할과 배열 규격

| 파일 | 목표 날짜 기준 기간 | 시퀀스 | 목표값 |
|---|---|---|---|
| `train.npz` | 2015-01-01~2022-12-31 | `(2736, 3, 21)` | `(2736,)` |
| `val.npz` | 2023-01-01~2023-12-31 | `(308, 3, 21)` | `(308,)` |

시퀀스 축은 샘플, 과거부터 현재까지의 3일, 고정 순서의 21개 특성입니다. `X_raw`는 결측 처리 후 값이고, `X_transformed`는 PM10에만 `log1p`를 적용한 값이며, `X_scaled`는 그 값을 StandardScaler로 변환한 결과입니다. 세 입력 배열과 `y`는 float64입니다.

`target_dates`와 `input_end_dates`는 `datetime64[D]`이며 정확히 하루 차이입니다. `feature_names`는 Unicode 문자열 배열입니다. `persistence`는 입력 종료일의 실제 일평균 PM2.5, `evening_persistence`는 같은 날 실제 저녁 PM2.5입니다. 저녁 기준값에서 NaN을 허용하며 보조 비교는 양쪽 기준값이 모두 있는 날짜에서 수행합니다.

2023년 예측은 rolling one-step 방식입니다. 목표일 이전에 확보된 실제 관측을 사용할 수 있으므로 1월 1일 예측은 2022년 관측을 사용합니다. Test는 별도 보관하며 학습과 하이퍼파라미터 선택에 사용하지 않습니다.

## 특성 순서와 단위

단위는 `X_raw`의 관측값 기준입니다. PM10의 로그 입력과 스케일링 입력을 사용할 때는 제공된 배열을 그대로 사용합니다.

| 순서 | 특성 | 의미 | 단위 |
|---:|---|---|---|
{rows}

풍향은 북쪽 0°부터 22.5° 간격의 16방위 중심각으로 매핑한 뒤 sin/cos로 변환합니다. 예를 들어 코드 360은 북풍 0°, 코드 20은 북북동 22.5°입니다. 정온 코드 0과 풍향 결측은 두 성분을 결측으로 처리합니다. 저녁 PM2.5는 관측일의 시간 코드 19~24를 이용한 평균입니다.

FF2는 각 변수의 마지막 실제 관측값을 최대 이틀 동안만 사용합니다. 강수량의 남은 결측과 목표 PM2.5는 보완하지 않습니다. 결측 입력이 남거나, 실제 목표 PM2.5 또는 입력 종료일의 실제 PM2.5가 없으면 샘플에서 제외합니다. 변수별 보완으로 일내 요약 특성의 관측 시점이 서로 달라질 수 있습니다. StandardScaler는 유지된 Train 시퀀스의 고유 입력 날짜 2,792개에만 적합했습니다.

## 모델별 NPZ 사용법

아래 예제는 ZIP을 푼 디렉터리에서 실행합니다. 모든 모델은 같은 순서의 `y`와 `target_dates`를 사용합니다.

```python
import numpy as np

with np.load("train.npz", allow_pickle=False) as data:
    train = dict(data)
with np.load("val.npz", allow_pickle=False) as data:
    val = dict(data)

for split in (train, val):
    y = split["y"]
    dates = split["target_dates"]
    persistence_predictions = split["persistence"]
    linear_regression_inputs = split["X_scaled"].reshape(len(y), 63)
    random_forest_inputs = split["X_transformed"].reshape(len(y), 63)
```

PyTorch 입력과 학습 목표를 만들 때 float32로 변환합니다. 평가용 실제 목표는 NPZ의 float64 값을 사용합니다.

```python
import torch

for split in (train, val):
    y_tensor = torch.from_numpy(split["y"].astype(np.float32))
    sequence = split["X_scaled"].astype(np.float32)
    mlp_inputs = torch.from_numpy(sequence.reshape(len(y_tensor), 63))
    rnn_lstm_inputs = torch.from_numpy(sequence)  # (N, 3, 21)
```

Persistence는 학습 없이 `persistence`를 사용합니다. Linear Regression, Random Forest와 MLP는 Flatten 입력을 받습니다. Simple RNN과 LSTM은 `(N, 3, 21)`을 유지합니다. 모든 학습 모델의 예측값은 다음 날 PM2.5 농도 하나입니다.

## 평가와 최종 설정 선택

공통 `metrics.py`는 NumPy와 scikit-learn을 사용합니다. 기본 시드는 42입니다. 하이퍼파라미터는 Validation MAE로 선택하고 RMSE와 R²도 함께 보고합니다. 최종 Test 결과는 설정을 확정한 뒤 평가에만 사용합니다.

```python
from metrics import regression_metrics

def evaluate_validation(val, model_output):
    raw_predictions = np.asarray(model_output, dtype=np.float64).reshape(-1)
    clipped_predictions = np.maximum(raw_predictions, 0.0)
    scores = regression_metrics(val["y"], clipped_predictions)
    return scores, raw_predictions, int((raw_predictions < 0).sum())
```

예측 제출 시 `target_dates` 순서를 유지하고 0 하한 적용 전 예측값도 보존합니다. 예비 실험 E7의 300개 공통 날짜에서 C14(F3)의 종합 점수는 0.75374로 1위였습니다. C19(F2)의 점수는 0.75957로 0.77% 차이였고 두 구성의 평가 가능 날짜 수는 같았습니다. 1% 이내에서 더 단순한 입력을 우선하는 운영 정책에 따라 21개 특성의 C19를 채택했습니다. 이 기준은 통계적 유의성 판단 기준과 별개입니다.

2023년 1월과 2월에 실제 PM2.5가 관측된 날은 각각 8일과 6일뿐이었습니다. E7의 공통 날짜 중 겨울은 33일이었고 2월은 포함되지 않았으므로 Validation 결과를 겨울 전체의 성능으로 일반화하기 어렵습니다.
"""


def publish(splits, scaler):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".c19-", dir=OUTPUT) as directory:
        staging = Path(directory)
        team, heldout = staging / "team_dataset", staging / "heldout"
        team.mkdir()
        heldout.mkdir()
        for name, split in splits.items():
            path = heldout / "test.npz" if name == "test" else team / f"{name}.npz"
            write_npz(path, arrays_for(split))

        names = list(splits["train"].feature_names)
        write_json(team / "scaler.json", scaler)
        write_json(team / "feature_names.json", names)
        write_json(team / "dataset_config.json", {
            "configuration": "C19", "input_path": INPUT_PATH.relative_to(PROJECT_ROOT).as_posix(),
            **asdict(CONFIG), "forecast_horizon": 1, "log1p_features": ["PM10"],
            "test_start": TEST_PERIOD[0], "test_end": TEST_PERIOD[1],
            "additional_evaluation_start": ADDITIONAL_PERIOD[0], "additional_evaluation_end": ADDITIONAL_PERIOD[1],
            "feature_count": 21, "flattened_dimension": 63, "target": "next_day_observed_daily_pm25",
            "target_transform": "none", "target_unit": "µg/m³", "split_by": "target_date",
            "evaluation_protocol": "rolling_one_step", "random_seed": 42,
            "primary_metric": "MAE", "secondary_metrics": ["RMSE", "R2"], "prediction_lower_bound": 0,
        })
        pd.DataFrame([{"split": name, **splits[name].coverage} for name in ("train", "val")]).to_csv(
            team / "sample_coverage.csv", index=False, encoding="utf-8-sig",
        )
        shutil.copyfile(METRICS_SOURCE, team / "metrics.py")
        (team / "README.md").write_text(team_readme(names), encoding="utf-8")

        test = splits["test"]
        write_json(heldout / "test_metadata.json", {
            "configuration": "C19", "split": "test", "period_start": TEST_PERIOD[0], "period_end": TEST_PERIOD[1],
            "first_retained_target": str(test.target_dates[0].date()),
            "last_retained_target": str(test.target_dates[-1].date()),
            "input_shape": list(test.X_raw.shape), "target_shape": list(test.y.shape),
            "scaler_fit_date_count": scaler["fit_date_count"],
            "evening_persistence_missing": int(np.isnan(test.evening_persistence).sum()),
            "performance_evaluated": False, "coverage": test.coverage,
        })

        archive = staging / ZIP_NAME
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
            for name in TEAM_FILES:
                zipped.write(team / name, arcname=name)
        with ZipFile(archive) as zipped:
            if tuple(zipped.namelist()) != TEAM_FILES or zipped.testzip() is not None:
                raise ValueError("Unexpected or damaged sharing ZIP contents")
            for name in TEAM_FILES:
                if zipped.read(name) != (team / name).read_bytes():
                    raise ValueError(f"ZIP member differs from verified export: {name}")
        for source in (team, heldout):
            destination = OUTPUT / source.name
            destination.mkdir(exist_ok=True)
            for path in source.iterdir():
                path.replace(destination / path.name)
        archive.replace(OUTPUT / ZIP_NAME)


def main():
    frame = load_daily_data(CONFIG.train_start, TEST_PERIOD[1])
    baseline = build_training_dataset(frame, CONFIG)
    expanded = build_training_dataset(frame, CONFIG, test_period=TEST_PERIOD)
    splits = {"train": expanded.train, "val": expanded.validation, "test": expanded.test}
    scaler = validate_dataset(baseline, expanded, splits)
    check_preliminary(expanded.train, expanded.validation, scaler)
    publish(splits, scaler)
    for name, split in splits.items():
        print(f"{name}: {split.X_raw.shape}; {split.coverage}")
    print(f"Scaler: {scaler['fit_date_count']} dates ({scaler['fit_start']} through {scaler['fit_end']})")
    print(f"Sharing ZIP: {OUTPUT / ZIP_NAME}")
    print(f"Holdout: {OUTPUT / 'heldout' / 'test.npz'}")


if __name__ == "__main__":
    main()
