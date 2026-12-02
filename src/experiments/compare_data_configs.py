"""Run the sequential data configuration comparisons on 2023 Validation."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.datasets.build_training_dataset import (
    DataConfig,
    TrainingDataset,
    build_training_dataset,
    load_daily_data,
    prepare_inputs,
)
from src.eda.analyze_features import encode_features
from src.eda.analyze_temporal import lookback_coverage
from src.evaluation.metrics import regression_metrics
from src.paths import PROJECT_ROOT, RESULTS_DIR


SETTINGS = PROJECT_ROOT / "configs" / "data_config_search.json"
OUTPUT = RESULTS_DIR / "experiments" / "data_config_search"
EDA_COVERAGE = RESULTS_DIR / "eda" / "temporal" / "lookback_sample_coverage.csv"
MODELS = ("Persistence", "Linear Regression", "Random Forest")
INITIAL_SEED = 42


@dataclass
class ModelResult:
    raw: np.ndarray
    parameters: dict
    fit_seconds: float = 0.0
    prediction_seconds: float = 0.0
    rank: int | None = None
    reused_from: str = ""

    @property
    def predictions(self):
        return np.maximum(self.raw, 0)


@dataclass
class Trial:
    id: str
    config: DataConfig
    data: TrainingDataset
    models: dict[str, ModelResult]


def verify_dataset(frame, initial):
    """Gate model fitting on the historical counts and boundary checks."""
    train = frame.loc[initial.train_start:initial.train_end]
    encoded = encode_features(train)
    target = train["PM25"].shift(-1).rename("target_pm25")
    keys = ["feature_set", "lookback_days", "forward_fill_limit_days"]
    columns = [*keys, "features", "feature_count", "final_samples"]
    expected = lookback_coverage(encoded, target, train["PM25"])[columns].sort_values(keys).reset_index(drop=True)
    if EDA_COVERAGE.is_file():
        saved = pd.read_csv(EDA_COVERAGE)[columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, saved, check_dtype=False)
    for row in expected.itertuples(index=False):
        config = replace(initial, feature_set=row.feature_set, lookback=row.lookback_days,
                         forward_fill_limit=row.forward_fill_limit_days)
        data = build_training_dataset(frame, config)
        assert data.train.X_raw.shape == (row.final_samples, row.lookback_days, row.feature_count)
        assert data.train.feature_names == tuple(row.features.split("|"))
        if row.forward_fill_limit_days == 2:
            assert row.final_samples == {1: 2768, 3: 2736, 7: 2675, 14: 2574}[row.lookback_days]

    sample = pd.DataFrame({"PM25": [9.0, np.nan, 8, np.nan, np.nan, 7, np.nan, np.nan, np.nan],
                           "precipitation": [0.0] + [np.nan] * 8})
    for limit, expected_pm25 in (
        (0, [9, np.nan, 8, np.nan, np.nan, 7, np.nan, np.nan, np.nan]),
        (1, [9, 9, 8, 8, np.nan, 7, 7, np.nan, np.nan]),
        (2, [9, 9, 8, 8, 8, 7, 7, 7, np.nan]),
    ):
        filled = prepare_inputs(sample, limit)
        np.testing.assert_array_equal(filled["PM25"], expected_pm25)
        pd.testing.assert_series_equal(filled["precipitation"], sample["precipitation"])

    cutoff = pd.Timestamp(initial.validation_start)
    original = build_training_dataset(frame, initial)
    changed = frame.copy()
    changed.loc[cutoff + pd.Timedelta(days=1):, ["PM25", "PM10"]] = 999
    updated = build_training_dataset(changed, initial)
    for first, second in ((original.train, updated.train), (original.validation, updated.validation)):
        common = first.target_dates.intersection(second.target_dates)
        common = common[common <= cutoff + pd.Timedelta(days=1)]
        np.testing.assert_array_equal(first.X_raw[first.target_dates.get_indexer(common)],
                                      second.X_raw[second.target_dates.get_indexer(common)])
        np.testing.assert_array_equal(first.X_scaled[first.target_dates.get_indexer(common)],
                                      second.X_scaled[second.target_dates.get_indexer(common)])
    pd.testing.assert_index_equal(original.scaler_fit_dates, updated.scaler_fit_dates)
    assert cutoff in original.validation.target_dates
    first_val = original.validation.target_dates.get_loc(cutoff)
    assert original.validation.input_end_dates[first_val] == cutoff - pd.Timedelta(days=1)
    train_date = original.validation.input_end_dates[first_val] - pd.Timedelta(days=initial.lookback - 1)
    raw_train_row = encode_features(frame.loc[train_date:train_date])
    np.testing.assert_allclose(original.validation.X_raw[first_val, 0],
                               raw_train_row[list(original.validation.feature_names)].iloc[0])

    for split in (original.train, original.validation):
        np.testing.assert_array_equal(split.y, frame.loc[split.target_dates, "PM25"])
        np.testing.assert_array_equal(split.persistence, frame.loc[split.input_end_dates, "PM25"])
        assert split.target_dates.isin(frame.index[frame["PM25"].isna()]).sum() == 0
    fit_dates = pd.DatetimeIndex(sorted({
        end - pd.Timedelta(days=offset)
        for end in original.train.input_end_dates for offset in range(initial.lookback)
    }))
    np.testing.assert_array_equal(original.scaler_fit_dates, fit_dates)
    transformed_rows = {}
    for end, sequence in zip(original.train.input_end_dates, original.train.X_transformed):
        for offset, values in enumerate(sequence[::-1]):
            transformed_rows[end - pd.Timedelta(days=offset)] = values
    unique_train_values = np.stack([transformed_rows[date] for date in fit_dates])
    np.testing.assert_allclose(original.scaler.mean_, unique_train_values.mean(axis=0))
    np.testing.assert_allclose(original.scaler.var_, unique_train_values.var(axis=0))
    rebuilt = build_training_dataset(frame, replace(initial, train_start="2017-01-01"))
    assert rebuilt.train.input_end_dates.min() - pd.Timedelta(days=initial.lookback - 1) >= pd.Timestamp("2017-01-01")
    assert rebuilt.scaler_fit_dates.min() >= pd.Timestamp("2017-01-01")
    print("Dataset verification passed: EDA 60/60, causal fill, target boundary and train-only scaler.", flush=True)


def fit_model(model, train, validation, y, *, rank=False):
    started = perf_counter()
    model.fit(train, y)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    raw = model.predict(validation)
    return ModelResult(raw, model.get_params(), fit_seconds, perf_counter() - started,
                       int(model.rank_) if rank else None)


def clipped_score(mae_lr, mae_rf, mae_persistence):
    if mae_persistence <= 0:
        raise ValueError("Selection score requires positive Persistence MAE")
    return 0.5 * (mae_lr + mae_rf) / mae_persistence


def split_date_counts(dates):
    month = dates.month
    return {
        "winter_dates": int(month.isin([12, 1, 2]).sum()),
        "spring_dates": int(month.isin([3, 4, 5]).sum()),
        "summer_dates": int(month.isin([6, 7, 8]).sum()),
        "autumn_dates": int(month.isin([9, 10, 11]).sum()),
    }


def save_csv(frame, name, output):
    frame.to_csv(output / name, index=False, encoding="utf-8-sig")


class Search:
    def __init__(self, frame, settings, output):
        self.frame = frame
        self.settings = settings
        self.output = output
        self.trials = {}
        self.forests = {}
        self.common_metrics = []
        self.all_metrics = []
        self.coverage = []
        self.manifest = []
        self.decisions = []
        self.seed_scores = []

    def get_trial(self, config):
        if config in self.trials:
            return self.trials[config]
        trial_id = f"C{len(self.trials) + 1:02d}"
        print(f"[{trial_id}] {config}", flush=True)
        data = build_training_dataset(self.frame, config)
        if len(data.validation.y) < 2:
            raise ValueError(f"{trial_id} has too few valid Validation dates")
        trial = Trial(trial_id, config, data, {
            "Persistence": ModelResult(data.validation.persistence, {"formula": "observed_PM25_at_input_end"}),
        })
        trial.models["Linear Regression"] = fit_model(
            LinearRegression(fit_intercept=True),
            data.train.flatten(scaled=True), data.validation.flatten(scaled=True), data.train.y, rank=True,
        )
        trial.models["Random Forest"] = self.get_forest(trial, INITIAL_SEED)
        self.trials[config] = trial
        for split_name, split in (("train", data.train), ("validation", data.validation)):
            self.coverage.append({
                "experiment_id": trial_id, **asdict(config), "split": split_name,
                "lookback_dimension": split.X_raw.shape[1], "feature_dimension": len(split.feature_names),
                "feature_names": "|".join(split.feature_names),
                "scaler_fit_date_count": len(data.scaler_fit_dates),
                "scaler_fit_start": data.scaler_fit_dates[0].date(),
                "scaler_fit_end": data.scaler_fit_dates[-1].date(),
                **split.coverage,
            })
        self.save_predictions(trial, INITIAL_SEED, trial.models)
        return trial

    def get_forest(self, trial, seed):
        key = (replace(trial.config, scaler="standard"), seed)
        data = trial.data
        if key in self.forests:
            original_trial, result = self.forests[key]
            for a, b in ((original_trial.data.train, data.train),
                         (original_trial.data.validation, data.validation)):
                np.testing.assert_array_equal(a.X_transformed, b.X_transformed)
                np.testing.assert_array_equal(a.y, b.y)
                pd.testing.assert_index_equal(a.target_dates, b.target_dates)
            print(f"[{trial.id}] reusing forest predictions from {original_trial.id}, seed {seed}", flush=True)
            return replace(result, fit_seconds=0, prediction_seconds=0, reused_from=original_trial.id)
        print(f"[{trial.id}] fitting Random Forest, seed {seed}, "
              f"train shape {data.train.flatten(scaled=False).shape}", flush=True)
        model = RandomForestRegressor(**{**self.settings["random_forest"], "random_state": seed})
        result = fit_model(model, data.train.flatten(scaled=False),
                           data.validation.flatten(scaled=False), data.train.y)
        self.forests[key] = (trial, result)
        print(f"[{trial.id}] Random Forest fit in {result.fit_seconds:.1f}s", flush=True)
        return result

    def save_predictions(self, trial, seed, models):
        split = trial.data.validation
        frame = pd.DataFrame({
            "target_date": split.target_dates, "input_end_date": split.input_end_dates,
            "actual_pm25": split.y, "persistence": split.persistence,
            "evening_persistence": split.evening_persistence,
        })
        for name, column in (("Linear Regression", "lr"), ("Random Forest", "rf")):
            frame[f"{column}_raw"] = models[name].raw
            frame[column] = models[name].predictions
        save_csv(frame, f"{trial.id}_seed{seed}.csv", self.output / "predictions")

    def collect_metrics(self, stage, trial, seed, models, dates, scope):
        validation = trial.data.validation
        indices = validation.target_dates.get_indexer(dates)
        if (indices < 0).any():
            raise ValueError("Evaluation date missing from trial")
        actual = validation.y[indices]
        date_labels = "|".join(dates.strftime("%Y-%m-%d"))
        metrics = []
        for name in MODELS:
            result = models[name]
            raw = result.raw[indices]
            clipped = result.predictions[indices]
            raw_metrics = {f"raw_{key}": value for key, value in regression_metrics(actual, raw).items()}
            metrics.append({
                "stage": stage, "experiment_id": trial.id, "scope": scope, "model": name,
                "seed": seed if name == "Random Forest" else None,
                "trial_seed": seed, "evaluation_samples": len(dates),
                "evaluation_retention_pct": 100 * len(dates) / validation.coverage["calendar_candidates"],
                "evaluation_dates": date_labels, **split_date_counts(dates),
                "negative_predictions": int((raw < 0).sum()), **regression_metrics(actual, clipped),
                **raw_metrics,
            })
        score = clipped_score(metrics[1]["MAE"], metrics[2]["MAE"], metrics[0]["MAE"])
        for row in metrics:
            row["selection_score"] = score
        destination = self.common_metrics if scope == "common_dates" else self.all_metrics
        destination.extend(metrics)
        return metrics

    def record_manifest(self, stage, trial, seed, models, selection, dates):
        train, validation = trial.data.train, trial.data.validation
        for name in MODELS:
            result = models[name]
            reused_trial = selection["reused_trial"] and (stage != "E7-seeds" or name != "Random Forest")
            cached_from = result.reused_from or (trial.id if reused_trial else "")
            self.manifest.append({
                "stage": stage, "experiment_id": trial.id, **asdict(trial.config),
                "model": name, "seed": seed if name == "Random Forest" else None, "trial_seed": seed,
                "hyperparameters": json.dumps(result.parameters, sort_keys=True),
                "model_input": {"Persistence": "observed_PM25_at_input_end",
                                "Linear Regression": "flattened_scaled",
                                "Random Forest": "flattened_transformed"}[name],
                "train_samples_available": len(train.y),
                "fit_samples": len(train.y) if name != "Persistence" else 0,
                "validation_samples": len(validation.y),
                "common_evaluation_samples": len(dates),
                "sequence_dimensions": f"{train.X_raw.shape[1]}x{train.X_raw.shape[2]}",
                "design_width": int(np.prod(train.X_raw.shape[1:])) if name != "Persistence" else None,
                "lr_design_rank": result.rank,
                "fit_seconds": 0.0 if cached_from else result.fit_seconds,
                "prediction_seconds": 0.0 if cached_from else result.prediction_seconds,
                "cached_from": cached_from,
                "selected": selection["selected"], "decision_reason": selection["decision_reason"],
            })

    def run_stage(self, stage, candidates, incumbent, origins=None):
        print(f"\n[{stage}] {len(candidates)} candidates", flush=True)
        previous = set(self.trials)
        trials = [self.get_trial(config) for config in candidates]
        dates = trials[0].data.validation.target_dates
        for trial in trials[1:]:
            dates = dates.intersection(trial.data.validation.target_dates)
        print(f"[{stage}] {len(dates)} common Validation targets", flush=True)
        rows = []
        for trial in trials:
            validation = trial.data.validation
            overall = self.collect_metrics(stage, trial, INITIAL_SEED, trial.models,
                                           validation.target_dates, "all_dates")
            common = self.collect_metrics(stage, trial, INITIAL_SEED, trial.models, dates, "common_dates")
            rows.append({
                "stage": stage, "experiment_id": trial.id, **asdict(trial.config),
                "origin": origins[trial.config] if origins else stage,
                "reused_trial": trial.config in previous,
                "train_samples": len(trial.data.train.y), "validation_samples": len(validation.y),
                "validation_retention_pct": validation.coverage["retention_pct"],
                "common_samples": len(dates), **split_date_counts(dates),
                "persistence_mae": common[0]["MAE"], "lr_mae": common[1]["MAE"], "rf_mae": common[2]["MAE"],
                "all_persistence_mae": overall[0]["MAE"], "all_lr_mae": overall[1]["MAE"],
                "all_rf_mae": overall[2]["MAE"], "selection_score": common[1]["selection_score"],
                "flattened_width": int(np.prod(trial.data.train.X_raw.shape[1:])),
            })
        order = sorted(range(len(rows)), key=lambda index: (rows[index]["selection_score"], trials[index].id))
        index, reason = self.choose(stage, rows, trials, order)
        reference = rows[candidates.index(incumbent)]
        for position, row in enumerate(rows):
            lr_delta, rf_delta = (row[f"{model}_mae"] - reference[f"{model}_mae"] for model in ("lr", "rf"))
            improved = [name for name, delta in (("LR", lr_delta), ("RF", rf_delta)) if delta < -1e-8]
            score_gap = 100 * (row["selection_score"] / rows[order[0]]["selection_score"] - 1)
            if index == position:
                decision = reason
            elif position == order[0]:
                decision = f"Lowest score overridden by {trials[index].id}: {reason}"
            elif stage == "E7" and score_gap <= 100 * self.settings["relative_tie"]:
                decision = f"Within 1% (+{score_gap:.3f}%) but lower retention or complexity priority"
            else:
                decision = f"Common-date selection score +{score_gap:.3f}% vs. the score leader"
            row.update({
                "score_rank": order.index(position) + 1,
                "score_gap_pct": score_gap,
                "improvement_vs_incumbent": "+".join(improved) or "none",
                "one_model_only_improvement": len(improved) == 1,
                "selected": index == position,
                "decision_reason": decision,
            })
            self.record_manifest(stage, trials[position], INITIAL_SEED, trials[position].models, row, dates)
        self.decisions.extend(rows)
        self.flush_tables()
        print(f"[{stage}] selected {trials[index].id}: {reason}. Score {rows[index]['selection_score']:.5f}", flush=True)
        alternate = next((trials[i].config for i in order if i != index), None)
        return trials[index].config, alternate, dates, rows

    def choose(self, stage, rows, trials, order):
        best = order[0]
        if stage == "E2":
            short = {trial.config.lookback: i for i, trial in enumerate(trials) if trial.config.lookback in (1, 3)}
            if len(short) == 2 and best in short.values():
                scores = [rows[short[length]]["selection_score"] for length in (1, 3)]
                if max(scores) <= min(scores) * (1 + self.settings["relative_tie"]):
                    return short[3], "One and three days within 1%; prefer three days for sequence comparison"
        if stage == "E6":
            standard = next(i for i, trial in enumerate(trials) if trial.config.scaler == "standard")
            robust = next(i for i, trial in enumerate(trials) if trial.config.scaler == "robust")
            rf_std, rf_robust = (trials[i].models["Random Forest"].raw for i in (standard, robust))
            np.testing.assert_array_equal(rf_std, rf_robust)
            atol = self.settings["e6_equivalence_atol"]
            if abs(rows[standard]["lr_mae"] - rows[robust]["lr_mae"]) <= atol:
                return standard, "Equivalent LR MAE within tolerance and identical RF inputs/predictions; keep StandardScaler"
        if stage == "E7":
            near = [i for i in order if rows[i]["selection_score"] <=
                    rows[best]["selection_score"] * (1 + self.settings["relative_tie"])]
            if len(near) > 1:
                chosen = min(near, key=lambda i: (
                    -rows[i]["validation_samples"], rows[i]["flattened_width"],
                    trials[i].config.scaler != "standard", rows[i]["selection_score"],
                ))
                return chosen, "Within 1% of best score; prioritize Validation retention, smaller input and StandardScaler"
        return best, "Lowest selection score on common Validation dates"

    def run_seeds(self, candidates, dates, main_rows):
        decisions = {row["experiment_id"]: row for row in main_rows}
        for config in candidates:
            trial = self.trials[config]
            for seed in self.settings["stability_seeds"]:
                if seed == INITIAL_SEED:
                    common = [row for row in self.common_metrics if row["stage"] == "E7"
                              and row["experiment_id"] == trial.id]
                else:
                    models = {**trial.models, "Random Forest": self.get_forest(trial, seed)}
                    self.save_predictions(trial, seed, models)
                    self.collect_metrics("E7-seeds", trial, seed, models, trial.data.validation.target_dates, "all_dates")
                    common = self.collect_metrics("E7-seeds", trial, seed, models, dates, "common_dates")
                    decision = {**decisions[trial.id], "reused_trial": True}
                    self.record_manifest("E7-seeds", trial, seed, models, decision, dates)
                rf = common[2]
                self.seed_scores.append({
                    "experiment_id": trial.id, "seed": seed, "common_samples": len(dates),
                    "rf_mae": rf["MAE"], "rf_rmse": rf["RMSE"], "rf_r2": rf["R2"],
                    "negative_predictions": rf["negative_predictions"],
                    "persistence_mae": common[0]["MAE"], "lr_mae": common[1]["MAE"],
                    "selection_score": rf["selection_score"],
                })
            self.flush_tables()

    def flush_tables(self):
        for name, entries in (
            ("experiment_manifest", self.manifest), ("sample_coverage", self.coverage),
            ("validation_metrics_all_dates", self.all_metrics), ("validation_metrics_common_dates", self.common_metrics),
            ("stage_selection_summary", self.decisions),
        ):
            save_csv(pd.DataFrame(entries), f"{name}.csv", self.output)
        if self.seed_scores:
            save_csv(pd.DataFrame(self.seed_scores), "final_candidate_seed_comparison.csv", self.output)


def final_candidates(initial, winners, alternates, final, settings):
    candidates = {initial: ["initial"]}
    for stage, config in winners.items():
        candidates.setdefault(config, []).append(f"{stage} winner")
    candidates.setdefault(final, []).append("sequential final")
    added = 0
    for stage in ("E2", "E3", "E1", "E4", "E5"):
        parameter = settings["stages"][stage]["parameter"]
        config = replace(final, **{parameter: getattr(alternates[stage], parameter)})
        if config not in candidates and added < settings["e7_additional_limit"]:
            candidates[config] = [f"sequential final with {stage} runner-up {parameter}"]
            added += 1
    return {config: " | ".join(labels) for config, labels in candidates.items()}


def plot_stages(rows, output):
    stages = pd.DataFrame(rows)
    score_fig, score_axes = plt.subplots(4, 2, figsize=(13, 14), layout="constrained")
    count_fig, count_axes = plt.subplots(4, 2, figsize=(13, 14), layout="constrained")
    for score_ax, count_ax, (stage, data) in zip(score_axes.flat, count_axes.flat, stages.groupby("stage", sort=False)):
        x = np.arange(len(data))
        labels = [f"{row.experiment_id}{'*' if row.selected else ''}" for row in data.itertuples()]
        for offset, column, label, color in (
            (-0.23, "persistence_mae", "Persistence", "#9da4ad"),
            (0, "lr_mae", "Linear Regression", "#277686"),
            (0.23, "rf_mae", "Random Forest", "#ae532e"),
        ):
            score_ax.bar(x + offset, data[column], width=0.22, color=color, label=label)
        score_ax.set(title=f"{stage} · {data['common_samples'].iat[0]} common dates",
                     ylabel="MAE (µg/m³)", xticks=x, xticklabels=labels)
        score_ax.grid(axis="y", alpha=0.2)
        score_ax.set_axisbelow(True)

        count_ax.bar(x, data["train_samples"], width=0.48, color="#c4d8dd", label="Train")
        validation_ax = count_ax.twinx()
        validation_ax.plot(x, data["validation_samples"], "o-", color="#277686", label="Validation available")
        validation_ax.plot(x, data["common_samples"], "--", color="#ae532e", label="Validation common")
        count_ax.set(title=stage, ylabel="Train samples", xticks=x, xticklabels=labels, ylim=(0, 3000))
        validation_ax.set(ylabel="Validation dates", ylim=(0, 375))
        count_ax.grid(axis="y", alpha=0.2)
        count_ax.set_axisbelow(True)
    score_axes.flat[-1].set_axis_off()
    count_axes.flat[-1].set_axis_off()
    score_axes.flat[-1].legend(*score_axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    count_axes.flat[-1].legend(handles=[
        Patch(facecolor="#c4d8dd", label="Train"),
        Line2D([], [], color="#277686", marker="o", label="Validation available"),
        Line2D([], [], color="#ae532e", linestyle="--", label="Validation common"),
    ], loc="center", frameon=False)
    for figure, title, name in (
        (score_fig, "Validation MAE on stage-specific common dates (* selected)", "stage_validation_mae.png"),
        (count_fig, "Training and Validation sample coverage (* selected)", "stage_sample_coverage.png"),
    ):
        figure.suptitle(title, fontsize=17, fontweight="bold")
        figure.savefig(output / name, dpi=220)
        plt.close(figure)


def publish_recommendation(search, recommended, alternate, dates, final_rows, settings):
    trial, runner = search.trials[recommended], search.trials[alternate]
    results = pd.DataFrame(final_rows).sort_values("score_rank")
    recommended_row = results.loc[results["experiment_id"].eq(trial.id)].iloc[0]
    save_csv(results, "final_candidate_comparison.csv", search.output)
    recommendation = {
        "status": "preliminary_validation_recommendation",
        "experiment_id": trial.id,
        "data_config": asdict(recommended),
        "runner_up_experiment_id": runner.id,
        "runner_up_data_config": asdict(alternate),
        "feature_names": list(trial.data.train.feature_names),
        "train_shape": list(trial.data.train.X_raw.shape),
        "validation_shape": list(trial.data.validation.X_raw.shape),
        "runner_up_train_shape": list(runner.data.train.X_raw.shape),
        "runner_up_validation_shape": list(runner.data.validation.X_raw.shape),
        "evaluation_protocol": "rolling one-step, split by target date",
        "common_validation_dates": len(dates),
        "primary_seed": INITIAL_SEED,
        "selection_relative_tolerance": settings["relative_tie"],
        "recommended_common_selection_score": recommended_row["selection_score"],
        "lowest_common_selection_score": results["selection_score"].iat[0],
        "validation_only": True,
    }
    (search.output / "recommended_dataset_config.json").write_text(
        json.dumps(recommendation, indent=2) + "\n", encoding="utf-8",
    )

    lines = [
        "# 학습 데이터 구성 예비 실험",
        "",
        "2023년 Validation에서 실제 이전 관측으로 다음 날을 예측하는 rolling one-step 방식이다. "
        "분할은 목표 날짜 기준이며, 단계별 점수는 해당 단계의 공통 목표 날짜에서 계산했다.",
        "",
        "점수는 LR과 RF의 MAE를 같은 날짜의 Persistence MAE로 나눈 값의 평균이다. "
        "학습 모델에는 0 하한을 적용했으며, 원 예측과 지표도 함께 저장했다.",
        "",
        "## 단계별 판단",
        "",
    ]
    rows = pd.DataFrame(search.decisions)
    for stage, stage_rows in rows.groupby("stage", sort=False):
        selected = stage_rows.loc[stage_rows["selected"]].iloc[0]
        parameter = settings["stages"].get(stage, {}).get("parameter", "origin")
        lines += [f"### {stage} · {selected['experiment_id']}", "",
                  f"공통 {selected['common_samples']}일, 점수 {selected['selection_score']:.6f}. "
                  f"{selected['decision_reason']}.", "",
                  "| 구성 | 비교 조건 | Train | Validation 전체 | LR MAE | RF MAE | 점수 | 판단 |",
                  "|---|---|---:|---:|---:|---:|---:|---|"]
        for row in stage_rows.itertuples():
            condition = str(getattr(row, parameter)).replace("|", "/")
            lines.append(f"| {row.experiment_id} | {condition} | {row.train_samples} | "
                         f"{row.validation_samples} | {row.lr_mae:.4f} | {row.rf_mae:.4f} | "
                         f"{row.selection_score:.6f} | {row.decision_reason} |")
        lines.append("")
    months = split_date_counts(dates)
    lines += [
        "## 추천과 제한",
        "",
        f"추천은 {trial.id}, 차선은 {runner.id}다. 추천의 최소 점수 대비 차이는 "
        f"{recommended_row['score_gap_pct']:.3f}%이며, Train/Validation 입력은 "
        f"{trial.data.train.X_raw.shape} / {trial.data.validation.X_raw.shape}이다.",
        "",
        f"E7 공통 날짜의 계절별 수는 겨울 {months['winter_dates']}일, 봄 {months['spring_dates']}일, "
        f"여름 {months['summer_dates']}일, 가을 {months['autumn_dates']}일이다.",
        "",
        "| 구성 | RF 시드 | 공통 날짜 | LR MAE | RF MAE | 점수 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in search.seed_scores:
        lines.append(f"| {row['experiment_id']} | {row['seed']} | {row['common_samples']} | "
                     f"{row['lr_mae']:.4f} | {row['rf_mae']:.4f} | {row['selection_score']:.6f} |")
    lines += [
        "",
        "1% 기준은 실험 운영 규칙이다. 시차별로 겹치는 윈도우를 사용하고 계절별 결측 분포가 다를 수 있다. "
        "변수별 Forward Fill은 일내 요약 변수들의 동시 관측 관계를 약화시킬 수 있다.",
        "",
        "순차 탐색은 일부 상호작용만 재검토했다. 2024년 이후 평가와 신경망 성능은 미검증이다. "
        "E6의 Random Forest는 스케일링 전 입력, 목표, 날짜가 동일함을 확인한 뒤 같은 예측을 재사용했다.",
        "",
    ]
    (search.output / "decision_log.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Check dataset construction without fitting models")
    args = parser.parse_args()
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    initial = DataConfig(**settings["initial"])
    if initial.train_end != "2022-12-31" or initial.validation_start != "2023-01-01" or initial.validation_end != "2023-12-31":
        raise ValueError("This experiment uses Train through 2022 and rolling Validation during 2023")
    frame = load_daily_data(initial.train_start, initial.validation_end)
    verify_dataset(frame, initial)
    if args.validate_only:
        return

    plt.switch_backend("Agg")
    (OUTPUT / "predictions").mkdir(parents=True, exist_ok=True)
    search = Search(frame, settings, OUTPUT)
    winners, alternates = {}, {}
    incumbent = initial
    for stage, definition in settings["stages"].items():
        parameter = definition["parameter"]
        candidates = [replace(incumbent, **{parameter: value}) for value in definition["values"]]
        incumbent, alternate, _, _ = search.run_stage(stage, candidates, incumbent)
        winners[stage], alternates[stage] = incumbent, alternate

    origins = final_candidates(initial, winners, alternates, incumbent, settings)
    recommended, alternate, dates, final_rows = search.run_stage("E7", list(origins), incumbent, origins)
    score_leader = next(row["experiment_id"] for row in final_rows if row["score_rank"] == 1)
    leader_config = next(config for config, trial in search.trials.items() if trial.id == score_leader)
    seed_candidates = list(dict.fromkeys((recommended, alternate, leader_config)))
    search.run_seeds(seed_candidates, dates, final_rows)
    publish_recommendation(search, recommended, alternate, dates, final_rows, settings)
    plot_stages(search.decisions, OUTPUT)
    print(f"Results in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
