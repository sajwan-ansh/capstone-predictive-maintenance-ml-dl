"""Build and independently reload fold-local IMS preprocessing artifacts."""
from pathlib import Path
from itertools import combinations
import json
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

from extract_ims import ROOT, OUT, RAW, RUNS, FEATURES, STAMP, save_json, save_table

EXP = ROOT / "experiments_IMS"
FIGURES = EXP / "figures"
WINDOW = 7
MAX_GAP_SECONDS = 15 * 60
CORRELATION_LIMIT = 0.995
SCALE_ATOL = 1e-12
SCALE_RTOL = 1e-10
KEY = ["experiment", "bearing", "timestamp"]
METADATA = ["experiment", "bearing", "timestamp", "rul_hours", "window_start",
            "span_minutes", "failure_type"]


def summarize_audit(audit):
    summaries, interval_frames = [], []
    for run, (archive, directory, channels, expected, endpoint, failures) in RUNS.items():
        records = audit[audit.experiment.eq(run)]
        timestamps = records.timestamp.dropna()
        chronological = timestamps.is_monotonic_increasing
        ordered = timestamps.sort_values()
        intervals = ordered.diff().dt.total_seconds().dropna()
        interval_frames.append(pd.DataFrame({
            "experiment": run, "timestamp": intervals.index.map(records.timestamp),
            "interval_seconds": intervals.to_numpy(),
        }))
        end = pd.to_datetime(endpoint, format=STAMP)
        summaries.append(dict(
            experiment=run, archive=archive, archive_bytes=(ROOT / "IMS" / archive).stat().st_size,
            directory=directory, total_files=len(records), extracted_bytes=int(records.bytes.sum()),
            smallest_file_bytes=int(records.bytes.min()), largest_file_bytes=int(records.bytes.max()),
            expected_channel_count=channels, valid_files=int(records.status.eq("valid").sum()),
            unreadable=int((~records.readable).sum()),
            corrupted_or_unreadable=int(records.status.eq("corrupt_or_unreadable").sum()),
            invalid_timestamps=int(records.timestamp.isna().sum()),
            inconsistent_dimensions=int(((records.rows.ne(20480) | records.min_columns.ne(channels)
                                          | records.max_columns.ne(channels)) & records.readable).sum()),
            nonfinite_feature_files=int(records.status.eq("nonfinite_features").sum()),
            missing_values=int(records.missing.sum()), infinite_values=int(records.infinite.sum()),
            exact_duplicate_files=int(records.duplicate_sha256.sum()),
            numeric_duplicate_files=int(records.duplicate_signal_sha256.sum()),
            duplicate_timestamp_files=int(records.duplicate_timestamp.sum()),
            constant_channels=int(records.constant_channels.sum()),
            zero_power_channels=int(records.zero_power_channels.sum()),
            chronological_in_filename_order=bool(chronological),
            first=ordered.iloc[0], observed_end=ordered.iloc[-1], documented_end=end,
            observed_hours=(ordered.iloc[-1] - ordered.iloc[0]).total_seconds() / 3600,
            documented_hours=(end - ordered.iloc[0]).total_seconds() / 3600,
            within_documented_range=int(ordered.le(end).sum()),
            after_documented_end=int(ordered.gt(end).sum()),
            documented_end_matches_filename=bool(ordered.eq(end).any()),
            median_interval_minutes=intervals.median() / 60,
            distinct_intervals=int(intervals.nunique()), min_interval_seconds=intervals.min(),
            max_interval_minutes=intervals.max() / 60, gaps_over_15_minutes=int(intervals.gt(900).sum()),
            documented_failed_bearings=len(failures),
        ))
    summary = pd.DataFrame(summaries)
    intervals = pd.concat(interval_frames, ignore_index=True)
    save_table(summary, OUT / "dataset_inspection.csv")
    save_table(intervals, OUT / "recording_intervals.csv")
    save_table(audit.groupby(["experiment", "status"], as_index=False).size(),
               OUT / "quality_status_counts.csv")
    save_table(intervals.groupby(["experiment", "interval_seconds"], as_index=False).size(),
               OUT / "interval_frequencies.csv")
    return summary, intervals


def build_bearings(audit, channels):
    eligible = audit.loc[audit.status.eq("valid") & ~audit.duplicate_timestamp].copy()
    seen = eligible.groupby("signal_sha256").experiment.transform("nunique")
    cross_run = seen.gt(1)
    eligible = eligible.loc[~cross_run].sort_values(["experiment", "timestamp"])
    eligible = eligible.drop_duplicates(["experiment", "signal_sha256"], keep="first")
    audit["eligible_for_bearing_features"] = audit.file.isin(eligible.file)
    save_table(audit, OUT / "quality_eligibility.csv")
    valid = channels[channels.file.isin(eligible.file)]
    expected_channels = {run: spec[2] for run, spec in RUNS.items()}
    counts = valid.groupby(["experiment", "file"]).channel.nunique()
    assert all(count == expected_channels[run] for (run, _), count in counts.items())
    grouped = valid.groupby([*KEY, "file"], as_index=False)
    bearings = grouped[FEATURES].mean()
    channel_lists = grouped.channel.agg(lambda channels: "|".join(map(str, sorted(channels))))
    bearings = bearings.merge(channel_lists.rename(columns={"channel": "source_channels"}),
                              on=[*KEY, "file"], validate="one_to_one")
    bearings = bearings.sort_values(KEY, ignore_index=True)
    endpoints = {run: pd.to_datetime(spec[4], format=STAMP) for run, spec in RUNS.items()}
    failure_types = {(run, number): failure for run, spec in RUNS.items()
                     for number, failure in spec[5].items()}
    bearings["documented_endpoint"] = bearings.experiment.map(endpoints)
    bearings["failure_type"] = [failure_types.get((run, number), "")
                                for run, number in zip(bearings.experiment, bearings.bearing)]
    bearings["within_documented_range"] = bearings.timestamp.le(bearings.documented_endpoint)
    bearings["target_eligible"] = bearings.within_documented_range & bearings.failure_type.ne("")
    targets = bearings[bearings.target_eligible].copy()
    targets["rul_hours"] = (targets.documented_endpoint - targets.timestamp).dt.total_seconds() / 3600
    assert targets.rul_hours.ge(0).all() and not targets.duplicated(KEY).any()
    assert targets.groupby(["experiment", "bearing"]).rul_hours.min().eq(0).all()
    save_table(bearings, OUT / "bearing_features.csv")
    save_table(targets, OUT / "rul_targets.csv")
    return bearings, targets


def eda(summary, intervals, bearings, targets):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": .22})
    by_run = summary.set_index("experiment")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    by_run[["documented_hours", "observed_hours"]].plot.bar(ax=axes[0], rot=0)
    axes[0].set(ylabel="Duration (hours)", xlabel="", title="Recording spans")
    axes[0].legend(["Documented", "Archived"], fontsize=8)
    interval_minutes = intervals.interval_seconds / 60
    positive_intervals = interval_minutes[interval_minutes.gt(0)]
    interval_bins = np.geomspace(positive_intervals.min() * .9, positive_intervals.max() * 1.1, 65)
    for run, rows in intervals.groupby("experiment"):
        axes[1].hist(rows.interval_seconds / 60, bins=interval_bins,
                     histtype="step", label=run.upper())
    axes[1].set(xscale="log", yscale="log", xlabel="Interval (minutes)",
                ylabel="Recordings", title="Recording cadence")
    axes[1].legend(fontsize=8)
    for (run, bearing), rows in targets.groupby(["experiment", "bearing"]):
        axes[2].hist(rows.rul_hours, bins=np.linspace(0, targets.rul_hours.max(), 37),
                     histtype="step", label=f"{run.upper()} B{bearing}")
    axes[2].set(xlabel="Endpoint RUL (hours)", ylabel="Recordings", title="Target distributions")
    axes[2].legend(fontsize=8)
    fig.savefig(FIGURES / "coverage_and_rul.png")
    plt.close(fig)

    stats = []
    for (run, number), rows in bearings.groupby(["experiment", "bearing"]):
        primary = rows[rows.within_documented_range]
        for feature in FEATURES:
            values = primary[feature]
            stats.append(dict(experiment=run, bearing=number, feature=feature, n=len(values),
                              mean=values.mean(), std=values.std(), minimum=values.min(),
                              q05=values.quantile(.05), median=values.median(),
                              q95=values.quantile(.95), maximum=values.max()))
    save_table(pd.DataFrame(stats), EXP / "feature_descriptive_statistics.csv")

    plotted = ["rms", "kurtosis", "spectral_centroid", "band_fraction_2000_4000"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    for (run, number), rows in targets.groupby(["experiment", "bearing"]):
        elapsed = (rows.timestamp - rows.timestamp.iloc[0]).dt.total_seconds() / 3600
        for ax, feature in zip(axes.flat, plotted):
            ax.plot(elapsed, rows[feature], lw=.8, alpha=.8, label=f"{run.upper()} B{number}")
            ax.set(xlabel="Hours since first recording", ylabel=feature.replace("_", " "))
    axes.flat[0].legend(fontsize=8)
    fig.savefig(FIGURES / "failure_trajectories.png")
    plt.close(fig)

    set3 = bearings[bearings.experiment.eq("set3") & bearings.bearing.eq(3)]
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
    for ax, feature in zip(axes, ["rms", "spectral_centroid"]):
        ax.plot(set3.timestamp, set3[feature], lw=.7)
        ax.axvline(set3.documented_endpoint.iloc[0], ls="--", color="tab:red", label="Readme cutoff")
        ax.set(ylabel=feature.replace("_", " "))
    axes[0].legend()
    axes[-1].tick_params(axis="x", labelrotation=15)
    fig.savefig(FIGURES / "set3_archive_extension.png")
    plt.close(fig)

    labels, samples = zip(*[(f"{run.upper()} B{number}", rows)
                            for (run, number), rows in targets.groupby(["experiment", "bearing"])])
    fig, axes = plt.subplots(6, 4, figsize=(14, 16), layout="constrained")
    for ax, feature in zip(axes.flat, FEATURES):
        ax.boxplot([rows[feature] for rows in samples], tick_labels=labels, showfliers=False)
        ax.set_title(feature.replace("_", " "), fontsize=9)
        ax.tick_params(axis="x", labelsize=6, rotation=20)
    for ax in list(axes.flat)[len(FEATURES):]:
        ax.set_visible(False)
    fig.savefig(FIGURES / "feature_distributions.png")
    plt.close(fig)

    correlations = targets[FEATURES].corr(method="spearman")
    correlations.to_csv(EXP / "feature_spearman_matrix.csv")
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    color = ax.imshow(correlations, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = [name.replace("_", " ") for name in FEATURES]
    ax.set_xticks(range(len(labels)), labels, rotation=80, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    fig.colorbar(color, ax=ax, label="Pooled Spearman correlation")
    fig.savefig(FIGURES / "feature_correlations.png")
    plt.close(fig)

    associations, changes = [], []
    for (run, number), rows in targets.groupby(["experiment", "bearing"]):
        n = max(1, len(rows) // 10)
        for feature in FEATURES:
            correlations = rows[[feature, "rul_hours"]].corr(method="spearman")
            associations.append(dict(experiment=run, bearing=number, feature=feature,
                                     spearman=correlations.loc[feature, "rul_hours"]))
            changes.append(dict(experiment=run, bearing=number, feature=feature,
                                first_decile_median=rows[feature].iloc[:n].median(),
                                last_decile_median=rows[feature].iloc[-n:].median()))
    association_table = pd.DataFrame(associations)
    save_table(association_table, EXP / "feature_rul_spearman.csv")
    save_table(pd.DataFrame(changes), EXP / "trajectory_decile_medians.csv")
    matrix = association_table.pivot(index="feature", columns=["experiment", "bearing"],
                                     values="spearman").reindex(FEATURES)
    fig, ax = plt.subplots(figsize=(7, 8), layout="constrained")
    color = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), [f"{run.upper()} B{b}" for run, b in matrix.columns])
    ax.set_yticks(range(len(matrix)), [name.replace("_", " ") for name in matrix.index], fontsize=8)
    fig.colorbar(color, ax=ax, label="Within-trajectory Spearman correlation with RUL")
    fig.savefig(FIGURES / "feature_rul_associations.png")
    plt.close(fig)


def history_indices(rows):
    date_seconds = rows.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")
    values = date_seconds[np.lib.stride_tricks.sliding_window_view(np.arange(len(rows)), WINDOW)]
    delta = np.diff(values, axis=1)
    eligible = (delta > 0).all(axis=1) & (delta <= MAX_GAP_SECONDS).all(axis=1)
    return np.lib.stride_tricks.sliding_window_view(np.arange(len(rows)), WINDOW)[eligible]


def histories(targets):
    data, metadata, times = [], [], []
    for (_, _), rows in targets.groupby(["experiment", "bearing"], sort=True):
        rows = rows.sort_values("timestamp")
        if len(rows) < WINDOW:
            continue
        idx = history_indices(rows)
        if not len(idx):
            continue
        timestamps = rows.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")[idx]
        meta = rows.iloc[idx[:, -1]].copy()
        meta["window_start"] = rows.timestamp.to_numpy()[idx[:, 0]]
        meta["span_minutes"] = (timestamps[:, -1] - timestamps[:, 0]) / 60
        data.append(rows[FEATURES].to_numpy()[idx])
        metadata.append(meta[METADATA])
        times.append(timestamps)
    return np.concatenate(data), pd.concat(metadata, ignore_index=True), np.concatenate(times)


def choose_features(rows):
    values = rows[FEATURES].to_numpy(dtype=np.float64)
    std = np.std(values, axis=0)
    mean = np.mean(values, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.corrcoef(values, rowvar=False)
    keep, rejected = [], {}
    for index, name in enumerate(FEATURES):
        if not np.isfinite(values[:, index]).all() or not np.isfinite(std[index]):
            rejected[name] = "nonfinite fitting values or scale"
        elif std[index] <= SCALE_ATOL + SCALE_RTOL * abs(mean[index]):
            rejected[name] = "constant or near-constant fitting scale"
        else:
            redundant = next((earlier for earlier in keep
                              if abs(correlation[index, earlier]) >= CORRELATION_LIMIT), None)
            if redundant is None:
                keep.append(index)
            else:
                rejected[name] = f"absolute fitting Pearson correlation >= {CORRELATION_LIMIT} with {FEATURES[redundant]}"
    return keep, rejected, mean[keep], std[keep]


def split_specs():
    plans = []
    for test in RUNS:
        training = [run for run in RUNS if run != test]
        plans.append(dict(name=f"test_{test}/outer_refit", fit=training, test=[test]))
        for validation in training:
            plans.append(dict(name=f"test_{test}/validate_{validation}",
                              fit=[run for run in training if run != validation],
                              validation=[validation], outer_test=[test]))
    return plans


def write_partitions(targets, x, meta, timestamps):
    base = OUT / "model_ready"
    reports, selections = [], []
    for spec in split_specs():
        dest = base / spec["name"]
        dest.mkdir(parents=True, exist_ok=True)
        fit_rows = targets[targets.experiment.isin(spec["fit"])]
        keep, rejected, means, scales = choose_features(fit_rows)
        names = [FEATURES[index] for index in keep]
        selections.extend(dict(partition=spec["name"], feature=name,
                               selected=name in names, reason=rejected.get(name, ""))
                          for name in FEATURES)
        save_json(dest / "preprocessing.json", dict(
            partition=spec, fit_rows=len(fit_rows), feature_names=names, removed=rejected,
            fit_key_sha256=fit_fingerprint(fit_rows), means=means.tolist(), scales=scales.tolist(),
            flatten_order="oldest-to-newest, feature order within timestep",
            flat_feature_names=[f"lag_{lag:02d}__{name}"
                                for lag in range(WINDOW - 1, -1, -1) for name in names],
        ))
        for role in ["fit", "validation", "test"]:
            if role not in spec:
                continue
            mask = meta.experiment.isin(spec[role]).to_numpy()
            sequential = ((x[mask][:, :, keep] - means) / scales).astype(np.float32)
            flat = sequential.reshape(len(sequential), -1)
            labels = meta.loc[mask, "rul_hours"].to_numpy(dtype=np.float64)
            partition_meta = meta.loc[mask].reset_index(drop=True)
            path = dest / f"{role}.npz"
            temp = dest / f"{role}.tmp"
            with temp.open("wb") as stream:
                np.savez_compressed(stream, X_seq=sequential, X_flat=flat, y_hours=labels,
                                    window_timestamps=timestamps[mask])
            temp.replace(path)
            save_table(partition_meta, dest / f"{role}_metadata.csv")
            reports.append(dict(partition=spec["name"], role=role, groups="|".join(spec[role]),
                                windows=len(labels), steps=WINDOW, channels=len(keep),
                                flat_columns=flat.shape[1], input_dtype=str(sequential.dtype),
                                target_dtype=str(labels.dtype)))
    save_table(pd.DataFrame(reports), OUT / "model_dimensions.csv")
    save_table(pd.DataFrame(selections), OUT / "feature_selection.csv")


def fit_fingerprint(rows):
    from hashlib import sha256
    return sha256(rows[[*KEY, "file"]].to_csv(index=False).encode()).hexdigest()


def verify():
    targets = pd.read_csv(OUT / "rul_targets.csv", parse_dates=["timestamp", "documented_endpoint"],
                          float_precision="round_trip")
    raw = targets.set_index(KEY).sort_index()
    config = json.loads((EXP / "partition_configuration.json").read_text(encoding="utf-8"))
    assert config["folds"] == split_specs()
    assert not raw.index.has_duplicates and np.isfinite(targets[FEATURES].to_numpy()).all()
    assert set(zip(targets.experiment, targets.bearing)) == {
        (run, bearing) for run, spec in RUNS.items() for bearing in spec[5]
    }
    for run, (_, _, _, _, endpoint, failures) in RUNS.items():
        rows = targets[targets.experiment.eq(run)]
        documented_end = pd.to_datetime(endpoint, format=STAMP)
        assert rows.documented_endpoint.eq(documented_end).all()
        assert rows.timestamp.le(documented_end).all()
        assert rows.failure_type.eq(rows.bearing.map(failures)).all()
        np.testing.assert_array_equal(rows.rul_hours.to_numpy(),
                                      (documented_end - rows.timestamp).dt.total_seconds() / 3600)
    report = []
    reloaded = 0
    for spec in config["folds"]:
        dest = OUT / "model_ready" / spec["name"]
        fitted = json.loads((dest / "preprocessing.json").read_text(encoding="utf-8"))
        role_sets = [set(spec[role]) for role in ("fit", "validation", "test", "outer_test")
                     if role in spec]
        assert all(not a.intersection(b) for a, b in combinations(role_sets, 2))
        fit = targets[targets.experiment.isin(spec["fit"])]
        keep, removed, means, scales = choose_features(fit)
        names = [FEATURES[index] for index in keep]
        assert names == fitted["feature_names"] and removed == fitted["removed"]
        assert fitted["flat_feature_names"] == [f"lag_{lag:02d}__{name}"
                                               for lag in range(WINDOW - 1, -1, -1)
                                               for name in names]
        assert fitted["partition"] == spec and fitted["fit_rows"] == len(fit)
        assert fitted["fit_key_sha256"] == fit_fingerprint(fit)
        np.testing.assert_array_equal(means, fitted["means"])
        np.testing.assert_array_equal(scales, fitted["scales"])
        for role in ["fit", "validation", "test"]:
            if role not in spec:
                continue
            table = pd.read_csv(dest / f"{role}_metadata.csv",
                                parse_dates=["timestamp", "window_start"], float_precision="round_trip")
            assert set(table.experiment) == set(spec[role])
            assert set(zip(table.experiment, table.bearing)) == {
                (run, bearing) for run in spec[role] for bearing in RUNS[run][5]
            }
            assert not table.duplicated(KEY).any()
            assert table[KEY].equals(table[KEY].sort_values(KEY, ignore_index=True))
            with np.load(dest / f"{role}.npz", allow_pickle=False) as arrays:
                seq, flat, labels, history = (arrays[key] for key in
                                               ["X_seq", "X_flat", "y_hours", "window_timestamps"])
            assert seq.shape == (len(table), WINDOW, len(names)) and seq.dtype == np.float32
            assert flat.shape == (len(table), WINDOW * len(names)) and flat.dtype == np.float32
            assert labels.shape == (len(table),) and labels.dtype == np.float64
            assert history.shape == (len(table), WINDOW) and history.dtype == np.int64
            assert np.isfinite(seq).all() and np.isfinite(labels).all() and (labels >= 0).all()
            assert np.array_equal(flat, seq.reshape(len(seq), -1))
            assert np.array_equal(history[:, -1], table.timestamp.to_numpy(dtype="datetime64[s]").astype("int64"))
            assert np.array_equal(history[:, 0], table.window_start.to_numpy(dtype="datetime64[s]").astype("int64"))
            assert np.array_equal((history[:, -1] - history[:, 0]) / 60, table.span_minutes.to_numpy())
            gaps = np.diff(history, axis=1)
            assert ((gaps > 0) & (gaps <= MAX_GAP_SECONDS)).all()
            keys = pd.MultiIndex.from_arrays([
                np.repeat(table.experiment.to_numpy(), WINDOW),
                np.repeat(table.bearing.to_numpy(), WINDOW),
                pd.to_datetime(history.ravel(), unit="s"),
            ], names=KEY)
            source = raw.loc[keys]
            replay = ((source[names].to_numpy().reshape(seq.shape) - means) / scales).astype(np.float32)
            np.testing.assert_array_equal(replay, seq)
            final = raw.loc[pd.MultiIndex.from_frame(table[KEY])]
            hours = (final.documented_endpoint.to_numpy() - table.timestamp.to_numpy()) / np.timedelta64(1, "h")
            np.testing.assert_array_equal(hours, labels)
            np.testing.assert_array_equal(table.rul_hours.to_numpy(), labels)
            np.testing.assert_array_equal(table.failure_type.to_numpy(), final.failure_type.to_numpy())
            for (run, number), group in table.groupby(["experiment", "bearing"]):
                trajectory = raw.loc[(run, number)].reset_index()
                expected = history_indices(trajectory)
                source_times = trajectory.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")
                np.testing.assert_array_equal(source_times[expected], history[group.index])
            reloaded += len(table)
            report.append(dict(partition=spec["name"], role=role, reloaded_windows=len(table), status="passed"))
    save_json(OUT / "verification.json", dict(
        status="passed", fold_preprocessors=len(config["folds"]), partition_files=len(report),
        reloaded_window_rows=reloaded, checks=[
            "Experiment isolation for every fit, validation, test and reserved outer test group",
            "Training-only parameter replay and deterministic feature ordering",
            "Exact source replay for every chronological within-bearing window",
            "No input timestamps after the target anchor and no long gaps",
            "Exact uncapped endpoint labels and matching metadata",
            "Finite values, dtypes, array shapes and flat/sequential equality",
        ], partitions=report))
    print(f"Verified {len(report)} partitions and {reloaded:,} reloaded window rows.", flush=True)


def main():
    EXP.mkdir(exist_ok=True)
    audit = pd.read_csv(OUT / "recording_audit.csv", parse_dates=["timestamp"], keep_default_na=False)
    audit["timestamp"] = pd.to_datetime(audit.timestamp, errors="coerce")
    channels = pd.read_csv(OUT / "channel_features.csv", parse_dates=["timestamp"],
                           float_precision="round_trip")
    summary, intervals = summarize_audit(audit)
    bearings, targets = build_bearings(audit, channels)
    # Use the exact saved source representation in the fit and verification paths.
    targets = pd.read_csv(OUT / "rul_targets.csv", parse_dates=["timestamp", "documented_endpoint"],
                          float_precision="round_trip")
    save_json(EXP / "partition_configuration.json", dict(
        outer_group="physical experiment", folds=split_specs(), steps=WINDOW,
        max_gap_seconds=MAX_GAP_SECONDS, short_histories="drop",
        correlation_limit=CORRELATION_LIMIT, scale_atol=SCALE_ATOL, scale_rtol=SCALE_RTOL,
        target="uncapped elapsed hours to documented recording endpoint",
        target_as_input=False, timestamp_as_input=False,
    ))
    save_json(EXP / "environment.json", dict(
        executable=sys.executable, python=sys.version, platform=platform.platform(),
        numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
    ))
    x, meta, timestamps = histories(targets)
    save_table(meta, OUT / "window_index.csv")
    write_partitions(targets, x, meta, timestamps)
    verify()
    eda(summary, intervals, bearings, targets)


if __name__ == "__main__":
    main()
