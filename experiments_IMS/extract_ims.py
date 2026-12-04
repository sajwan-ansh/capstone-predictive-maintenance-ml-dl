"""Audit IMS snapshots and checkpoint per-channel vibration features."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed_IMS"
RAW = ROOT / "IMS" / "extracted"
STAMP = "%Y.%m.%d.%H.%M.%S"
RUNS = {
    "set1": ("1st_test.rar", "1st_test", 8, 2156, "2003.11.25.23.39.56",
             {3: "inner race", 4: "roller element"}),
    "set2": ("2nd_test.rar", "2nd_test", 4, 984, "2004.02.19.06.22.39",
             {1: "outer race"}),
    "set3": ("3rd_test.rar", "4th_test/txt", 4, 6324, "2004.04.04.19.01.57",
             {3: "outer race"}),
}
N, FS = 20480, 20000
FREQ = rfftfreq(N, 1 / FS)[1:]
TAPER = hann(N, sym=False)[:, None]
BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000),
         (4000, 8000), (8000, 10000)]
MASKS = [(FREQ >= low) & (FREQ < high if high < FS / 2 else FREQ <= high)
         for low, high in BANDS]
FEATURES = [
    "rms", "kurtosis", "spectral_centroid", "spectral_spread",
    "spectral_entropy", "dominant_frequency", "mean", "std", "variance",
    "max_abs", "peak_to_peak", "skewness", "crest_factor", "shape_factor",
    "impulse_factor", "clearance_factor", "signal_energy",
] + [f"band_fraction_{low}_{high}" for low, high in BANDS]
CHUNK = 128
SCHEMA = 2


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_table(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def divide(num, denom):
    """Use an explicit zero sentinel for a mathematically undefined ratio."""
    return np.divide(num, denom, out=np.zeros_like(num, dtype=float), where=denom > 0)


def features(signal):
    amplitude = np.abs(signal)
    mean = signal.mean(axis=0)
    centered = signal - mean
    std = np.sqrt(np.mean(centered ** 2, axis=0))
    z = divide(centered, std)
    energy = np.sum(signal ** 2, axis=0)
    rms = np.sqrt(energy / N)
    peak = amplitude.max(axis=0)
    mean_abs = amplitude.mean(axis=0)
    power = np.abs(rfft(centered * TAPER, axis=0)[1:]) ** 2
    power[:-1] *= 2
    total = power.sum(axis=0)
    weight = divide(power, total)
    centroid = FREQ @ weight
    spread = np.sqrt(np.sum(weight * (FREQ[:, None] - centroid) ** 2, axis=0))
    logarithm = np.zeros_like(weight)
    np.log(weight, out=logarithm, where=weight > 0)
    entropy = -(weight * logarithm).sum(axis=0) / np.log(len(FREQ))
    values = [
        rms, np.where(std > 0, (z ** 4).mean(axis=0) - 3, 0), centroid,
        spread, entropy, np.where(total > 0, FREQ[power.argmax(axis=0)], 0),
        mean, std, std ** 2, peak, np.ptp(signal, axis=0), (z ** 3).mean(axis=0),
        divide(peak, rms), divide(rms, mean_abs), divide(peak, mean_abs),
        divide(peak, np.mean(np.sqrt(amplitude), axis=0) ** 2), energy,
    ] + [weight[mask].sum(axis=0) for mask in MASKS]
    return np.column_stack(values), int(np.sum(std == 0)), int(np.sum(total == 0))


def inspect_file(run, channel_count, path):
    record = dict(experiment=run, file=path.relative_to(ROOT).as_posix(),
                  filename=path.name, timestamp="", bytes=path.stat().st_size,
                  sha256="", signal_sha256="", rows=0, min_columns=0, max_columns=0,
                  readable=False, missing=0, infinite=0, constant_channels=0,
                  zero_power_channels=0, status="valid", error="")
    try:
        timestamp = datetime.strptime(path.name, STAMP)
        if timestamp.strftime(STAMP) != path.name:
            raise ValueError("Timestamp does not match the canonical filename format")
        record["timestamp"] = timestamp.isoformat()
    except ValueError as error:
        record.update(status="invalid_timestamp", error=str(error))
    try:
        raw = path.read_bytes()
        record["readable"] = True
        record["sha256"] = sha256(raw).hexdigest()
        rows = raw.splitlines()
        widths = [row.count(b"\t") + 1 for row in rows]
        record.update(rows=len(rows), min_columns=min(widths, default=0),
                      max_columns=max(widths, default=0))
        if (len(rows), record["min_columns"], record["max_columns"]) != (N, channel_count, channel_count):
            record["status"] = "invalid_dimensions"
            return record, []
        signal = pd.read_csv(BytesIO(raw), sep="\t", header=None, dtype=np.float64,
                             skip_blank_lines=False, float_precision="round_trip").to_numpy()
        record["missing"] = int(np.isnan(signal).sum())
        record["infinite"] = int(np.isinf(signal).sum())
        if record["missing"] or record["infinite"]:
            record["status"] = "nonfinite_signal"
        if record["status"] != "valid":
            return record, []
        canonical = np.array(signal, dtype="<f8", order="C", copy=True)
        canonical[canonical == 0] = 0
        record["signal_sha256"] = sha256(canonical.tobytes()).hexdigest()
        values, record["constant_channels"], record["zero_power_channels"] = features(signal)
        if not np.isfinite(values).all():
            record["status"] = "nonfinite_features"
            return record, []
    except (ValueError, OSError) as error:
        record.update(status="corrupt_or_unreadable", error=str(error))
        return record, []
    axes = channel_count // 4
    return record, [
        dict(experiment=run, timestamp=record["timestamp"], file=record["file"],
             bearing=index // axes + 1, channel=index + 1,
             **dict(zip(FEATURES, row)))
        for index, row in enumerate(values)
    ]


def extract():
    OUT.mkdir(exist_ok=True)
    checkpoint = OUT / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    save_json(OUT / "feature_configuration.json", {
        "schema": SCHEMA, "sample_rate_hz": FS, "samples_per_channel": N,
        "fft_bin_hz": FS / N, "bands_hz": BANDS, "feature_order": FEATURES,
        "bearing_representation": "Arithmetic mean of each independently computed channel feature",
        "source": "IMS/Readme Document for IMS Bearing Data.pdf, pages 1–2",
    })
    audit_frames, feature_frames = [], []
    for run, (archive, directory, channels, expected, _, _) in RUNS.items():
        paths = sorted(path for path in (RAW / directory).rglob("*") if path.is_file())
        if len(paths) != expected:
            raise RuntimeError(f"{archive}: expected {expected} extracted files, found {len(paths)}")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for offset in range(0, len(paths), CHUNK):
                batch = paths[offset:offset + CHUNK]
                prefix = checkpoint / f"{run}_{offset:05d}"
                signature = [[path.name, path.stat().st_size, path.stat().st_mtime_ns]
                             for path in batch]
                manifest = {"schema": SCHEMA, "files": signature}
                mark = prefix.with_suffix(".json")
                audit_path = prefix.with_suffix(".audit.csv")
                feature_path = prefix.with_suffix(".features.csv")
                if (not mark.exists() or json.loads(mark.read_text(encoding="utf-8")) != manifest
                        or not audit_path.exists() or not feature_path.exists()):
                    records, extracted = [], []
                    for record, rows in pool.map(lambda path: inspect_file(run, channels, path), batch):
                        records.append(record)
                        extracted.extend(rows)
                    save_table(pd.DataFrame(records), audit_path)
                    save_table(pd.DataFrame(extracted, columns=[
                        "experiment", "timestamp", "file", "bearing", "channel", *FEATURES
                    ]), feature_path)
                    save_json(mark, manifest)
                audit_frames.append(pd.read_csv(audit_path, keep_default_na=False))
                feature_frames.append(pd.read_csv(feature_path))
                print(f"{run}: {min(offset + CHUNK, expected)}/{expected}", flush=True)
    audit = pd.concat(audit_frames, ignore_index=True)
    for column in ("sha256", "signal_sha256"):
        audit[f"duplicate_{column}"] = audit[column].ne("") & audit[column].duplicated(keep=False)
    audit["duplicate_timestamp"] = audit["timestamp"].ne("") & audit.duplicated(
        ["experiment", "timestamp"], keep=False)
    save_table(audit, OUT / "recording_audit.csv")
    save_table(pd.concat(feature_frames, ignore_index=True), OUT / "channel_features.csv")


if __name__ == "__main__":
    extract()
