from __future__ import annotations

from pathlib import Path
import csv
import json
import numpy as np

from analysis.viz import generate_all_visualizations

REQUIRED_COLUMNS = [
    "acc_max",
    "gyro_max",
    "acc_kurtosis",
    "gyro_kurtosis",
    "label",
    "lin_max",
    "acc_skewness",
    "gyro_skewness",
    "post_gyro_max",
    "post_lin_max",
    "fall",
]

NUMERIC_COLUMNS = [
    "acc_max",
    "gyro_max",
    "acc_kurtosis",
    "gyro_kurtosis",
    "lin_max",
    "acc_skewness",
    "gyro_skewness",
    "post_gyro_max",
    "post_lin_max",
    "fall",
]


class PipelineError(Exception):
    """Raised when dataset loading, filtering, cleaning, or analysis fails."""


def _to_float(val) -> float:
    if val is None:
        return float("nan")
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def load_dataset(csv_path: str | Path) -> tuple[list[dict], list[str]]:
    """Load raw CSV rows and verify required columns exist."""
    path = Path(csv_path)
    if not path.exists():
        raise PipelineError(f"Dataset file not found: {path}")

    try:
        with path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = [dict(row) for row in reader]
    except Exception as exc:
        raise PipelineError(
            f"Failed to read CSV file '{path}': {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
    if missing_cols:
        raise PipelineError(f"Missing required columns: {missing_cols}")

    return rows, fieldnames


def standardize_data(rows: list[dict]) -> tuple[list[dict], dict]:
    """Rename index column cleanly and coerce numeric/label types."""
    conversion_failures = {col: 0 for col in NUMERIC_COLUMNS}
    out_rows: list[dict] = []

    for row_idx, raw in enumerate(rows):
        item = dict(raw)
        win_raw = None
        for idx_col in ("Unnamed: 0", "", "source_window_id"):
            if idx_col in item:
                win_raw = item.pop(idx_col)
                break
        parsed_win = _to_float(win_raw)
        item["source_window_id"] = float(
            row_idx) if np.isnan(parsed_win) else parsed_win

        label_val = item.get("label")
        item["label"] = "" if label_val is None else str(
            label_val).strip().upper()

        for col in NUMERIC_COLUMNS:
            orig_val = item.get(col)
            num_val = _to_float(orig_val)
            if np.isnan(num_val) and str(orig_val or "").strip() != "" and str(orig_val or "").strip().lower() not in {"nan", "none", "null"}:
                conversion_failures[col] += 1
            item[col] = num_val

        out_rows.append(item)

    return out_rows, {"conversion_failures": conversion_failures}


def apply_unique_filter(
    rows: list[dict],
    allowed_labels: tuple[str, ...] = ("WAL", "FOL"),
    max_window_id: int = 1200,
) -> tuple[list[dict], dict]:
    """Apply unique subset filter and record row counts at each step."""
    counts = {"before_filter": len(rows)}

    allowed_set = {lbl.strip().upper() for lbl in allowed_labels}
    step1 = [r for r in rows if r.get("label") in allowed_set]
    counts["after_label_filter"] = len(step1)

    step2 = [
        r for r in step1
        if not np.isnan(r.get("source_window_id", np.nan))
        and float(r["source_window_id"]) <= float(max_window_id)
    ]
    counts["after_window_filter"] = len(step2)

    if not step2:
        raise PipelineError("Unique filter produced an empty subset.")

    step2.sort(key=lambda r: float(r["source_window_id"]))
    for idx, r in enumerate(step2, start=1):
        r["window_step"] = idx

    filter_meta = {
        "allowed_labels": list(allowed_labels),
        "max_window_id": int(max_window_id),
        "row_counts": counts,
    }
    return step2, filter_meta


def clean_and_flag_outliers(
    rows: list[dict],
    metric_cols: tuple[str, str] = ("acc_max", "lin_max"),
) -> tuple[list[dict], dict]:
    """Drop duplicates/missing values and flag IQR outliers without deleting them."""
    initial_rows = len(rows)
    seen_keys: set[tuple[float, str]] = set()
    deduped: list[dict] = []
    duplicates_removed = 0

    for r in rows:
        key = (float(r["source_window_id"]), str(r["label"]))
        if key in seen_keys:
            duplicates_removed += 1
            continue
        seen_keys.add(key)
        deduped.append(dict(r))

    cleaned: list[dict] = []
    missing_rows_dropped = 0
    for r in deduped:
        win_id = r.get("source_window_id", np.nan)
        lbl = r.get("label", "")
        metrics_ok = all(not np.isnan(float(r.get(c, np.nan)))
                         for c in metric_cols)
        if np.isnan(float(win_id)) or not lbl or not metrics_ok:
            missing_rows_dropped += 1
            continue
        cleaned.append(r)

    if len(cleaned) < 4:
        raise PipelineError(
            "Insufficient cleaned observations for statistical analysis.")

    outlier_counts: dict[str, int] = {}
    any_outlier = np.zeros(len(cleaned), dtype=bool)

    for col in metric_cols:
        arr = np.array([float(r[col]) for r in cleaned], dtype=float)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flags = (arr < lower) | (arr > upper)
        for i, flag in enumerate(flags):
            cleaned[i][f"{col}_iqr_outlier"] = bool(flag)
        outlier_counts[col] = int(np.sum(flags))
        any_outlier = any_outlier | flags

    for i, flag in enumerate(any_outlier):
        cleaned[i]["any_iqr_outlier"] = bool(flag)
        cleaned[i]["window_step"] = i + 1

    cleaning_summary = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_rows_dropped": missing_rows_dropped,
        "final_rows": len(cleaned),
        "iqr_outlier_counts": outlier_counts,
        "total_flagged_rows": int(np.sum(any_outlier)),
    }
    return cleaned, cleaning_summary


def compute_summary_stats(
    rows: list[dict],
    metric_cols: tuple[str, str] = ("acc_max", "lin_max"),
    group_col: str = "label",
    ddof: int = 1,
) -> dict:
    """Compute sample statistics, distribution spread, correlation, and group comparisons."""
    if len(rows) <= ddof:
        raise PipelineError(
            "Not enough observations for requested degrees of freedom (ddof).")

    overall = {}
    for col in metric_cols:
        arr = np.array([float(r[col]) for r in rows], dtype=float)
        n = int(arr.size)
        mean_val = float(np.mean(arr))
        median_val = float(np.median(arr))
        std_val = float(np.std(arr, ddof=ddof))
        var_val = float(np.var(arr, ddof=ddof))
        q1, q3 = np.percentile(arr, [25, 75])
        iqr_val = float(q3 - q1)
        data_range = float(np.max(arr) - np.min(arr))

        centered = arr - mean_val
        m2 = float(np.mean(centered**2))
        m3 = float(np.mean(centered**3))
        skew_val = float(m3 / (m2**1.5)) if m2 > 0 else 0.0

        overall[col] = {
            "n": n,
            "ddof": ddof,
            "mean": mean_val,
            "median": median_val,
            "std": std_val,
            "variance": var_val,
            "iqr": iqr_val,
            "range": data_range,
            "skewness_moment": skew_val,
        }

    x = np.array([float(r[metric_cols[0]]) for r in rows], dtype=float)
    y = np.array([float(r[metric_cols[1]]) for r in rows], dtype=float)
    if np.std(x, ddof=ddof) == 0 or np.std(y, ddof=ddof) == 0:
        corr_r = None
    else:
        corr_r = float(np.corrcoef(x, y)[0, 1])

    grouped_rows: dict[str, list[dict]] = {}
    for r in rows:
        g_key = str(r.get(group_col, ""))
        grouped_rows.setdefault(g_key, []).append(r)

    groups = {}
    for grp_val, grp_items in grouped_rows.items():
        grp_stats = {"count": len(grp_items)}
        for col in metric_cols:
            g_arr = np.array([float(item[col])
                             for item in grp_items], dtype=float)
            grp_stats[col] = {
                "mean": float(np.mean(g_arr)),
                "median": float(np.median(g_arr)),
                "std": float(np.std(g_arr, ddof=ddof)) if len(g_arr) > ddof else None,
                "variance": float(np.var(g_arr, ddof=ddof)) if len(g_arr) > ddof else None,
            }
        groups[grp_val] = grp_stats

    return {
        "metrics": list(metric_cols),
        "group_column": group_col,
        "overall": overall,
        "pearson_r": corr_r,
        "groups": groups,
    }


def _write_cleaned_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    raw_csv_path: str | Path = "data/Train.csv",
    cleaned_csv_path: str | Path = "data/cleaned_bio04_subset.csv",
    summary_json_path: str | Path = "outputs/tables/bio04_summary.json",
) -> dict:
    """Run full BIO-04 data processing pipeline, export outputs, and generate visuals."""
    raw_rows, _ = load_dataset(raw_csv_path)
    std_rows, std_meta = standardize_data(raw_rows)
    filtered_rows, filter_meta = apply_unique_filter(std_rows)
    cleaned_rows, clean_meta = clean_and_flag_outliers(filtered_rows)
    stats = compute_summary_stats(cleaned_rows)

    cleaned_out = Path(cleaned_csv_path)
    _write_cleaned_csv(cleaned_rows, cleaned_out)

    viz_outputs = generate_all_visualizations(cleaned_rows)

    summary_out = Path(summary_json_path)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "source_file": str(raw_csv_path),
        "cleaned_file": str(cleaned_out),
        "standardization": std_meta,
        "filter": filter_meta,
        "cleaning": clean_meta,
        "statistics": stats,
        "visualizations": viz_outputs,
    }
    summary_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    output = run_pipeline()
    print(json.dumps(output["statistics"], indent=2))
