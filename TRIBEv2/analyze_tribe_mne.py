#!/usr/bin/env python
"""Interpret saved TRIBE predictions with MNE.

This script does not rerun TRIBE. It reads existing ``tribe_exports/*`` folders,
converts prediction arrays into MNE SourceEstimate objects, and writes summary
plots/tables that are easier to interpret than auto-scaled brain videos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from nilearn import datasets


N_FSAVERAGE5_VERTICES_PER_HEMI = 10242


def load_predictions(export_dir: Path) -> np.ndarray:
    compressed = export_dir / "predictions_compressed.npz"
    raw = export_dir / "predictions.npy"
    if compressed.exists():
        return np.load(compressed)["preds"]
    if raw.exists():
        return np.load(raw)
    raise FileNotFoundError(f"No predictions found in {export_dir}")


def make_stc(preds: np.ndarray) -> mne.SourceEstimate:
    if preds.ndim != 2:
        raise ValueError(f"Expected predictions to be 2D, got {preds.shape}")
    if preds.shape[1] != 2 * N_FSAVERAGE5_VERTICES_PER_HEMI:
        raise ValueError(
            "Expected fsaverage5-like predictions with 20484 vertices, "
            f"got {preds.shape[1]}"
        )
    vertices = [
        np.arange(N_FSAVERAGE5_VERTICES_PER_HEMI),
        np.arange(N_FSAVERAGE5_VERTICES_PER_HEMI),
    ]
    return mne.SourceEstimate(
        preds.T,
        vertices=vertices,
        tmin=0.0,
        tstep=1.0,
        subject="fsaverage5",
    )


def robust_zscore(preds: np.ndarray) -> np.ndarray:
    median = np.nanmedian(preds)
    mad = np.nanmedian(np.abs(preds - median))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale == 0:
        scale = np.nanstd(preds)
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Predictions have zero or invalid variance")
    return (preds - median) / scale


def save_global_timeseries(name: str, preds: np.ndarray, z: np.ndarray, out: Path) -> None:
    times = np.arange(preds.shape[0])
    mean = preds.mean(axis=1)
    rms = np.sqrt(np.mean(preds**2, axis=1))
    abs_mean = np.mean(np.abs(preds), axis=1)
    frac_z1 = (np.abs(z) >= 1).mean(axis=1)
    frac_z2 = (np.abs(z) >= 2).mean(axis=1)
    frac_z3 = (np.abs(z) >= 3).mean(axis=1)

    df = pd.DataFrame(
        {
            "time_s": times,
            "mean_signal": mean,
            "rms_signal": rms,
            "mean_abs_signal": abs_mean,
            "fraction_abs_robust_z_ge_1": frac_z1,
            "fraction_abs_robust_z_ge_2": frac_z2,
            "fraction_abs_robust_z_ge_3": frac_z3,
        }
    )
    df.to_csv(out / "global_timeseries.csv", index=False)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(times, mean, label="mean")
    axes[0].plot(times, rms, label="RMS")
    axes[0].plot(times, abs_mean, label="mean abs")
    axes[0].set_ylabel("Raw signal")
    axes[0].legend(loc="upper right")

    axes[1].plot(times, frac_z1, label="|robust z| >= 1")
    axes[1].plot(times, frac_z2, label="|robust z| >= 2")
    axes[1].plot(times, frac_z3, label="|robust z| >= 3")
    axes[1].set_ylabel("Fraction of vertices")
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc="upper right")

    axes[2].plot(times, np.nanmax(preds, axis=1), label="max")
    axes[2].plot(times, np.nanmin(preds, axis=1), label="min")
    axes[2].set_ylabel("Frame extrema")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")

    fig.suptitle(f"{name}: global TRIBE prediction summary")
    fig.tight_layout()
    fig.savefig(out / "global_timeseries.png", dpi=160)
    plt.close(fig)


def save_distribution_plots(name: str, preds: np.ndarray, z: np.ndarray, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(preds.ravel(), bins=120)
    axes[0].set_title("Raw prediction distribution")
    axes[0].set_xlabel("Predicted signal")
    axes[0].set_ylabel("Vertex-time count")

    clipped_z = np.clip(z.ravel(), -6, 6)
    axes[1].hist(clipped_z, bins=120)
    axes[1].axvline(-2, color="black", linestyle="--", linewidth=1)
    axes[1].axvline(2, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Robust z distribution, clipped to [-6, 6]")
    axes[1].set_xlabel("Robust z")

    fig.suptitle(f"{name}: distribution diagnostics")
    fig.tight_layout()
    fig.savefig(out / "signal_distributions.png", dpi=160)
    plt.close(fig)


def save_vertex_heatmaps(name: str, preds: np.ndarray, z: np.ndarray, out: Path) -> None:
    score = np.mean(np.abs(z), axis=0)
    top_idx = np.argsort(score)[-200:][::-1]
    top_data = z[:, top_idx].T

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(
        top_data,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-4,
        vmax=4,
    )
    ax.set_title(f"{name}: top 200 vertices by mean |robust z|")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ranked vertex")
    fig.colorbar(im, ax=ax, label="Robust z")
    fig.tight_layout()
    fig.savefig(out / "top_vertices_heatmap.png", dpi=160)
    plt.close(fig)

    peak_times = np.argmax(np.abs(z), axis=0)
    peaks = pd.DataFrame(
        {
            "rank": np.arange(1, len(top_idx) + 1),
            "vertex_global": top_idx,
            "hemisphere": np.where(top_idx < N_FSAVERAGE5_VERTICES_PER_HEMI, "lh", "rh"),
            "vertex_hemi": np.where(
                top_idx < N_FSAVERAGE5_VERTICES_PER_HEMI,
                top_idx,
                top_idx - N_FSAVERAGE5_VERTICES_PER_HEMI,
            ),
            "mean_abs_robust_z": score[top_idx],
            "peak_time_s": peak_times[top_idx],
            "peak_raw_signal": preds[peak_times[top_idx], top_idx],
            "peak_robust_z": z[peak_times[top_idx], top_idx],
        }
    )
    peaks.to_csv(out / "top_vertices.csv", index=False)


def save_hemisphere_summary(name: str, preds: np.ndarray, z: np.ndarray, out: Path) -> None:
    lh = preds[:, :N_FSAVERAGE5_VERTICES_PER_HEMI]
    rh = preds[:, N_FSAVERAGE5_VERTICES_PER_HEMI:]
    lhz = z[:, :N_FSAVERAGE5_VERTICES_PER_HEMI]
    rhz = z[:, N_FSAVERAGE5_VERTICES_PER_HEMI:]
    times = np.arange(preds.shape[0])

    df = pd.DataFrame(
        {
            "time_s": times,
            "lh_mean_abs": np.mean(np.abs(lh), axis=1),
            "rh_mean_abs": np.mean(np.abs(rh), axis=1),
            "lh_fraction_abs_robust_z_ge_2": (np.abs(lhz) >= 2).mean(axis=1),
            "rh_fraction_abs_robust_z_ge_2": (np.abs(rhz) >= 2).mean(axis=1),
        }
    )
    df["laterality_abs_signal"] = (
        (df["lh_mean_abs"] - df["rh_mean_abs"])
        / (df["lh_mean_abs"] + df["rh_mean_abs"] + 1e-12)
    )
    df.to_csv(out / "hemisphere_summary.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(times, df["lh_mean_abs"], label="LH mean abs")
    axes[0].plot(times, df["rh_mean_abs"], label="RH mean abs")
    axes[0].set_ylabel("Mean abs signal")
    axes[0].legend(loc="upper right")
    axes[1].plot(times, df["laterality_abs_signal"], color="purple")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("(LH - RH) / total")
    axes[1].set_xlabel("Time (s)")
    fig.suptitle(f"{name}: hemisphere-level summary")
    fig.tight_layout()
    fig.savefig(out / "hemisphere_summary.png", dpi=160)
    plt.close(fig)


def save_threshold_maps(name: str, preds: np.ndarray, z: np.ndarray, out: Path) -> None:
    # Matrix views are not anatomical, but they show whether activation is sparse or diffuse.
    n_lh = N_FSAVERAGE5_VERTICES_PER_HEMI
    mean_abs_z = np.mean(np.abs(z), axis=0)
    frac_z2 = (np.abs(z) >= 2).mean(axis=0)
    peak_abs_z = np.max(np.abs(z), axis=0)

    metrics = {
        "mean_abs_robust_z": mean_abs_z,
        "fraction_time_abs_robust_z_ge_2": frac_z2,
        "peak_abs_robust_z": peak_abs_z,
    }
    rows = []
    for metric_name, values in metrics.items():
        rows.append(
            {
                "metric": metric_name,
                "lh_mean": float(values[:n_lh].mean()),
                "rh_mean": float(values[n_lh:].mean()),
                "global_mean": float(values.mean()),
                "global_p95": float(np.percentile(values, 95)),
                "global_max": float(values.max()),
            }
        )
    pd.DataFrame(rows).to_csv(out / "vertex_metric_summary.csv", index=False)

    def as_padded_matrix(values_1d: np.ndarray) -> np.ndarray:
        side = int(np.ceil(np.sqrt(values_1d.size)))
        padded = np.full(side * side, np.nan)
        padded[: values_1d.size] = values_1d
        return padded.reshape(side, side)

    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    for row, (metric_name, values) in enumerate(metrics.items()):
        lh = as_padded_matrix(values[:n_lh])
        rh = as_padded_matrix(values[n_lh:])
        vmax = np.percentile(values, 99)
        for col, (hemi, data) in enumerate([("LH", lh), ("RH", rh)]):
            im = axes[row, col].imshow(data, cmap="magma", vmin=0, vmax=vmax)
            axes[row, col].set_title(f"{hemi} {metric_name}")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            fig.colorbar(im, ax=axes[row, col], fraction=0.046)
    fig.suptitle(f"{name}: vertex metric matrix views")
    fig.tight_layout()
    fig.savefig(out / "vertex_metric_matrix_views.png", dpi=160)
    plt.close(fig)


def load_surface_atlas():
    """Load an fsaverage5-compatible named cortical atlas.

    Nilearn's surface Destrieux maps have 10,242 vertices per hemisphere, which
    aligns directly with TRIBE's fsaverage5 output ordering.
    """

    return datasets.fetch_atlas_surf_destrieux()


def save_region_summaries(
    name: str, preds: np.ndarray, z: np.ndarray, out: Path, atlas
) -> None:
    labels = list(atlas["labels"])
    maps = {
        "lh": np.asarray(atlas["map_left"]),
        "rh": np.asarray(atlas["map_right"]),
    }
    offsets = {"lh": 0, "rh": N_FSAVERAGE5_VERTICES_PER_HEMI}
    rows = []
    region_ts = {}

    for hemi, atlas_map in maps.items():
        offset = offsets[hemi]
        for region_id in sorted(np.unique(atlas_map)):
            region_id = int(region_id)
            if region_id == 0:
                continue
            local_vertices = np.flatnonzero(atlas_map == region_id)
            if local_vertices.size == 0:
                continue
            global_vertices = offset + local_vertices
            region_raw = preds[:, global_vertices]
            region_z = z[:, global_vertices]
            mean_ts = region_raw.mean(axis=1)
            mean_abs_z_ts = np.abs(region_z).mean(axis=1)
            frac_z2_ts = (np.abs(region_z) >= 2).mean(axis=1)
            peak_time = int(np.argmax(mean_abs_z_ts))
            label = labels[region_id] if region_id < len(labels) else f"region_{region_id}"
            region_name = f"{hemi}_{label}"
            region_ts[region_name] = mean_abs_z_ts
            rows.append(
                {
                    "region": region_name,
                    "hemisphere": hemi,
                    "atlas_region_id": region_id,
                    "atlas_label": label,
                    "n_vertices": int(local_vertices.size),
                    "mean_raw_signal": float(region_raw.mean()),
                    "mean_abs_raw_signal": float(np.abs(region_raw).mean()),
                    "mean_abs_robust_z": float(np.abs(region_z).mean()),
                    "fraction_vertex_time_abs_robust_z_ge_2": float(
                        (np.abs(region_z) >= 2).mean()
                    ),
                    "fraction_vertex_time_abs_robust_z_ge_3": float(
                        (np.abs(region_z) >= 3).mean()
                    ),
                    "peak_time_s": peak_time,
                    "peak_mean_abs_robust_z": float(mean_abs_z_ts[peak_time]),
                    "peak_fraction_vertices_abs_robust_z_ge_2": float(
                        frac_z2_ts[peak_time]
                    ),
                    "peak_mean_raw_signal": float(mean_ts[peak_time]),
                }
            )

    regions = pd.DataFrame(rows).sort_values(
        ["mean_abs_robust_z", "fraction_vertex_time_abs_robust_z_ge_2"],
        ascending=False,
    )
    regions.to_csv(out / "region_activation_summary.csv", index=False)

    ts_df = pd.DataFrame({"time_s": np.arange(preds.shape[0])})
    for region_name, values in region_ts.items():
        ts_df[region_name] = values
    ts_df.to_csv(out / "region_mean_abs_robust_z_timeseries.csv", index=False)

    top = regions.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(top["region"], top["mean_abs_robust_z"], color="#4c78a8")
    ax.set_xlabel("Mean |robust z| across region and time")
    ax.set_title(f"{name}: top Destrieux cortical regions")
    fig.tight_layout()
    fig.savefig(out / "top_regions_bar.png", dpi=170)
    plt.close(fig)

    top_names = list(regions.head(12)["region"])
    fig, ax = plt.subplots(figsize=(12, 7))
    for region_name in top_names:
        ax.plot(ts_df["time_s"], ts_df[region_name], label=region_name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean |robust z|")
    ax.set_title(f"{name}: top-region activation over time")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "top_regions_timeseries.png", dpi=170)
    plt.close(fig)

    heat_regions = list(regions.head(30)["region"])
    heat = ts_df[heat_regions].to_numpy().T
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(heat, aspect="auto", interpolation="nearest", cmap="magma")
    ax.set_yticks(np.arange(len(heat_regions)))
    ax.set_yticklabels(heat_regions, fontsize=7)
    ax.set_xlabel("Time (s)")
    ax.set_title(f"{name}: top 30 region mean |robust z| heatmap")
    fig.colorbar(im, ax=ax, label="Mean |robust z|")
    fig.tight_layout()
    fig.savefig(out / "top_regions_heatmap.png", dpi=170)
    plt.close(fig)


def write_readme(name: str, out: Path, source_export: Path) -> None:
    text = f"""# TRIBE MNE Analysis: `{name}`

## How The Data Was Collected

The input data in this folder comes from saved TRIBE v2 inference outputs in `{source_export}`. TRIBE predicted cortical activity for one independent stimulus and saved a prediction matrix shaped `(time_seconds, fsaverage5_vertices)`. Each row is one predicted second of brain activity; each column is one cortical surface vertex. The first 10,242 vertices are left hemisphere and the next 10,242 are right hemisphere.

This analysis script converted that matrix into an MNE `SourceEstimate` with `subject=\"fsaverage5\"`, `tmin=0`, and `tstep=1.0`. It also computed robust z-scores over all vertex-time values so plots can distinguish broad low-amplitude signal from stronger localized activation. Named regions use Nilearn's fsaverage5-compatible surface Destrieux atlas, which maps directly onto the 10,242 vertices per hemisphere in the TRIBE output.

## Key Outputs

- `*_fsaverage5-lh.stc` and `*_fsaverage5-rh.stc`: MNE SourceEstimate files for loading the predicted cortical source activity in MNE-compatible tooling.
- `mne_analysis_summary.json`: Shape, timing, raw signal range, and global robust-z activation fractions.
- `region_activation_summary.csv`: Named Destrieux cortical regions ranked by mean absolute robust z-score and thresholded activation burden.
- `region_mean_abs_robust_z_timeseries.csv`: Per-region activation over time.
- `top_regions_bar.png`: The strongest named cortical regions by average activation magnitude.
- `top_regions_timeseries.png`: Time courses for the strongest regions.
- `top_regions_heatmap.png`: Region-by-time heatmap for the strongest regions.
- `global_timeseries.png`: Global raw signal, RMS signal, and fraction of cortex above robust-z thresholds over time.
- `signal_distributions.png`: Raw and robust-z value distributions, useful for spotting whether video scaling exaggerates whole-brain activation.
- `hemisphere_summary.png`: Left/right hemisphere activation and laterality over time.
- `top_vertices_heatmap.png`: Time course for the top 200 individual vertices by mean absolute robust z-score.
- `top_vertices.csv`: Vertex-level ranked table with hemisphere, vertex index, peak time, and peak values.
- `vertex_metric_summary.csv` and `vertex_metric_matrix_views.png`: Vertex-level summary metrics and compact matrix visualizations.

## Interpretation Notes

The activation videos were auto-scaled for visual contrast, which can make much of the brain appear active. Prefer `region_activation_summary.csv`, `top_regions_bar.png`, and `global_timeseries.png` for judging which regions show the strongest predicted responses. These are model predictions, not measured fMRI data.
"""
    (out / "README.md").write_text(text)


def write_export_readme(export_dir: Path, analysis_dir: Path) -> None:
    name = export_dir.name
    text = f"""# TRIBE Export: `{name}`

This folder contains raw outputs saved after TRIBE v2 inference for one independent stimulus.

## Files

- `predictions.npy`: Raw predicted cortical activity, shaped `(time_seconds, 20484)`.
- `predictions_compressed.npz`: Compressed copy of the same prediction matrix, with array key `preds`.
- `events.csv`: Event dataframe used to drive TRIBE feature extraction and prediction.
- `segments.pkl`: Pickled segment metadata from the original inference process. After a kernel restart these objects may not retain live event-store references, so they are less portable than `events.csv`.
- `metadata.json`: Basic shape and event-count metadata.
- `brain_activation_no_text.mp4`: Rendered activation-only video if available.

## Related MNE Analysis

Region-level interpretation and MNE SourceEstimate files are in `{analysis_dir}`.

The analysis uses the saved prediction matrix only; it does not rerun TRIBE inference.
"""
    (export_dir / "README.md").write_text(text)


def analyze_export(export_dir: Path, output_root: Path) -> None:
    name = export_dir.name
    out = output_root / name
    out.mkdir(parents=True, exist_ok=True)

    preds = load_predictions(export_dir).astype(np.float64, copy=False)
    stc = make_stc(preds)
    stc.save(out / f"{name}_fsaverage5", overwrite=True)

    z = robust_zscore(preds)
    np.savez_compressed(out / "predictions_robust_z.npz", robust_z=z.astype(np.float32))

    summary = {
        "name": name,
        "source_export": str(export_dir),
        "prediction_shape_time_by_vertices": list(preds.shape),
        "mne_stc_shape_vertices_by_time": list(stc.data.shape),
        "mne_subject": stc.subject,
        "tmin": float(stc.tmin),
        "tstep": float(stc.tstep),
        "raw_min": float(np.nanmin(preds)),
        "raw_max": float(np.nanmax(preds)),
        "raw_mean": float(np.nanmean(preds)),
        "raw_std": float(np.nanstd(preds)),
        "robust_z_fraction_abs_ge_1": float((np.abs(z) >= 1).mean()),
        "robust_z_fraction_abs_ge_2": float((np.abs(z) >= 2).mean()),
        "robust_z_fraction_abs_ge_3": float((np.abs(z) >= 3).mean()),
    }
    (out / "mne_analysis_summary.json").write_text(json.dumps(summary, indent=2))

    atlas = load_surface_atlas()

    save_global_timeseries(name, preds, z, out)
    save_distribution_plots(name, preds, z, out)
    save_vertex_heatmaps(name, preds, z, out)
    save_hemisphere_summary(name, preds, z, out)
    save_threshold_maps(name, preds, z, out)
    save_region_summaries(name, preds, z, out, atlas)
    write_readme(name, out, export_dir)
    write_export_readme(export_dir, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exports", type=Path, default=Path("tribe_exports"))
    parser.add_argument("--out", type=Path, default=Path("mne_tribe_analysis"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    export_dirs = sorted(
        p
        for p in args.exports.iterdir()
        if p.is_dir()
        and ((p / "predictions_compressed.npz").exists() or (p / "predictions.npy").exists())
    )
    if not export_dirs:
        raise FileNotFoundError(f"No TRIBE prediction exports found under {args.exports}")

    for export_dir in export_dirs:
        print(f"Analyzing {export_dir}")
        analyze_export(export_dir, args.out)

    (args.out / "README.md").write_text(
        "# MNE TRIBE Analysis\n\n"
        "This directory contains MNE SourceEstimate exports, robust-z diagnostics, "
        "and fsaverage5 Destrieux atlas region summaries for each completed TRIBE "
        "prediction export. Open each stimulus subfolder for detailed figures, "
        "tables, and README documentation.\n"
    )

    print(f"Wrote MNE analysis outputs to {args.out.resolve()}")


if __name__ == "__main__":
    main()
