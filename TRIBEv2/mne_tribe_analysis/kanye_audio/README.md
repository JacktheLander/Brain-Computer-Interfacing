# TRIBE MNE Analysis: `kanye_audio`

## How The Data Was Collected

The input data in this folder comes from saved TRIBE v2 inference outputs in `tribe_exports/kanye_audio`. TRIBE predicted cortical activity for one independent stimulus and saved a prediction matrix shaped `(time_seconds, fsaverage5_vertices)`. Each row is one predicted second of brain activity; each column is one cortical surface vertex. The first 10,242 vertices are left hemisphere and the next 10,242 are right hemisphere.

This analysis script converted that matrix into an MNE `SourceEstimate` with `subject="fsaverage5"`, `tmin=0`, and `tstep=1.0`. It also computed robust z-scores over all vertex-time values so plots can distinguish broad low-amplitude signal from stronger localized activation. Named regions use Nilearn's fsaverage5-compatible surface Destrieux atlas, which maps directly onto the 10,242 vertices per hemisphere in the TRIBE output.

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
