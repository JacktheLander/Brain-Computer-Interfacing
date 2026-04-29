# TRIBE Export: `kanye_audio`

This folder contains raw outputs saved after TRIBE v2 inference for one independent stimulus.

## Files

- `predictions.npy`: Raw predicted cortical activity, shaped `(time_seconds, 20484)`.
- `predictions_compressed.npz`: Compressed copy of the same prediction matrix, with array key `preds`.
- `events.csv`: Event dataframe used to drive TRIBE feature extraction and prediction.
- `segments.pkl`: Pickled segment metadata from the original inference process. After a kernel restart these objects may not retain live event-store references, so they are less portable than `events.csv`.
- `metadata.json`: Basic shape and event-count metadata.
- `brain_activation_no_text.mp4`: Rendered activation-only video if available.

## Related MNE Analysis

Region-level interpretation and MNE SourceEstimate files are in `mne_tribe_analysis/kanye_audio`.

The analysis uses the saved prediction matrix only; it does not rerun TRIBE inference.
