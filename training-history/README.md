# Historical training records

These CSV files were recovered from the point data embedded in the SVG stored in Git blob `7e272578fc4a51c13df71979c9941cdd8f32fee6`. They contain the steps and loss values shown by the chart, with the precision it retained. An empty cell means the chart had no sample for that metric at that step. The chart did not store elapsed time, learning rate, or validation loss across all positions.

The chart records last-position validation loss. Training loss covers the last position in SLM5 and all positions in later architectures. Runs may use different corpora, tokenizers and validation sets.

The archived `tspre-9-3combined.csv` is from the earlier combined run at context 256. The original CSV for the retained lil-Shakespeare run at context 128 is in `models/lil-Shakespeare.csv`. The interactive chart uses that original CSV for the combined architecture.
