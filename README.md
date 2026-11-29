[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/AbralDevv/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/AbralDevv/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the **make.fun** `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08` competition ($20 winner-takes-all).

`main.py` (Python 3.13, standard library only) reads an irregularly sampled vibration series and classifies its underlying trend while estimating the onset of any lasting or temporary change:

- `sustained_rise` — baseline keeps rising through the end
- `step_stable` — baseline moves to a persistent higher plateau
- `spike_recovery` — multi-reading, multi-day elevation that recovers toward the earlier baseline
- `no_change` — baseline essentially unchanged (temporary effects alone do not count)
- `insufficient_data` — too few active readings / too short a span / only a tiny elevated tail (rules A–C of the brief)

## How to run

```bash
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Each `.in` file holds one UTF-8 JSON line with `timestamps` and `values` (equal-length arrays); `main.py` writes one JSON line `{"label": ..., "onset_time": ...}` per case to the matching `.out` file. Fully deterministic: two runs on the same input produce byte-identical output.
