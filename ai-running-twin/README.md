# AI Running Twin

Requires Python 3.9 - 3.12 and the supplied Garmin file at
`data/garmin/garmin_run_2026-10-23.csv`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download_data.py --workouts 200
python src/preprocess.py
python src/train.py --seed 42
python src/evaluate.py
python src/simulate_edge.py data/garmin/garmin_run_2026-10-23.csv
```

Headline result: 2.055 BPM mean absolute error for the 30 second adaptive
heart-rate forecast
