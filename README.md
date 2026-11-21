# RailPulse - Railway Intelligence and Predictive Delay Analysis

Streamlit app + Random Forest model that predicts the arrival delay at the **upcoming** stations of a train
from its last recorded position. Scheduled, actual and predicted values are always labelled separately.

## Honest scope

* Data: historical running records (Hugging Face), **7-10 Oct 2026 only** (the last day is partial).
  No yearly/seasonal pattern can be learned or claimed.
* "Historical replay" re-plays a past journey; it is **not** live. Live-style prediction only uses CSV data an admin uploads.
* If a train's current delay is not recorded, RailPulse says a reliable prediction cannot be made. It never fills it in.
* Weather: archive weather is used for training/replay. Live use needs Open-Meteo forecasts; if they are unavailable the
  weather stays *missing* (flagged), never estimated. In evaluation the weather features gave no measurable benefit.
* Holiday logic and `holiday_calendar.csv` are kept for the future, but the calendar is empty, so the feature is OFF
  (`USE_HOLIDAY_FEATURE = False` in `src/utils/config.py`).

## Windows setup (PowerShell, project root)

```powershell
cd path\to\RailPulse
python -m venv .venv            # skip if you already have your venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1) tests
python -m pytest -q

# 2) run the app (creates data\processed\railway_clean.parquet automatically on first start if missing)
streamlit run app/dashboard.py
```

Optional pipeline steps (outputs are already included in this package):

```powershell
python -m src.data_preprocessing      # cleaning + reports/data_quality_report.json
python -m src.feature_engineering     # stop-level features
python -m src.model_training          # date-wise evaluation + final model (backs up the old model first, ~10-20 min)
python -m src.predict --train 13352 --date 2026-10-07 --as-of-seq 5   # replay one journey in the terminal
```

If `pip` complains about PowerShell scripts being blocked: `Set-ExecutionPolicy -Scope Process Bypass`.
The model was trained with scikit-learn 1.9.1, which `requirements.txt` pins (other versions may warn or fail on load).

## Admin login (operational CSV upload)

Credentials come only from environment variables (no passwords in code).

```powershell
python -m src.services.data_update_service --hash-password      # prints a salted PBKDF2 hash
$env:RAILPULSE_ADMIN_USER = "railadmin"
$env:RAILPULSE_ADMIN_PASSWORD_HASH = '<paste the hash here>'     # keep the single quotes
streamlit run app/dashboard.py
```

Or copy `.env.example` to `.env` and fill it in. Without these variables the Admin page stays locked.

### Operational CSV format

Template: `data/templates/operational_template.csv` (also downloadable on the Admin page).
Required: `train_number, train_name, start_date, station_code, station_name, seq, scheduled_arrival, actual_arrival,
scheduled_departure, actual_departure, status, data_updated_at`. Optional: `category, remarks`.
Times without a time zone are read as IST. Uploads are validated (missing columns, bad keys, future actual times,
duplicates - newest `data_updated_at` wins), stored in `data/uploads/operational_data/` (separate from historical
data), and the previous store is backed up before any change.

## Using the app

1. **Check Your Train** -> choose *Historical replay* or *Operational data* -> search train -> pick the date.
2. **Analyse Train**: route delay line chart, scheduled-vs-actual timeline, date-wise historical station chart.
3. **Predict Delay**: Graph 1 (scheduled vs predicted arrival) and Graph 2 (predicted delay progression), alert flags
   (observed conditions are shown separately from *possible* factors - never as confirmed causes).
   In replay you choose the "last known station"; everything recorded after it is hidden from the model.
4. **Reports**: evaluation vs carry-forward, horizon table, feature importance, data quality.

## Model and evaluation (see `reports/model_evaluation.json`)

Target: change in delay between the current and next scheduled stop (predicted next delay = current delay + change).
Date-wise rolling-origin test: for each test day the model is trained only on earlier days; the carry-forward
baseline (next delay = current delay) is scored on the identical rows.

| Method | MAE (min) | RMSE (min) | R2 |
|---|---|---|---|
| v2 model (delta target) | 9.83 | 17.67 | 0.967 |
| Carry-forward baseline | 11.95 | 20.61 | 0.954 |
| v2 without weather | 9.81 | 17.66 | 0.967 |

MAE improvement over carry-forward: 2.12 min (95% bootstrap interval 2.03-2.21). This covers three test days only
and must not be generalised. Later stations (chained predictions) are less accurate - see `reports/horizon_evaluation.csv`.

## Project layout

```
app/            dashboard.py  components.py  styles.py
src/            data_preprocessing.py feature_engineering.py model_training.py predict.py (+ original eda/fetch_weather/map_station_states)
src/services/   train_ route_ weather_ prediction_ data_update_ service.py
src/analytics/  historical_analysis.py delay_analysis.py
src/utils/      config.py helpers.py features.py
models/         railpulse_model.pkl (v2)  railpulse_model_v1.pkl (original)  model_metadata.json
data/           raw/ (untouched)  processed/  templates/  uploads/operational_data/
reports/        evaluation, importance, data quality, predictions
backups/        every file replaced during the work
tests/          test_data.py test_prediction.py test_integration.py
```
