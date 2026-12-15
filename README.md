# LOS Intelligence: Hospital Length-of-Stay Dashboard

A multi-page Plotly Dash app built on the two final models from `Milestone_5_final.ipynb`:

| Predicts | Model | Test result |
|---|---|---|
| Length of stay (days) | CatBoost (800 iterations, depth 7, lr 0.1, L2 4) | MAE 0.29 days, R² 0.973 |
| Overstay (6+ days) | LightGBM (300 trees, 31 leaves, lr 0.1) | catches 99.2% of overstays, 89.6% of flags correct |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                                           # open http://127.0.0.1:8050
```

The trained models and data are included, so the app starts straight away. To retrain from scratch, which takes about 15–60 seconds:

```bash
python train.py
```

## Pages

| Page | What it does |
|---|---|
| **Command Center** | KPIs, a daily bed census by facility, facility comparison, LOS distribution and the readmission effect. Filter by facility and month. |
| **Data Explorer** | Filter by facility, gender, readmissions, conditions and outcome. Tabs cover distributions, condition impact, feature relationships and correlations, plus a searchable record table with CSV export. |
| **Live Admissions** | A real-time feed. Patients arrive every 1.5 s and both models score each one on arrival. Shows status badges, discharge-planning alerts with the top 3 reasons, a risk stream, bed demand (predicted against actual), and model monitoring. Monitoring covers running accuracy as patients are discharged and PSI drift checks. A **Readmission surge** scenario shows the drift alarm firing. |
| **Risk Calculator** | Enter a patient to get the predicted stay, the overstay probability and a recommendation. A SHAP waterfall explains the prediction, and a what-if sweep shows how any one factor changes it. "Random real patient" also shows the real outcome. |
| **Batch Scoring** | Upload a CSV in the `LengthOfStay.csv` format (up to 50k rows). Every row is scored, ranked by risk and given reasons, and you can download the results. If the file has `lengthofstay`, you also get an accuracy check. A sample file and a template are built in. |
| **Model Performance** | Regression accuracy, a confusion matrix, ROC and PR curves, and a cut-off slider. Also an error analysis by true stay, a fairness check by facility, gender and readmissions, the notebook's model comparisons, and SHAP drivers. |
| **Business Value** | The notebook's dollar model with every assumption on a slider: bed-day cost, days saved, plan cost, volume and cut-off. Shows net value, beds freed, the profit curve, the strategy comparison and a sensitivity heatmap. |

## Real-time prediction API

The app also serves JSON endpoints, so other systems (an EHR, an admissions form) can get predictions as patients are admitted:

```bash
curl http://127.0.0.1:8050/api/health

curl -X POST http://127.0.0.1:8050/api/predict -H "Content-Type: application/json" -d '{
  "eid": 1, "facid": "E", "gender": "M", "rcount": "4", "secondarydiagnosisnonicd9": 2,
  "dialysisrenalendstage": 0, "asthma": 0, "irondef": 1, "pneum": 0, "substancedependence": 0,
  "psychologicaldisordermajor": 1, "depress": 0, "psychother": 0, "fibrosisandother": 0,
  "malnutrition": 0, "hemo": 1, "hematocrit": 9.1, "neutrophils": 12.3, "sodium": 137,
  "glucose": 150, "bloodureanitro": 25, "creatinine": 1.2, "bmi": 30, "pulse": 80, "respiration": 6.5}'
```

The endpoint returns `predicted_los_days`, `overstay_probability`, `flag_overstay`, `risk_level` and `top_reasons`. Send a JSON list to score several patients in one call.

## Booth slideshow

`booth/LOS_Booth_Slides.html` is a standalone, full-screen slideshow for an event booth, separate from the app. It has four auto-rotating slides (the problem, the models, the impact, the live demo) and a LinkedIn QR code. Open it in any browser; it needs no internet or server. Press **F** (or double-click) for full screen, **← →** to change slide and **Space** to pause. The numbers are written into the file from the current models, so it doesn't update if you retrain.

## Project layout

```
app.py              Dash app shell, sidebar, JSON API
train.py            Rebuilds both models + artifacts (same cleaning, seed, split, settings as the notebook)
src/core.py         Feature definitions, cleaning, scoring, SHAP explanations (shared by app and training)
src/data.py         Data loaded once at start-up (admissions, stored predictions, census, replay pool)
src/theme.py        Colours, Plotly template, layout components
pages/*.py          One file per page
assets/             CSS, plus the bundled Bootstrap, icons and Inter font, so the app works offline
booth/              Standalone booth slideshow (single HTML file)
data/               LengthOfStay.csv (Microsoft synthetic hospital dataset, 100k admissions, 2012)
models/             catboost_los.cbm, lightgbm_overstay.txt (native formats, portable across versions)
artifacts/          meta.json (metrics, cut-off), predictions, SHAP samples
```

## Notes

- **Same pipeline as the notebook.** `train.py` uses the same cleaning (5+ becomes 5, negative glucose dropped), the same seeded 70/15/15 splits, the same hyper-parameters and the same cut-off rule: best F2 on validation with precision of at least 0.65. On this run the rule picked **0.19**, against 0.21 in the notebook. Both are on the flat top of the F2 curve, and the test metrics agree to within 0.01. You can try other cut-offs on the Model Performance and Business Value pages.
- **The live feed is a replay.** It streams 2012 admissions that *neither* model was trained on (about 9,000 patients), in arrival order, starting 1 March 2012 with four weeks of history. Each prediction is computed live when the patient arrives. Outcomes count toward the accuracy tiles only once the discharge date has passed on the simulated clock. To connect real admissions, replace `LiveState.advance` in `pages/live.py` with a read from your admissions source.
- **SHAP** comes from CatBoost's and LightGBM's built-in TreeSHAP, so the `shap` package isn't needed.
- **Deploying:** `gunicorn app:server -w 1 --threads 8`. Use a single worker, because the live feed keeps its per-viewer state in memory.
- **The data is synthetic.** It's Microsoft's sample hospital dataset, not real patients, so real-world accuracy will be lower than these numbers.
