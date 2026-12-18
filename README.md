# Football Expected Goals (xG) with 360 Data

ML Zoomcamp capstone project: a model that estimates the probability that a football shot
becomes a goal, trained on StatsBomb open data and served as a web service.

**Live demo:** https://mlzoomcamp-capstone-football-xg.onrender.com
(free instance: the first request may take up to a minute)

## Problem description

Not every shot is equally likely to go in. A tap-in from 3 yards and a long-range attempt both
count as "one shot", but they are very different chances. **Expected goals (xG)** is the
probability that a shot becomes a goal, given its situation. Clubs, analysts and media use xG to
judge the quality of chances, independent of luck or finishing: a team that creates 2.5 xG but
scores once was unlucky, or finished poorly.

This project builds an xG model that answers: *given where and how a shot is taken, and where
the defenders and goalkeeper are, what is the probability of a goal?* The model is served as an
API: send a shot as JSON, get its xG back. It can be used to rate chances in a match, compare
players' finishing against their xG, or analyse team performance.

Besides the usual shot features (distance, angle, body part, situation), the model uses
**StatsBomb 360 data**: a freeze frame with the positions of all visible players at the moment
of the shot. This adds context such as defenders in the shooting lane and the goalkeeper's position.

## Data

[StatsBomb Open Data](https://github.com/statsbomb/open-data): all competitions with 360 data,
12 competitions, 477 matches and 12,272 shots (men's and women's tournaments, and partial club
seasons). Downloaded with `data/download_data.py` and committed as `data/shots.csv` (30 MB).

Data provided by StatsBomb, for non-commercial use.

**Preparation:**
- **Penalties removed** (408): shootouts don't count for the match result, and an in-match
  penalty is always the same situation, so it gets a fixed xG of **0.721** (the conversion rate
  of the 165 in-match penalties; StatsBomb uses 0.784, shootouts convert 0.663).
- 11,864 shots remain, of which **9.9% are goals**. Because of this imbalance, accuracy is
  misleading (always predicting "no goal" is 90% accurate), so models are evaluated with
  **ROC AUC** (ranking) and **log loss** (quality of the probabilities, the key metric for xG).

## Approach

All steps are in [`notebooks/notebook.ipynb`](notebooks/notebook.ipynb).

**EDA:** shot map and goal rate per zone, goal rate per feature, and feature importance
(mutual information). Distance and angle are by far the strongest features: shots from
0–3 yards convert 61%, beyond 20 yards only 2–5%.

**Features:**

| Base features | 360 features (from the freeze frame) |
|---|---|
| distance to goal, angle between the posts | defenders in the shooting cone |
| body part, play pattern, technique | distance to the nearest defender |
| first time, under pressure | defenders within 5 yards |
| | keeper distance to goal, keeper in the cone |

**Models:** logistic regression, random forest and XGBoost, each tuned on a validation set.
The data is split **by match** (60/20/20), so shots from one match never appear in both
train and test.

## Results

| Model (validation) | Base features | Base + 360 |
|---|---|---|
| Logistic regression | AUC 0.783, log loss 0.281 | **AUC 0.805, log loss 0.270** |
| Random forest | 0.770 / 0.287 | 0.796 / 0.275 |
| XGBoost | 0.784 / 0.280 | 0.800 / 0.272 |
| *StatsBomb xG (benchmark)* | *0.814 / 0.268* | |

**Final model: logistic regression on base + 360 features.** It scores best, and is the simplest
and best calibrated. The relation between distance/angle and goals is smooth, which logistic
regression models directly.

**Test set** (unseen matches): AUC 0.771, log loss 0.282, versus 0.754 / 0.290 with base features
only and 0.790 / 0.270 for StatsBomb xG. The 360 features close about 40% of the gap to
StatsBomb's professional model.

## Project structure

```
├── data/
│   ├── download_data.py      # downloads all StatsBomb shots with 360 data
│   └── shots.csv             # the downloaded data
├── notebooks/notebook.ipynb  # data preparation, EDA, model selection
├── features.py               # feature engineering, shared by training and the API
├── train.py                  # trains the final model and saves model.bin
├── model.bin                 # trained model + fixed penalty xG
├── predict.py                # FastAPI service
├── predict_test.py           # sends an example shot to the service
├── Dockerfile
├── requirements.txt          # all dependencies (notebook, training, service)
└── requirements-serve.txt    # only what the service needs (used by Docker)
```

## How to run

### 1. Set up the environment

Python 3.11. With venv:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda create -n football-xg python=3.11 -y
conda activate football-xg
pip install -r requirements.txt
```

### 2. Data (optional)

`data/shots.csv` is included. To download it again:

```bash
python data/download_data.py
```

### 3. Train the model

```bash
python train.py
```

Builds the features, trains the final model, prints the test score and saves `model.bin`.

### 4. Run the service locally

```bash
uvicorn predict:app --host 0.0.0.0 --port 9696
```

In a second terminal:

```bash
python predict_test.py
# {'xg': 0.0412, 'penalty': False}
```

Interactive docs: http://localhost:9696/docs

### 5. Run with Docker

```bash
docker build -t football-xg .
docker run --rm -p 9696:9696 football-xg
python predict_test.py
```

### 6. Cloud deployment

The service is deployed on [Render](https://render.com) from the Dockerfile in this repo:

**https://mlzoomcamp-capstone-football-xg.onrender.com** (opens the API docs)

```bash
python predict_test.py https://mlzoomcamp-capstone-football-xg.onrender.com/predict
```

To deploy it yourself: on Render, create a **Web Service** from this GitHub repo, choose
runtime **Docker** and the free plan. Render sets `$PORT`, which the Dockerfile uses.

![API docs](images/docs.png)
![Prediction from the cloud service](images/predict_test.png)

## API

`POST /predict` with a shot in StatsBomb coordinates (pitch 120 x 80, attacking towards x = 120).
Only `x` and `y` are required:

```json
{
  "x": 107.0, "y": 53.4,
  "shot_type": "Open Play",
  "shot_body_part": "Right Foot",
  "play_pattern": "Regular Play",
  "shot_technique": "Half Volley",
  "shot_first_time": false,
  "under_pressure": false,
  "freeze_frame": [
    {"x": 105.0, "y": 53.9, "teammate": false},
    {"x": 117.6, "y": 42.7, "teammate": false, "goalkeeper": true}
  ]
}
```

Response: `{"xg": 0.0412, "penalty": false}`. For `"shot_type": "Penalty"` the fixed penalty xG
is returned.

## Limitations

- The club data covers only part of a season, built around one team per competition
  (e.g. Leverkusen, Barcelona, PSG), which adds some bias.
- 165 in-match penalties is a small sample for the penalty xG.
- StatsBomb's model uses more data and features (e.g. ball height, pass type) and stays better.

## For reviewers

| Criterion | Where |
|---|---|
| Problem description | [Problem description](#problem-description) |
| EDA | `notebooks/notebook.ipynb`, section 3: shot map, goal rate per feature, 360 features, mutual information |
| Model training | notebook section 4: logistic regression (C), random forest (max_depth, min_samples_leaf), XGBoost (max_depth, learning_rate, n_estimators), with and without 360 features |
| Exporting notebook to script | `train.py` (+ `features.py`) |
| Reproducibility | data committed in `data/shots.csv`, download script in `data/download_data.py`, `train.py` reproduces the notebook's test score |
| Model deployment | `predict.py` (FastAPI) |
| Dependency and environment management | `requirements.txt` + [environment setup](#1-set-up-the-environment) |
| Containerization | `Dockerfile` + [Docker instructions](#5-run-with-docker) |
| Cloud deployment | [Render URL and screenshots](#6-cloud-deployment) |