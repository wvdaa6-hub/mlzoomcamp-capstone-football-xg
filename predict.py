"""FastAPI service that returns the expected goals (xG) of a shot.

Run locally: uvicorn predict:app --host 0.0.0.0 --port 9696
"""
import pickle
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from features import distance_and_angle, freeze_frame_features

# Load the trained model, its feature list and the fixed penalty xG once, at startup
with open(Path(__file__).parent / "model.bin", "rb") as f:
    artifact = pickle.load(f)
model, PENALTY_XG = artifact["model"], artifact["penalty_xg"]


class Player(BaseModel):
    """A player visible around the shot (the freeze frame), in StatsBomb coordinates."""
    x: float = Field(ge=0, le=120)
    y: float = Field(ge=0, le=80)
    teammate: bool
    goalkeeper: bool = False


class Shot(BaseModel):
    """A shot: location (pitch 120 x 80, attacking towards x = 120), context and nearby players."""
    x: float = Field(ge=0, le=120)
    y: float = Field(ge=0, le=80)
    shot_type: str = "Open Play"          # "Penalty" returns the fixed penalty xG
    shot_body_part: str = "Right Foot"
    play_pattern: str = "Regular Play"
    shot_technique: str = "Normal"
    shot_first_time: bool = False
    under_pressure: bool = False
    freeze_frame: list[Player] = []       # empty -> no defenders nearby, keeper on his line


app = FastAPI(title="Football xG", description="Expected goals model trained on StatsBomb open data")


@app.get("/", include_in_schema=False)
def root():
    """Redirect the root URL to the interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(shot: Shot):
    # Penalties are always the same situation -> fixed xG from the training data
    if shot.shot_type == "Penalty":
        return {"xg": PENALTY_XG, "penalty": True}

    # Same features as in training (features.py)
    distance, angle = distance_and_angle(shot.x, shot.y)
    players = [{"location": [p.x, p.y], "teammate": p.teammate, "goalkeeper": p.goalkeeper}
               for p in shot.freeze_frame]
    features = {
        "distance": float(distance),
        "angle": float(angle),
        "shot_body_part": shot.shot_body_part,
        "play_pattern": shot.play_pattern,
        "shot_technique": shot.shot_technique,
        "shot_first_time": shot.shot_first_time,
        "under_pressure": shot.under_pressure,
        **freeze_frame_features((shot.x, shot.y), players),
    }
    xg = float(model.predict_proba([features])[0, 1])
    return {"xg": round(xg, 4), "penalty": False}