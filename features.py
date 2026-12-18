"""Feature engineering for the xG model, shared by train.py and predict.py."""
import json

import numpy as np

# Pitch geometry (StatsBomb coordinates: 120 x 80, goal at x = 120 between y = 36 and y = 44)
GOAL_WIDTH = 8
POST_LEFT, POST_RIGHT, GOAL_CENTRE = (120, 36), (120, 44), (120, 40)

BASE_FEATURES = ["distance", "angle", "shot_body_part", "play_pattern", "shot_technique",
                 "shot_first_time", "under_pressure"]
FF_FEATURES = ["n_defenders_in_cone", "nearest_defender", "n_defenders_close",
               "gk_distance_to_goal", "gk_in_cone"]
ALL_FEATURES = BASE_FEATURES + FF_FEATURES


def distance_and_angle(x, y):
    """Distance to the goal centre, and the angle between the posts as seen from the shot.
    Works for single values and for pandas columns."""
    dx = 120 - x
    dy = np.abs(y - 40)
    distance = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2) ** 2))
    return distance, np.clip(angle, 0, None)   # shots just behind the goal line -> angle 0


def in_triangle(p, a, b, c):
    """True if point p lies inside triangle a-b-c (shooter + two posts = the shooting cone)."""
    def side(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = side(p, a, b), side(p, b, c), side(p, c, a)
    return not (min(d1, d2, d3) < 0 and max(d1, d2, d3) > 0)


def freeze_frame_features(shooter, players):
    """Summarize the players around a shot into five numbers.
    players: list of {"location": [x, y], "teammate": bool, "goalkeeper": bool}."""
    opponents = [p for p in players if not p["teammate"]]   # teammates don't block the shot
    keepers = [p["location"] for p in opponents if p["goalkeeper"]]
    defenders = [p["location"] for p in opponents if not p["goalkeeper"]]

    dists = [np.hypot(d[0] - shooter[0], d[1] - shooter[1]) for d in defenders]
    gk = keepers[0] if keepers else GOAL_CENTRE   # keeper not visible -> assume he is on his line

    return {
        "n_defenders_in_cone": sum(in_triangle(d, shooter, POST_LEFT, POST_RIGHT) for d in defenders),
        "nearest_defender": min(dists) if dists else 30,   # nobody visible nearby -> far away
        "n_defenders_close": sum(d < 5 for d in dists),
        "gk_distance_to_goal": float(np.hypot(gk[0] - GOAL_CENTRE[0], gk[1] - GOAL_CENTRE[1])),
        "gk_in_cone": int(in_triangle(gk, shooter, POST_LEFT, POST_RIGHT)),
    }


def statsbomb_players(freeze_frame_json):
    """Convert a StatsBomb freeze frame (JSON text) to the simple player format used above."""
    return [{"location": p["location"], "teammate": p["teammate"],
             "goalkeeper": p["position"]["name"] == "Goalkeeper"}
            for p in json.loads(freeze_frame_json)]