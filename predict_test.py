"""Send an example shot to the xG service. Start the service first (see predict.py)."""
import sys

import requests

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696/predict"

# First shot in the data: Borja Iglesias (Leverkusen), half volley from (107.0, 53.4)
shot = {
    "x": 107.0, "y": 53.4,
    "shot_body_part": "Right Foot", "play_pattern": "Regular Play", "shot_technique": "Half Volley",
    "freeze_frame": [
        {"x": 88.8, "y": 54.6, "teammate": True},
        {"x": 88.9, "y": 57.6, "teammate": False},
        {"x": 91.1, "y": 49.8, "teammate": False},
        {"x": 105.0, "y": 53.9, "teammate": False},
        {"x": 103.6, "y": 51.7, "teammate": False},
        {"x": 107.7, "y": 47.4, "teammate": False},
        {"x": 101.4, "y": 55.4, "teammate": True},
        {"x": 98.8, "y": 35.4, "teammate": False},
        {"x": 97.5, "y": 37.0, "teammate": True},
        {"x": 117.6, "y": 42.7, "teammate": False, "goalkeeper": True},
    ],
}

response = requests.post(url, json=shot, timeout=90)
print(response.json())   # StatsBomb xG for this shot: 0.085