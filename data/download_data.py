"""Download all shots from StatsBomb open data competitions that have 360 data.

Data source: StatsBomb Open Data (https://github.com/statsbomb/open-data),
for non-commercial use only.
"""
import json
import warnings
from pathlib import Path

import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")   # statsbombpy warns about using open data without credentials

OUT_PATH = Path(__file__).parent / "shots.csv"
COLUMNS = [
    "id", "match_id", "competition", "period", "minute", "team", "player",
    "location", "play_pattern", "under_pressure",
    "shot_type", "shot_body_part", "shot_technique", "shot_first_time",
    "shot_freeze_frame", "shot_statsbomb_xg", "shot_outcome",
]


def to_json(value):
    """Store lists (locations, freeze frames) as JSON text so they survive the CSV."""
    return json.dumps(value) if isinstance(value, list) else None


def main():
    comps = sb.competitions()
    comps = comps[comps["match_available_360"].notna()]   # only competitions with 360 data

    shots = []
    for _, c in comps.iterrows():
        name = f"{c.competition_name} {c.season_name}"
        matches = sb.matches(competition_id=c.competition_id, season_id=c.season_id)
        for match_id in matches["match_id"]:
            events = sb.events(match_id=match_id)
            match_shots = events[events["type"] == "Shot"].copy()
            match_shots["competition"] = name
            shots.append(match_shots.reindex(columns=COLUMNS))   # same columns for every match
        print(f"{name}: {len(matches)} matches")

    df = pd.concat(shots, ignore_index=True)
    df["location"] = df["location"].apply(to_json)
    df["shot_freeze_frame"] = df["shot_freeze_frame"].apply(to_json)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} shots from {df['match_id'].nunique()} matches to {OUT_PATH}")


if __name__ == "__main__":
    main()