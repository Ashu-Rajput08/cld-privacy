"""Reviewed Maskara context patterns, excluding all annotated values."""
import csv
from functools import lru_cache
from pathlib import Path
import re

TABLE = Path(__file__).resolve().parents[1] / "data/maskara_languages.csv"


def context(row):
    text = row["text"]
    for span in reversed(row["entities"]):
        text = text[:span["start"]] + " " + text[span["end"]:]
    if re.search(r"[\u0900-\u097f]", text):
        raise ValueError("New Devanagari context requires language review")
    return " ".join(w for w in re.findall("[a-z]+", text.casefold())
                    if w not in {"mr","mrs","ms","dr"})


@lru_cache(maxsize=1)
def reviewed():
    with TABLE.open(encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    result = {r["pattern"]: r for r in entries}
    if len(result) != len(entries):
        raise ValueError("Duplicate reviewed pattern")
    return result


def language(row):
    key = context(row)
    if key not in reviewed():
        raise ValueError("Unreviewed Maskara context. Check the source revision and review new forms.")
    return reviewed()[key]["language"]
