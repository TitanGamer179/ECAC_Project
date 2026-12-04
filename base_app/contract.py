"""Load the student pipeline and call it. This module never fits a model.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parent
STUDENT_PATH = APP_DIR / "student_pipeline.py"

METADATA_FIELDS = ["Artist", "Title", "Duration", "ActualYear", "Year", "LowestYear", "Genres", "Styles"]
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
TYPE_FIELDS = "Type the fields"

_CACHE: dict = {"mtime_ns": None, "module": None}


def clean_metadata(fields: dict | None) -> dict[str, str]:
    """Keep raw strings. A blank value is an absent key, not a number."""
    cleaned: dict[str, str] = {}
    for key, value in (fields or {}).items():
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        text = value if isinstance(value, str) else str(value)
        if text.strip() == "":
            continue
        cleaned[str(key)] = text
    return cleaned


def quadrant_text(result: dict) -> str:
    if "quadrant" not in result:
        return "not returned"
    value = result["quadrant"]
    if value is None:
        return "None"
    return str(value)


def probability_dict(value) -> dict[str, float] | None:
    """One probability per quadrant, rounded to two decimals, in quadrant order."""
    if not isinstance(value, dict):
        return None
    rounded: dict[str, float] = {}
    for name in QUADRANTS:
        if name not in value:
            continue
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            continue
        rounded[name] = round(float(number), 2)
    return rounded


def receipt(metadata: dict, audio_path, lyrics_path, cover_path, labels=None) -> tuple[list[dict], list[str]]:
    """Which inputs were sent, and which were not. labels override file names."""
    labels = labels or {}
    supplied = []
    absent = []
    paths = (
        ("audio file", audio_path),
        ("lyrics file", lyrics_path),
        ("cover image", cover_path),
    )
    for name, path in paths:
        if path is None:
            absent.append(name)
        else:
            supplied.append({"input": name, "value": labels.get(name, Path(path).name)})
    for field in METADATA_FIELDS:
        if field in metadata:
            supplied.append({"input": field, "value": metadata[field]})
        else:
            absent.append(field)
    return supplied, absent


def load_examples() -> pd.DataFrame:
    """Songs a person can drop into the form, from metadata.csv.

    Quadrant is removed. The page shows Artist, Title, Duration and Year.
    The other columns stay on the row so a chosen song can be sent in full.
    """
    import student_pipeline

    path = student_pipeline.METADATA_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"metadata.csv was not found at {path}. "
            "Keep the dataset folder next to base_app, as described in README.md."
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [field for field in METADATA_FIELDS if field not in frame.columns]
    if missing:
        raise ValueError(f"metadata.csv is missing {', '.join(missing)}")
    songs = frame.drop(columns=["Quadrant"], errors="ignore")
    if "Quadrant" in songs.columns:
        raise ValueError("The observation menu must not include Quadrant")
    return songs


def prediction_metadata(record: dict | None, fields: dict | None) -> dict[str, str]:
    """Chosen song, then the four form fields. Quadrant is never included.

    A form field replaces the same column from the song. A blank form field
    removes that column. Other columns stay with the chosen song.
    """
    sent = {}
    for key, value in (record or {}).items():
        if str(key) == "Quadrant":
            continue
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass
        text = value if isinstance(value, str) else str(value)
        if text.strip() == "":
            continue
        sent[str(key)] = text
    sent.pop("Quadrant", None)
    typed = clean_metadata(fields)
    for field in METADATA_FIELDS:
        if field in typed:
            sent[field] = typed[field]
        else:
            sent.pop(field, None)
    return sent


def observation_labels(frame: pd.DataFrame) -> list[str]:
    """One label per row. Repeated artist and title pairs are numbered."""
    bases = []
    for position, record in enumerate(frame.to_dict(orient="records"), start=1):
        artist = str(record.get("Artist", "")).strip()
        title = str(record.get("Title", "")).strip()
        if artist and title:
            bases.append(f"{artist} — {title}")
        elif artist or title:
            bases.append(artist or title)
        else:
            bases.append(f"row {position}")
    counts: dict[str, int] = {}
    for base in bases:
        counts[base] = counts.get(base, 0) + 1
    seen: dict[str, int] = {}
    labels = []
    for base in bases:
        if counts[base] == 1:
            labels.append(base)
            continue
        seen[base] = seen.get(base, 0) + 1
        labels.append(f"{base} ({seen[base]})")
    return labels


def load_student():
    """Import student_pipeline.py again when the file changes."""
    mtime_ns = STUDENT_PATH.stat().st_mtime_ns
    if _CACHE["module"] is not None and _CACHE["mtime_ns"] == mtime_ns:
        return _CACHE["module"]
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    spec = importlib.util.spec_from_file_location("student_pipeline", STUDENT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {STUDENT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["student_pipeline"] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "predict", None)):
        raise AttributeError("student_pipeline.py must define a predict function")
    _CACHE["module"] = module
    _CACHE["mtime_ns"] = mtime_ns
    return module


def predict(metadata: dict, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """Call the student function. metadata is copied; paths are passed through."""
    student = load_student()
    sent = clean_metadata(metadata)
    result = student.predict(sent, audio_path=audio_path, lyrics_path=lyrics_path, cover_path=cover_path)
    if not isinstance(result, dict):
        raise TypeError("predict must return a dict with quadrant and probabilities")
    return result
