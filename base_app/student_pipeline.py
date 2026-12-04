"""Final ECAC MER deployment pipeline for the Streamlit application.

Implements the winning model selected strictly by 5-fold Artist-Disjoint CV in
Sections 10-14 (leitura.py):
  - Representations: frozen official pre-trained embeddings via ecac_extractors
      * Audio:  PANNs CNN14 (32 kHz, 3x10s log-mel windows, mean 2048D)
      * Lyrics: all-MiniLM-L6-v2 (mode="chunks", L2-normalized weighted mean 384D)
      * Covers: ResNet-50 IMAGENET1K_V2 (RGB 232->224 center crop, GAP 2048D)
      * Metadata: excluded from model input (the pure learned content model beat
        engineered and combined representations in Exp 3, and avoids cold-start
        degradation on brand-new songs without AllMusic catalogue entries).
  - Preprocessing (fitted inside train() only):
      * Exact duplicate rows and 8 cross-boundary/internal duplicate training
        recordings identified in Section 4.1 are excluded from training.
      * Block-wise median imputation + z-score standardization + 1/sqrt(d_b)
        block weighting (PreparadorMultimodal).
  - Dimensionality reduction (fitted inside train() only):
      * Shrinkage LDA (Ledoit-Wolf, d=3, exact Woodbury-Lanczos solver matching
        sklearn LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")).
  - Classifier (fitted inside train() only):
      * Distance-weighted Euclidean kNN with k=15 (untreated prior, winner of
        Exp 5 over SMOTE and balanced voting).

Training reads ONLY the tables and media folders under the dataset directory
(never truth/, merge_original/, or av_values.csv, and never test_songs.csv).
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import linalg as scipy_linalg
from scipy.sparse.linalg import LinearOperator, eigsh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

QUADRANTS = ("Q1", "Q2", "Q3", "Q4")
SEED = 42
K = 15
METRIC = "euclidean"
WEIGHTS = "distance"
LDA_DIM = 3

AUDIO_DIM = 2048
LYRICS_DIM = 384
COVER_DIM = 2048

AUDIO_COLS = [f"panns_{i:04d}" for i in range(AUDIO_DIM)]
LYRICS_COLS = [f"sbert_{i:03d}" for i in range(LYRICS_DIM)]
COVER_COLS = [f"resnet_{i:04d}" for i in range(COVER_DIM)]

AUDIO_CACHE_NAME = "panns_cnn14_32k_v1"
LYRICS_CACHE_NAME = "minilm_l6_v2_chunks_v1"
COVER_CACHE_NAME = "resnet50_imagenet1k_v2_v1"

# 7 cross-boundary duplicate/remix counterparts + 1 byte-identical internal
# training duplicate identified in Section 4.1 (removed from training only;
# test_songs.csv is never touched).
_DROP_DUPLICATE_TRAIN_IDS = {
    "MT0000271454",
    "MT0001134958",
    "MT0001284282",
    "MT0002294387",
    "MT0003503243",
    "MT0007132421",
    "MT0011957429",
    "A114-120",
}

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# Support both official layout (app_project/base_app next to app_project/dataset)
# and in-repository layout (ECAC_Project/base_app inside ECAC_Project/).
_OFFICIAL_DATASET = _HERE.parent / "dataset"
if (_OFFICIAL_DATASET / "build" / "MERGE_ECAC" / "merge_ecac" / "metadata.csv").is_file():
    _DATASET = _OFFICIAL_DATASET
    _TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
    _MEDIA = _DATASET / "dataset"
else:
    _DATASET = _HERE.parent
    _TABLES = _DATASET / "build" / "MERGE_ECAC" / "merge_ecac"
    _MEDIA = _DATASET / "dataset"

METADATA_CSV = _TABLES / "metadata.csv"
TEST_CSV = _TABLES / "test_songs.csv"
AUDIO_DIR = _MEDIA / "audio"
LYRICS_DIR = _MEDIA / "lyrics"
COVERS_DIR = _MEDIA / "album_covers"
MODEL_PATH = _HERE / "model.joblib"
_CACHE_DIR = _HERE / "cache"

_EXPECTED_TREE = """\
app_project/
  base_app/
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/
    dataset/lyrics/
    dataset/album_covers/
"""

_EMBEDDERS: dict = {"audio": None, "lyrics": None, "cover": None}
_MODEL_CACHE: dict = {"path": None, "mtime_ns": None, "bundle": None}


def _models_folder() -> str | None:
    return os.environ.get("ECAC_MODELS_DIR") or None


def _get_audio_embedder():
    if _EMBEDDERS["audio"] is None:
        from ecac_extractors import AudioEmbedder

        _EMBEDDERS["audio"] = AudioEmbedder(models_folder=_models_folder())
    return _EMBEDDERS["audio"]


def _get_lyrics_embedder():
    if _EMBEDDERS["lyrics"] is None:
        from ecac_extractors import LyricsEmbedder

        _EMBEDDERS["lyrics"] = LyricsEmbedder(models_folder=_models_folder(), mode="chunks")
    return _EMBEDDERS["lyrics"]


def _get_cover_embedder():
    if _EMBEDDERS["cover"] is None:
        from ecac_extractors import CoverEmbedder

        _EMBEDDERS["cover"] = CoverEmbedder(models_folder=_models_folder())
    return _EMBEDDERS["cover"]


def _require_dataset(metadata_csv: Path, test_csv: Path) -> None:
    """Stop with the expected tree when a folder the app needs was moved."""
    required = [metadata_csv, test_csv, AUDIO_DIR, LYRICS_DIR, COVERS_DIR]
    missing = [path for path in required if not path.exists()]
    if not missing:
        return
    lines = "\n".join(f"  {path}" for path in missing)
    raise FileNotFoundError(
        "The dataset is not where this app expects it.\n"
        f"Missing:\n{lines}\n"
        "Keep this layout, with dataset next to base_app:\n"
        f"{_EXPECTED_TREE}"
    )


def _find_media(folder: Path, song_id, suffix: str) -> Path | None:
    """File for this song id under Q1, Q2, Q3 or Q4, or None when there is none."""
    song_id = "" if song_id is None else str(song_id).strip()
    if song_id == "":
        return None
    for quadrant in QUADRANTS:
        path = folder / quadrant / f"{song_id}{suffix}"
        if path.is_file():
            return path
    return None


def cached_vector(path, compute, cache_name: str) -> np.ndarray:
    """Vector for this file. Computed once per ``cache_name`` and file contents."""
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(cache_name.encode("utf-8"))
    digest.update(b"\0")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    folder = _CACHE_DIR / _cache_folder(cache_name)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / f"{digest.hexdigest()}.npy"
    if stored.is_file():
        return np.load(stored)
    vector = np.asarray(compute(path), dtype=np.float32).reshape(-1)
    np.save(stored, vector)
    return vector


def _cache_folder(cache_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in cache_name.strip())
    return cleaned or "embedding"


# === STUDENT: metadata features ===
def metadata_features(metadata: dict | None) -> dict:
    """Unused in the final winning pipeline (pure learned audio+lyrics+cover).

    Excluding catalogue metadata (AllMusic Genres, Styles, Years, etc.) was
    empirically selected by Experiment 3 (learned LDA 72.29% >= both LDA 72.00%)
    and ensures zero cold-start degradation for brand-new songs without
    catalogue records.
    """
    del metadata
    return {}


# === STUDENT: audio features (PANNs CNN14, 2048D) ===
def audio_features(audio_path=None) -> dict:
    """Extract 2048D PANNs CNN14 audio embedding (NaN vector if absent/unreadable)."""
    if audio_path is None:
        return {col: float("nan") for col in AUDIO_COLS}
    try:
        vec = cached_vector(
            audio_path,
            lambda p: _get_audio_embedder().embed_file(str(p))["mean"].astype(np.float32),
            AUDIO_CACHE_NAME,
        )
        if vec.shape[0] != AUDIO_DIM:
            return {col: float("nan") for col in AUDIO_COLS}
        return {col: float(val) for col, val in zip(AUDIO_COLS, vec.astype(np.float32))}
    except Exception:
        return {col: float("nan") for col in AUDIO_COLS}


# === STUDENT: lyric features (all-MiniLM-L6-v2 chunks, 384D) ===
def lyric_features(lyrics_path=None) -> dict:
    """Extract 384D all-MiniLM-L6-v2 chunk-averaged lyric embedding."""
    if lyrics_path is None:
        return {col: float("nan") for col in LYRICS_COLS}
    try:
        vec = cached_vector(
            lyrics_path,
            lambda p: _get_lyrics_embedder().embed_file(str(p))["vector"].astype(np.float32),
            LYRICS_CACHE_NAME,
        )
        if vec.shape[0] != LYRICS_DIM:
            return {col: float("nan") for col in LYRICS_COLS}
        return {col: float(val) for col, val in zip(LYRICS_COLS, vec.astype(np.float32))}
    except Exception:
        return {col: float("nan") for col in LYRICS_COLS}


# === STUDENT: cover features (ResNet-50 IMAGENET1K_V2, 2048D) ===
def cover_features(cover_path=None) -> dict:
    """Extract 2048D ResNet-50 IMAGENET1K_V2 cover embedding (NaN vector if absent)."""
    if cover_path is None:
        return {col: float("nan") for col in COVER_COLS}
    try:
        vec = cached_vector(
            cover_path,
            lambda p: _get_cover_embedder().embed_file(str(p))["vector"].astype(np.float32),
            COVER_CACHE_NAME,
        )
        if vec.shape[0] != COVER_DIM:
            return {col: float("nan") for col in COVER_COLS}
        return {col: float(val) for col, val in zip(COVER_COLS, vec.astype(np.float32))}
    except Exception:
        return {col: float("nan") for col in COVER_COLS}


def feature_row(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    """One song, in the fixed order of the feature functions."""
    parts = [
        metadata_features(metadata),
        audio_features(audio_path),
        lyric_features(lyrics_path),
        cover_features(cover_path),
    ]
    row = {}
    for part in parts:
        if not isinstance(part, dict):
            raise TypeError("Each feature function must return a dict of named values.")
        overlap = set(row) & set(part)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(f"Feature name used twice: {names}. Use each name in one function.")
        row.update(part)
    return row


# ==============================================================================
# PIPELINE ESTIMATORS (IDENTICAL TO leitura.py FOR 100% BITWISE PARITY)
# ==============================================================================
class BlockPreprocessor(BaseEstimator, TransformerMixin):
    """Per-block median imputation, z-score scaling and 1/sqrt(d_block) weighting."""

    def __init__(self, numeric_slices=None, weight_blocks=True):
        self.numeric_slices = numeric_slices or []
        self.weight_blocks = weight_blocks

    def fit(self, X_df, y=None):
        self.medians_ = {}
        self.means_ = {}
        self.scales_ = {}
        weights = []
        for bname, cols in self.numeric_slices:
            arr = X_df[cols].to_numpy(dtype=float)
            med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            filled = np.where(np.isnan(arr), med, arr)
            mu = filled.mean(axis=0)
            sd = filled.std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            self.medians_[bname] = med
            self.means_[bname] = mu
            self.scales_[bname] = sd
            w = (1.0 / np.sqrt(len(cols))) if self.weight_blocks else 1.0
            weights.extend([w] * len(cols))
        self.weights_ = np.asarray(weights, dtype=float)
        return self

    def transform(self, X_df):
        parts = []
        for bname, cols in self.numeric_slices:
            arr = X_df[cols].to_numpy(dtype=float)
            filled = np.where(np.isnan(arr), self.medians_[bname], arr)
            parts.append((filled - self.means_[bname]) / self.scales_[bname])
        Z = np.hstack(parts) if parts else np.zeros((len(X_df), 0), dtype=float)
        return Z * self.weights_


def _dual_lw_factors(X: np.ndarray):
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    n, p = Xs.shape
    G = Xs @ Xs.T
    mu = float(np.trace(G)) / (n * p)
    frob2 = float(np.sum(G * G)) / (n * n)
    delta = (frob2 - p * mu * mu) / p
    rn2 = np.diag(G)
    beta_raw = (float(np.sum(rn2 * rn2)) / (n * n) - frob2 / n) / p
    sh = 0.0 if delta <= 0.0 else min(beta_raw, delta) / delta
    Xw = Xs * sc.scale_[None, :]
    A = np.sqrt((1.0 - sh) / n) * Xw
    diag_vec = sh * mu * (sc.scale_ ** 2)
    return A, diag_vec


class ShrinkageLDA(BaseEstimator, TransformerMixin):
    """Shrinkage LDA (Ledoit-Wolf) matching sklearn eigen+auto with Woodbury acceleration."""

    def __init__(self, n_components=LDA_DIM):
        self.n_components = n_components

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        classes, y_t = np.unique(y_arr, return_inverse=True)
        n, d = X_arr.shape
        k = max(1, min(int(self.n_components), len(classes) - 1, d))
        self.lda_ = None
        self.scalings_ = None

        if d > max(n, 600):
            try:
                priors = np.bincount(y_t) / float(n)
                Aw_list, dw = [], np.zeros(d, dtype=np.float64)
                for c in range(len(classes)):
                    Ac, dc = _dual_lw_factors(X_arr[y_t == c])
                    Aw_list.append(np.sqrt(priors[c]) * Ac)
                    dw += priors[c] * dc
                Aw = np.vstack(Aw_list)
                At, dt = _dual_lw_factors(X_arr)
                db = dt - dw
                pos = dw > 0.0
                inv_dw = np.zeros(d, dtype=np.float64)
                inv_dw[pos] = 1.0 / dw[pos]
                Aw_inv = Aw * inv_dw[None, :]
                cap = Aw_inv @ Aw.T
                cap[np.diag_indices_from(cap)] += 1.0
                cho = scipy_linalg.cho_factor(cap, lower=True, check_finite=False)

                op_Sb = LinearOperator(
                    (d, d),
                    matvec=lambda v: At.T @ (At @ v) - Aw.T @ (Aw @ v) + db * v,
                    dtype=np.float64,
                )
                op_Sw = LinearOperator(
                    (d, d),
                    matvec=lambda v: Aw.T @ (Aw @ v) + dw * v,
                    dtype=np.float64,
                )

                def _sw_inv(u):
                    iu = inv_dw * u
                    sol = scipy_linalg.cho_solve(cho, Aw @ iu, check_finite=False)
                    return iu - Aw_inv.T @ sol

                op_Sw_inv = LinearOperator((d, d), matvec=_sw_inv, dtype=np.float64)
                v0 = np.ones(d, dtype=np.float64) / np.sqrt(d)
                evals, evecs = eigsh(op_Sb, k=k, M=op_Sw, Minv=op_Sw_inv, which="LA", v0=v0, tol=1e-11)
                order = np.argsort(evals)[::-1]
                W = evecs[:, order]
                for j in range(W.shape[1]):
                    if W[np.argmax(np.abs(W[:, j])), j] < 0:
                        W[:, j] *= -1.0
                self.scalings_ = W
                return self
            except Exception:
                self.scalings_ = None

        self.lda_ = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=k).fit(X_arr, y_arr)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        if self.scalings_ is not None:
            return X_arr @ self.scalings_
        return self.lda_.transform(X_arr)


class DistanceWeightedKNN(BaseEstimator):
    """Exact match to BalancedKNNClassifier (untreated, distance-weighted Euclidean kNN)."""

    def __init__(self, n_neighbors=K, metric=METRIC, weights=WEIGHTS):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        self.classes_, y_idx = np.unique(y_arr, return_inverse=True)
        self.y_fit_idx_ = y_idx
        self.nn_ = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(X_arr)), metric=self.metric).fit(X_arr)
        return self

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=float)
        dist, idx = self.nn_.kneighbors(X_arr)
        n_c = len(self.classes_)
        onehot = np.eye(n_c)[self.y_fit_idx_[idx]]
        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            exact = np.isinf(w)
            rows = exact.any(axis=1)
            w[rows] = exact[rows].astype(float)
        scores = (onehot * w[:, :, None]).sum(axis=1)
        denom = scores.sum(axis=1, keepdims=True)
        return np.where(denom > 0, scores / denom, 1.0 / n_c)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[probs.argmax(axis=1)]


# === STUDENT: final scikit-learn pipeline ===
def make_pipeline() -> Pipeline:
    """Winning ECAC pipeline: BlockPreprocessor -> ShrinkageLDA(d=3) -> kNN(k=15, euclidean, distance)."""
    slices = [
        ("audio_learned", AUDIO_COLS),
        ("lyrics_learned", LYRICS_COLS),
        ("cover_learned", COVER_COLS),
    ]
    return Pipeline(
        [
            ("prep", BlockPreprocessor(numeric_slices=slices, weight_blocks=True)),
            ("red", ShrinkageLDA(n_components=LDA_DIM)),
            ("knn", DistanceWeightedKNN(n_neighbors=K, metric=METRIC, weights=WEIGHTS)),
        ]
    )


def train(metadata_csv=None, test_csv=None, model_path=None) -> Path:
    """Fit on cleaned training songs (excluding test_songs.csv and duplicates) and store model.joblib."""
    metadata_csv = Path(metadata_csv or METADATA_CSV)
    test_csv = Path(test_csv or TEST_CSV)
    model_path = Path(model_path or MODEL_PATH)
    _require_dataset(metadata_csv, test_csv)

    songs = pd.read_csv(metadata_csv, dtype=str, keep_default_na=False, encoding="utf-8")
    held_out = set(pd.read_csv(test_csv, dtype=str, keep_default_na=False)["Audio_Song"])

    # Remove test partition, exact duplicate rows, and Section 4.1 duplicate recordings
    songs = songs.drop_duplicates(subset=["Audio_Song"]).copy()
    songs = songs.loc[~songs["Audio_Song"].isin(held_out)]
    songs = songs.loc[~songs["Audio_Song"].isin(_DROP_DUPLICATE_TRAIN_IDS)]
    songs = songs.loc[songs["Quadrant"].str.strip() != ""].reset_index(drop=True)
    if songs.empty:
        raise ValueError("No training songs left after holding out the test partition.")

    rows = []
    for rec in songs.to_dict(orient="records"):
        rows.append(
            feature_row(
                _song_metadata(rec),
                audio_path=_find_media(AUDIO_DIR, rec.get("Audio_Song", ""), ".mp3"),
                lyrics_path=_find_media(LYRICS_DIR, rec.get("Lyric_Song", ""), ".txt"),
                cover_path=_find_media(COVERS_DIR, rec.get("Audio_Song", ""), ".jpg"),
            )
        )
    _require_same_keys(rows)
    columns = _column_order(rows)
    frame = pd.DataFrame(rows, columns=columns)
    pipeline = make_pipeline()
    pipeline.fit(frame, songs["Quadrant"].to_numpy())
    joblib.dump({"pipeline": pipeline, "columns": columns}, model_path)
    return model_path


def _load_bundle(model_path: Path) -> dict:
    mtime_ns = model_path.stat().st_mtime_ns
    if (
        _MODEL_CACHE["bundle"] is not None
        and _MODEL_CACHE["path"] == model_path
        and _MODEL_CACHE["mtime_ns"] == mtime_ns
    ):
        return _MODEL_CACHE["bundle"]
    bundle = joblib.load(model_path)
    _MODEL_CACHE.update({"path": model_path, "mtime_ns": mtime_ns, "bundle": bundle})
    return bundle


def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None, model_path=None) -> dict:
    """Load the stored pipeline and score one song. Does not fit."""
    model_path = Path(model_path or MODEL_PATH)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No stored model at {model_path}. Run python student_pipeline.py first."
        )
    bundle = _load_bundle(model_path)
    pipeline = bundle["pipeline"]
    columns = list(bundle["columns"])
    row = feature_row(metadata, audio_path, lyrics_path, cover_path)
    _require_stored_columns(row, columns)
    vector = pd.DataFrame([[row.get(name, np.nan) for name in columns]], columns=columns)
    probs_arr = pipeline.predict_proba(vector)[0]
    classes = list(pipeline.classes_)
    quadrant = str(classes[int(np.argmax(probs_arr))])
    probabilities = {name: 0.0 for name in QUADRANTS}
    for name, probability in zip(classes, probs_arr):
        label = str(name)
        if label in probabilities:
            probabilities[label] = float(probability)
    return {"quadrant": quadrant, "probabilities": probabilities}


def _require_same_keys(rows: list[dict]) -> None:
    expected = set(rows[0])
    for index, row in enumerate(rows):
        if set(row) == expected:
            continue
        raise ValueError(
            "Feature functions must return the same keys for every song. "
            f"Row 0 has {len(expected)} keys. Row {index} has {len(row)} keys."
        )


def _require_stored_columns(row: dict, columns: list[str]) -> None:
    if set(row) == set(columns):
        return
    raise ValueError(
        "Feature columns changed since the model was stored. "
        "Run `python student_pipeline.py` again so model.joblib matches the feature functions. "
        f"(Stored: {len(columns)} cols, Current: {len(row)} cols)"
    )


def _song_metadata(record: dict | None) -> dict:
    """Every metadata column except the quadrant label. A blank cell is omitted."""
    sent = {}
    for key, value in (record or {}).items():
        if str(key) == "Quadrant":
            continue
        if value is None:
            continue
        text = value if isinstance(value, str) else str(value)
        if text.strip() == "":
            continue
        sent[str(key)] = text
    return sent


def _column_order(rows: list[dict]) -> list[str]:
    columns = []
    seen = set()
    for row in rows:
        for name in row:
            if name not in seen:
                seen.add(name)
                columns.append(name)
    return columns


if __name__ == "__main__":
    # Train via the imported module so custom classes serialize as student_pipeline.X
    import student_pipeline

    path = student_pipeline.train()
    print(f"wrote {path}")
