# Song quadrant app

This page collects one song and predicts its quadrant: `Q1`, `Q2`, `Q3` or `Q4`.

## Implemented Final Pipeline (ECAC 2026/2027)

`student_pipeline.py` implements the winning pipeline selected by 5-fold Artist-Disjoint Nested CV across Sections 10–14 (`leitura.py`), achieving **75.48% Macro-F1** (95% bootstrap CI `[70.77%, 79.85%]`) and **81.91% Accuracy** on the frozen held-out test set (`n = 409`):

- **Feature extraction (`ecac_extractors`, frozen pre-trained models bundled in `base_app/ecac_extractors/`)**:
  - **Audio (`2048D`)**: PANNs CNN14 (32 kHz mono, 3×10 s log-mel windows, mean pooling).
  - **Lyrics (`384D`)**: `sentence-transformers/all-MiniLM-L6-v2` in `chunks` mode (line-aware chunks ≤254 word pieces, length-weighted L2-normalized mean).
  - **Cover (`2048D`)**: ResNet-50 `IMAGENET1K_V2` global average pooling.
  - **Metadata**: Intentionally omitted from model input because the pure learned content model outperformed engineered and combined representations in Experiment 3 (`72.29%` vs `72.00%` / `60.14%`) and avoids cold-start missing-catalogue degradation on new songs.
- **Training data hygiene**: Excludes `test_songs.csv`, exact duplicate rows, and the 8 cross-boundary/internal duplicate training recordings identified in Section 4.1 (`906` cleaned training songs). Never reads `truth/`, `merge_original/`, or `av_values.csv`.
- **In-pipeline preprocessing, reduction & classifier (saved inside `model.joblib`)**:
  - `BlockPreprocessor` (block median imputation + z-score standardization + `1/sqrt(d_b)` block weighting) -> `ShrinkageLDA(d=3)` (Ledoit-Wolf shrinkage matching `sklearn` `eigen`+`auto`) -> `DistanceWeightedKNN(k=15, metric="euclidean", weights="distance")`.
- **Missing files / fields**: Any absent media file (e.g. missing album cover or lyrics) produces a `NaN` block vector that `BlockPreprocessor` imputes with the training-fitted medians without crashing.
- **Offline model cache (optional)**: Set `ECAC_MODELS_DIR` to a local folder containing the pre-downloaded `ecac_extractors` weights if running without internet access.

---

You need to extend the app by editing the functions marked `STUDENT:` in `student_pipeline.py`, and you need to replace the prototype with a model you build. The page, `app.py` and `contract.py` can also be extended to improve the app.

The app reads only the `dataset` folder you already have, and only when `base_app` sits next to it. It does not use any other directory. Training and the song list both come from that `dataset` folder.

## Folder layout

Put this `base_app` folder next to the `dataset` folder you already have. The two folders must share the same parent. Paths inside the code are built from that layout, so leaving `base_app` somewhere else, or putting it inside `dataset`, makes training fail with a message that shows this tree.

```text
app_project/
  base_app/
    app.py 
    contract.py
    student_pipeline.py
    requirements.txt
    README.md
  dataset/
    build/MERGE_ECAC/merge_ecac/metadata.csv
    build/MERGE_ECAC/merge_ecac/test_songs.csv
    dataset/audio/Q1..Q4/*.mp3
    dataset/lyrics/Q1..Q4/*.txt
    dataset/album_covers/Q1..Q4/*.jpg
```

`metadata.csv` is the song table. `test_songs.csv` lists the songs that must stay out of fitting. Audio, lyrics and covers live under `dataset/dataset/`, one file per song, in a `Q1`, `Q2`, `Q3` or `Q4` folder. Not every song has a cover.

Other files in the dataset folder are not inputs to this app. Do not read them from the pipeline:

- `av_values.csv` holds arousal and valence. The quadrant label is defined from those two values, so using the file as a feature gives the model the answer.
- `truth/` records changes made to the published table. It is not a feature source.
- `merge_original/` is the table before those changes.

The folder name `Q1`–`Q4` is the label. Do not use that folder name as a feature.

## Install

Python 3.12 or newer. From this folder:

```bash
cd base_app
python -m venv .venv
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```


Add any package your pipeline needs to this same environment, and add it to `requirements.txt`. The model has to import and run here.

`requirements.txt` pins the versions this prototype was run with. `model.joblib` was written by scikit-learn 1.9.1. A different scikit-learn can change a prediction even when the stored parameters are the ones fitted on the training songs. Streamlit is pinned at 1.67.0: `st.dataframe(width="stretch")` raises in every release before 1.49.

## Run the page

From `base_app`, with the environment activated:

```bash
streamlit run app.py
```

The page, as shipped, asks for an artist, a title, a duration and a year, plus an optional audio file (`.mp3`), lyrics file (`.txt`) and cover (`.jpg`, `.jpeg` or `.png`). Those four boxes are the prototype. **Predict** calls `predict` in `student_pipeline.py`. The page does not fit a model.

The observation menu is the song list in `metadata.csv`. Choosing one fills the boxes on the page and also sends the rest of that row, except `Quadrant`. The menu does not show the quadrant. Audio, lyrics and the cover are still files you upload. A file you do not upload is absent, and the page says so.

**Type the fields** sends only the boxes on the page. A column that is not a box is then absent, even if your model uses it. Add every column you consider relevant to `METADATA_FIELDS` in `contract.py`, using the column name from `metadata.csv`. The page draws one box per name. 

## What you change

Open `student_pipeline.py` and search for `STUDENT:`.

| Function | What to do |
|---|---|
| `audio_features` | Fill this in. Return `{}` to leave audio unused. |
| `lyric_features` | Fill this in. Return `{}` to leave lyrics unused. |
| `cover_features` | Fill this in. Return `{}` to leave the cover unused. |
| `metadata_features` | Extend this. The prototype uses Duration and Year only. The other columns of `metadata.csv` are in the `metadata` dict, except `Quadrant`. Turn a column into a number, or leave it as text for an encoder in the pipeline. |
| `make_pipeline` | Replace this with your own model. The function in the file is only a prototype: median imputation, then 5 nearest neighbours. Your model must be a scikit-learn pipeline with `predict` and `predict_proba`. A fitted encoder belongs in this pipeline, so its vocabulary is stored in `model.joblib`. |

The bodies of `feature_row`, `train` and `predict` may change if the model needs it. Their arguments stay as they are: the page calls `predict(metadata, audio_path, lyrics_path, cover_path)`, and `python student_pipeline.py` calls `train` with no arguments. `feature_row` calls your functions in a fixed order and joins the dictionaries.

Each function returns a dictionary with the same keys for every song. Use each feature name in only one function.

A missing number is `float("nan")`, so the imputer can fill it. A text column that an encoder in the pipeline will read is a string, and `""` when the value is missing. `CountVectorizer` and `TfidfVectorizer` reject `NaN`. The vocabulary is then inside `model.joblib`. Converting the text to columns yourself, before `fit`, leaves that vocabulary outside the stored model.

```python
def genres_text(metadata) -> dict:
    text = (metadata or {}).get("Genres") or ""
    return {"genres_text": str(text)}
```

```python
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

def make_pipeline():
    columns = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median"), ["duration_sec", "year"]),
            ("tags", CountVectorizer(), "genres_text"),
        ]
    )
    return Pipeline([
        ("columns", columns),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
    ])
```

`genres_text` is one column of strings. The vectorizer is fit on the training songs and applied again, with that same vocabulary, when the page calls `predict`.

A pre-trained embedding of a whole file is expensive to repeat for every training song. Keep the model loaded, and keep a result you have already computed for a file. `cached_vector` in `student_pipeline.py` is one way to do that: it stores a vector by the file contents and by a name you choose for the model. You can use it or write your own. The number of columns is the length of the vector the model returns, including for a song that has no file.

The embedders you were given live in `ecac_extractors`. That package has to be importable from `base_app`, and the packages it needs have to be installed in this environment. One way is to copy the `ecac_extractors` folder into `base_app` and add its requirements to `requirements.txt`.

`train` passes each training song's files from the dataset into those functions. A missing cover is `None`. The page does the same with the files you upload. The quadrant is the target. It is not one of the inputs to the feature functions.

The baseline is a prototype. It reads four columns, and it only turns Duration and Year into numbers. Artist and Title are passed through and ignored. During training, and when a song is chosen from the menu, `metadata_features` also receives the rest of that row: Relevance, Genres, ActualYear, and the others listed in `dataset/build/MERGE_ECAC/merge_ecac/DATA_DICTIONARY.md`. Keep the columns you consider relevant, and add a box for each of them, as described under Run the page. A column you turn into a feature but leave off the form exists for a song picked from the menu and is missing for a song typed by hand. `Quadrant` is the label and is not in the dict.

Metadata values can be missing, repeated, or written in odd units. Cleaning that is part of the work. Return the same keys for every song. A blank number is `float("nan")`. A blank text column is `""`.

Songs listed in `test_songs.csv` are left out of fitting. Do not train on them.

## Refit after a change

`predict` loads `model.joblib`. It does not fit. Saving `student_pipeline.py` updates the code the page imports, and leaves the stored columns unchanged. After you change a feature function or the model, fit again from `base_app`:

```bash
python student_pipeline.py
```

That command writes `model.joblib` and prints its path. Then reload the page. If the features in the code and the columns in `model.joblib` differ, `predict` stops and tells you to run that command.

## What `predict` returns

```python
def predict(metadata, audio_path=None, lyrics_path=None, cover_path=None) -> dict:
    ...
    return {
        "quadrant": "Q1",
        "probabilities": {"Q1": 0.1, "Q2": 0.2, "Q3": 0.3, "Q4": 0.4},
    }
```

`metadata` holds raw strings. A blank cell is omitted. The shipped page shows four boxes: `Artist`, `Title`, `Duration` and `Year`. That is the handwritten form, not the full table. Choosing a song also sends the other columns of that row. Typing the fields yourself sends only the boxes on the page, so add a box in `METADATA_FIELDS` for each extra column you keep. The page does not parse those strings into numbers. Your code does. `Quadrant` is never included.

`audio_path`, `lyrics_path` and `cover_path` are `pathlib.Path` objects, or `None` when that file was not supplied. Uploaded bytes are written to a temporary file unchanged.

The dictionary must contain `quadrant` and `probabilities`. The quadrant is one of `Q1`, `Q2`, `Q3` or `Q4`. `probabilities` has one number for each of those four quadrants. The page rounds each number to two decimals. Any other key is displayed as returned.

`model.joblib` is the prototype, fitted on duration and year so the page runs before your model exists. It is not the model you submit. Replace `make_pipeline`, extend the feature functions, then run `python student_pipeline.py` so the page loads your model. Audio, lyrics and cover add no columns until those feature functions return some.
