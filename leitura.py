import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import torch
from PIL import Image
from rapidfuzz.distance import JaroWinkler, Levenshtein
from scipy import linalg as scipy_linalg, stats
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.stats import spearmanr
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    SequentialFeatureSelector,
    f_classif,
)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    pairwise_distances,
    precision_recall_curve,
    precision_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# CONSTANTES, CAMINHOS E SEMENTES DETERMINISTICAS
# ==============================================================================
SEED = 42
QUADRANTS = ("Q1", "Q2", "Q3", "Q4")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECAC_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "merge_ecac")
ORIG_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "merge_original")
TRUTH_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "truth")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
BASE_APP_DIR = os.path.join(BASE_DIR, "base_app")

os.makedirs(OUT_DIR, exist_ok=True)
if BASE_APP_DIR not in sys.path:
    sys.path.insert(0, BASE_APP_DIR)

# Grelha unica de hiperparametros usada em TODAS as condicoes (Seccoes 7 a 14)
GRELHA = [
    (k, metric, weights)
    for k in range(1, 32, 2)
    for metric in ("euclidean", "manhattan")
    for weights in ("uniform", "distance")
]


# ==============================================================================
# UTILITARIOS ESTATISTICOS E DE LIMPEZA (CONSOANTE AS AULAS DE ECAC)
# ==============================================================================
def _save_json(obj, path):
    def _default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if (np.isnan(o) or np.isinf(o)) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, set):
            return sorted(o)
        return str(o)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_default)


def _scaled_mad(x):
    """MAD normalizado = 1.4826 * median(|x - median(x)|) (Leys et al. 2013)."""
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return np.nan
    return float(stats.median_abs_deviation(arr, scale="normal"))


def _eta2(categories, values):
    """Razao de correlacao eta^2 = SS_between / SS_total (nominal x numerico)."""
    df = pd.DataFrame({"c": categories, "v": values}).dropna()
    if len(df) < 2 or df["c"].nunique() < 2:
        return 0.0
    grand_mean = df["v"].mean()
    ss_total = float(((df["v"] - grand_mean) ** 2).sum())
    if ss_total <= 0:
        return 0.0
    ss_between = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for _, g in df.groupby("c")["v"]))
    return float(np.clip(ss_between / ss_total, 0.0, 1.0))


def _kruskal_eps2(categories, values):
    """Kruskal-Wallis H, p-value e epsilon^2 = (H - k + 1) / (n - k)."""
    df = pd.DataFrame({"c": categories, "v": values}).dropna()
    groups = [g["v"].to_numpy() for _, g in df.groupby("c") if len(g) > 0]
    k, n = len(groups), len(df)
    if k < 2 or n <= k:
        return 0.0, 1.0, 0.0
    try:
        H, p = stats.kruskal(*groups)
    except ValueError:
        return 0.0, 1.0, 0.0
    return float(H), float(p), float(np.clip((H - k + 1) / (n - k), 0.0, 1.0))


def _cramers_v_bergsma(x, y):
    """Chi-quadrado p-value, V de Cramer bruto e V de Cramer corrigido (Bergsma 2013)."""
    tab = pd.crosstab(pd.Series(x), pd.Series(y))
    n = tab.to_numpy().sum()
    r, k = tab.shape
    if n <= 1 or r < 2 or k < 2:
        return 1.0, 0.0, 0.0
    chi2, p, _, _ = stats.chi2_contingency(tab, correction=False)
    phi2 = chi2 / n
    v_raw = float(np.sqrt(phi2 / max(min(r, k) - 1, 1)))
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(r_corr, k_corr) - 1
    v_corr = float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0
    return float(p), v_raw, v_corr


def _theils_u(y, x):
    """Coeficiente de incerteza de Theil U(Y | X) = I(X; Y) / H(Y)."""
    tab = pd.crosstab(pd.Series(x), pd.Series(y)).to_numpy(dtype=float)
    n = tab.sum()
    if n == 0:
        return 0.0
    py = tab.sum(axis=0) / n
    py = py[py > 0]
    hy = float(-(py * np.log(py)).sum())
    if hy <= 0:
        return 0.0
    hy_given_x = 0.0
    for row in tab:
        rs = row.sum()
        if rs == 0:
            continue
        pc = row / rs
        pc = pc[pc > 0]
        hy_given_x += (rs / n) * float(-(pc * np.log(pc)).sum())
    return float(np.clip((hy - hy_given_x) / hy, 0.0, 1.0))


def _goodman_kruskal_lambda(y, x):
    """Lambda de Goodman-Kruskal lambda(Y | X) = (E1 - E2) / E1."""
    tab = pd.crosstab(pd.Series(x), pd.Series(y)).to_numpy(dtype=float)
    n = tab.sum()
    if n == 0:
        return 0.0
    e1 = n - tab.sum(axis=0).max()
    if e1 <= 0:
        return 0.0
    e2 = n - tab.max(axis=1).sum()
    return float(np.clip((e1 - e2) / e1, 0.0, 1.0))


def _shannon_entropy(series):
    vc = series.dropna().value_counts(normalize=True)
    if len(vc) == 0:
        return 0.0
    p = vc.to_numpy()
    return float(-(p * np.log2(p)).sum())


def _wilson_ci(k_success, n_total, z=1.959963984540054):
    """Intervalo de confianca de Wilson (95%) para proporcoes (Wilson 1927)."""
    if n_total <= 0:
        return np.nan, np.nan
    p = k_success / n_total
    denom = 1.0 + (z * z) / n_total
    center = (p + (z * z) / (2.0 * n_total)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n_total + (z * z) / (4.0 * n_total * n_total))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def _bootstrap_ci(metric_fn, y_true, y_pred, n_boot=2000, seed=SEED):
    """IC 95% por bootstrap percentil num conjunto de teste fixo (Cap. 15)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _corrected_resampled_t(scores_a, scores_b, n_test_over_n_train=0.25, rope=0.01):
    """Teste t emparelhado corrigido de Nadeau & Bengio (2003) + Bayesiano ROPE."""
    d = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    J = len(d)
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1)) if J > 1 else 0.0
    se = float(np.sqrt((1.0 / J + n_test_over_n_train) * var_d))
    if se <= 1e-12:
        return {
            "mean_diff": mean_d, "se_corrected": 0.0, "t_stat": 0.0, "p_value": 1.0,
            "ci_95": [mean_d, mean_d],
            "bayesian_rope": {
                "P(A_worse)": float(mean_d < -rope),
                "P(equivalent)": float(abs(mean_d) <= rope),
                "P(A_better)": float(mean_d > rope),
            },
        }
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=J - 1))
    t_crit = float(stats.t.ppf(0.975, df=J - 1))
    dist = stats.t(df=J - 1, loc=mean_d, scale=se)
    return {
        "mean_diff": mean_d,
        "se_corrected": se,
        "t_stat": float(t_stat),
        "p_value": p_val,
        "ci_95": [float(mean_d - t_crit * se), float(mean_d + t_crit * se)],
        "bayesian_rope": {
            "P(A_worse)": float(dist.cdf(-rope)),
            "P(equivalent)": float(dist.cdf(rope) - dist.cdf(-rope)),
            "P(A_better)": float(1.0 - dist.cdf(rope)),
        },
    }


def _mcnemar_test(y_true, pred_a, pred_b):
    """Teste de McNemar com correccao de continuidade num conjunto de teste fixo."""
    y_true = np.asarray(y_true)
    ok_a = np.asarray(pred_a) == y_true
    ok_b = np.asarray(pred_b) == y_true
    n01 = int(np.sum(ok_a & ~ok_b))
    n10 = int(np.sum(~ok_a & ok_b))
    if n01 + n10 == 0:
        return {"n01_A_only": n01, "n10_B_only": n10, "chi2": 0.0, "p_value": 1.0}
    chi2 = float(((abs(n01 - n10) - 1.0) ** 2) / (n01 + n10))
    return {"n01_A_only": n01, "n10_B_only": n10, "chi2": chi2, "p_value": float(stats.chi2.sf(chi2, df=1))}


def _nogueira_stability(selection_matrix):
    """Indice de estabilidade de seleccao de Nogueira et al. (2018)."""
    Z = np.asarray(selection_matrix, dtype=float)
    M, d = Z.shape
    if M <= 1 or d == 0:
        return np.nan
    p_hat = Z.mean(axis=0)
    k_bar = Z.sum(axis=1).mean()
    denom = (k_bar / d) * (1.0 - k_bar / d)
    if denom <= 1e-12:
        return 1.0 if np.all(Z == Z[0]) else 0.0
    num = (1.0 / d) * np.sum(p_hat * (1.0 - p_hat) * (M / (M - 1.0)))
    return float(1.0 - num / denom)


def extrair_ano(val):
    """Extrai ano de 4 digitos de strings YYYY-MM-DD, DD/MM/YYYY, YYYY-??-?? ou numericos."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if not s:
        return np.nan
    try:
        return float(s)
    except ValueError:
        pass
    m = re.search(r"\b(\d{4})\b", s)
    return float(m.group(1)) if m else np.nan


def conta_itens(v):
    if pd.isna(v):
        return 0
    s = str(v).strip()
    return len([x for x in s.split(",") if x.strip() != ""]) if s else 0


def _canonizar_artista(val):
    """Normaliza grafias de artista (caixa, espacos, &/and, pontuacao, prefixo 'the')."""
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKC", str(val))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    s = re.sub(r"\s+", " ", s.strip().lower())
    s = re.sub(r"\s*&\s*", " and ", s)
    s = re.sub(r"\s*\+\s*", " and ", s)
    s = re.sub(r"['\".,!?]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.endswith(", the"):
        s = "the " + s[:-5].strip()
    if s.startswith("the ") and len(s) > 4:
        s = s[4:].strip()
    return s


def _normalizar_artistas(df):
    return df["Artist"].apply(_canonizar_artista)


def _titulo_base(val):
    """Extrai titulo base removendo sufixos de versao/edicao entre parenteses ou apos hifen."""
    if pd.isna(val):
        return ""
    s = unicodedata.normalize("NFKC", str(val)).strip().lower()
    s = re.sub(r"\s*[\(\[].*?[\)\]]", "", s)
    s = re.sub(
        r"\s*-\s*(remaster\w*|live\b.*|remix\b.*|edit\b.*|radio\b.*|single\b.*|album\b.*|acoustic\b.*|version\b.*|bonus\b.*|mono\b.*|stereo\b.*)$",
        "",
        s,
    )
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _encontrar_ficheiro_media(pasta, song_id, extensao):
    """Localiza o ficheiro de media percorrendo Q1..Q4 sem nunca passar o alvo como argumento."""
    sid = "" if pd.isna(song_id) else str(song_id).strip()
    if not sid:
        return None
    for q in QUADRANTS:
        p = os.path.join(pasta, q, sid + extensao)
        if os.path.isfile(p):
            return p
    return None


def _comma_tokenizer(text):
    return [tok.strip().lower() for tok in str(text).split(",") if tok.strip()]


# ==============================================================================
# TAREFA 1: SEPARACAO DO CONJUNTO DE TESTE (THE DATASET)
# ==============================================================================
def tarefa_1_separar_teste(metadata_path=None, test_songs_path=None):
    """
    Tarefa 1:
    Isolar as 409 musicas do conjunto de teste (31% do dataset) antes de qualquer
    analise ou ajuste de modelo. Nenhuma transformacao ou imputacao pode ser ajustada
    sobre este conjunto.
    """
    if metadata_path is None:
        metadata_path = os.path.join(ECAC_DIR, "metadata.csv")
    if test_songs_path is None:
        test_songs_path = os.path.join(ECAC_DIR, "test_songs.csv")
    meta_all = pd.read_csv(metadata_path, encoding="utf-8")
    tests = pd.read_csv(test_songs_path, encoding="utf-8")
    is_test = meta_all["Audio_Song"].isin(tests["Audio_Song"])
    meta_test = meta_all[is_test].copy().reset_index(drop=True)
    meta_train = meta_all[~is_test].copy().reset_index(drop=True)
    print(f"Total de linhas lidas: {len(meta_all)} ({meta_all['Audio_Song'].nunique()} musicas unicas)")
    print(f"Particao de Treino/Validacao: {len(meta_train)} linhas ({meta_train['Audio_Song'].nunique()} unicas)")
    print(f"Particao de Teste (congelada): {len(meta_test)} linhas ({meta_test['Audio_Song'].nunique()} unicas)")
    return meta_train, meta_test, meta_all


# ==============================================================================
# TAREFA 2: COMPREENSAO DOS DADOS E VERIFICACAO DE FONTES (DATA UNDERSTANDING)
# ==============================================================================
ESQUEMA_COLUNAS = [
    ("Audio_Song", "Identificador", "Nao-variavel (Chave)", "ID do excerto audio (audio/<Quadrant>/)"),
    ("Lyric_Song", "Identificador", "Nao-variavel (Chave)", "ID do ficheiro de letra (lyrics/<Quadrant>/)"),
    ("Quadrant", "Alvo", "Nominal (4 classes)", "Quadrante emocional de Russell Q1..Q4"),
    ("AllMusic Id", "Identificador", "Nao-variavel (Chave)", "Identificador da faixa no catalogo AllMusic"),
    ("AllMusic Extraction Date", "Administrativa", "Nominal (Binaria)", "Campanha de recolha: Old ou New"),
    ("Artist", "Identificador / Chave de Grupo", "Nominal (Alta card.)", "Artista interprete (unidade de agrupamento para CV)"),
    ("Title", "Identificador / Texto Livre", "Nao-variavel (Texto)", "Titulo publicado da faixa"),
    ("Relevance", "Medicao (Recuperacao)", "Racio (Continua)", "Pontuacao de relevancia devolvida pela pesquisa AllMusic"),
    ("Year", "Medicao (Data)", "Intervalo (Data texto)", "Data de lancamento na AllMusic (previsto YYYY-MM-DD)"),
    ("LowestYear", "Medicao (Data)", "Intervalo (Data texto)", "Data mais antiga conhecida (previsto DD/MM/YYYY, <= ActualYear)"),
    ("Duration", "Medicao", "Racio (Continua)", "Duracao da faixa completa em segundos (> 0)"),
    ("Moods", "Medicao (Etiquetas)", "Nominal Multi-etiqueta", "Etiquetas de humor reduzidas da AllMusic"),
    ("MoodsAll", "Medicao (Etiquetas)", "Nominal Multi-etiqueta", "Etiquetas de humor completas da AllMusic"),
    ("MoodsAllWeights", "Medicao (Pesos)", "Ordinal Multi-etiqueta", "Pesos por etiqueta de MoodsAll (mesma ordem/numero)"),
    ("Genres", "Medicao (Etiquetas)", "Nominal Multi-etiqueta", "Etiquetas de genero musical"),
    ("GenreWeights", "Medicao (Pesos)", "Ordinal Multi-etiqueta", "Pesos por etiqueta de Genres"),
    ("Themes", "Medicao (Etiquetas)", "Nominal Multi-etiqueta", "Etiquetas de temas emocionais/situacionais"),
    ("ThemeWeights", "Medicao (Pesos)", "Ordinal Multi-etiqueta", "Pesos por etiqueta de Themes"),
    ("Styles", "Medicao (Etiquetas)", "Nominal Multi-etiqueta", "Etiquetas de sub-genero/estilo musical"),
    ("StyleWeights", "Medicao (Pesos)", "Ordinal Multi-etiqueta", "Pesos por etiqueta de Styles"),
    ("AppearancesTrackIDs", "Identificador (Ligacao)", "Chave Multi-etiqueta", "IDs AllMusic de outras edicoes da mesma gravacao"),
    ("AppearancesAlbumIDs", "Identificador (Ligacao)", "Chave Multi-etiqueta", "IDs de album correspondentes a AppearancesTrackIDs"),
    ("Sample", "Administrativa", "Nominal (Binaria)", "Indica se havia excerto de 30 s disponivel"),
    ("SampleURL", "Administrativa", "Nao-variavel (URL)", "Endereco de recolha do excerto"),
    ("ActualYear", "Medicao (Data)", "Intervalo (Discreta)", "Ano de lancamento adotado pelos autores (4 digitos, nao futuro)"),
    ("num_Genres", "Medicao (Contagem)", "Racio (Discreta)", "Numero de etiquetas de genero"),
    ("num_MoodsAll", "Medicao (Contagem)", "Racio (Discreta)", "Numero de etiquetas de humor"),
]

SUSPEITAS_LEAKAGE_2_3 = {
    "data_registo": "2026-10-05 (antes de qualquer calculo, a partir de DATA_DICTIONARY.md e artigo MERGE [1])",
    "fuga_direta_construcao_alvo": [
        "av_values.csv (Valence, Arousal)",
        "Moods", "MoodsAll", "MoodsAllWeights", "num_MoodsAll",
        "Nome da pasta de media (Q1..Q4)",
    ],
    "fuga_recuperacao_e_semantica": [
        "Relevance", "Themes", "ThemeWeights", "Styles", "StyleWeights", "Genres", "GenreWeights",
    ],
    "atalhos_identidade_estrutura": [
        "Artist", "AppearancesTrackIDs", "AppearancesAlbumIDs",
        "Audio_Song", "Lyric_Song", "AllMusic Id", "SampleURL",
    ],
}


def tarefa_2_1_dicionario_e_leakage_a_priori():
    """Tarefas 2.1 e 2.3: Esquema completo de colunas e lista datada de suspeitas a priori."""
    df_esquema = pd.DataFrame(
        ESQUEMA_COLUNAS, columns=["coluna", "papel", "escala_stevens", "conteudo_previsto"]
    )
    df_esquema.to_csv(os.path.join(OUT_DIR, "section02_schema.csv"), index=False)
    _save_json(SUSPEITAS_LEAKAGE_2_3, os.path.join(OUT_DIR, "section02_pre_analysis_leakage.json"))
    print(f"\n2.1/2.3 Esquema de {len(df_esquema)} colunas e lista pre-analise de leakage gravados.")
    return df_esquema, SUSPEITAS_LEAKAGE_2_3


def tarefa_2_2_verificar_fontes(dataset_dir=None, metadata_df=None):
    """
    Tarefa 2.2:
    Verificar se as quatro fontes (audio, letras, capas de album e tabela de metadados)
    se interligam numa relacao 1 para 1, sem consultar truth/.
    """
    if dataset_dir is None:
        dataset_dir = DATASET_DIR
    if metadata_df is None:
        metadata_df = pd.read_csv(os.path.join(ECAC_DIR, "metadata.csv"), encoding="utf-8")
    av_df = pd.read_csv(os.path.join(ECAC_DIR, "av_values.csv"), encoding="utf-8")

    audio_files = [f for f in glob.glob(os.path.join(dataset_dir, "audio", "*", "*")) if not os.path.basename(f).startswith(".")]
    lyrics_files = [f for f in glob.glob(os.path.join(dataset_dir, "lyrics", "*", "*")) if not os.path.basename(f).startswith(".")]
    cover_files = [f for f in glob.glob(os.path.join(dataset_dir, "album_covers", "*", "*")) if not os.path.basename(f).startswith(".")]

    audio_names = {os.path.splitext(os.path.basename(f))[0] for f in audio_files}
    lyrics_names = {os.path.splitext(os.path.basename(f))[0] for f in lyrics_files}
    cover_names = {os.path.splitext(os.path.basename(f))[0] for f in cover_files}
    meta_audio = set(metadata_df["Audio_Song"].astype(str))
    meta_lyrics = set(metadata_df["Lyric_Song"].astype(str))
    av_audio = set(av_df["Audio_Song"].astype(str))

    relatorio = {
        "total_audio": len(audio_names),
        "total_lyrics": len(lyrics_names),
        "total_covers": len(cover_names),
        "meta_linhas": int(len(metadata_df)),
        "meta_audio_unicos": len(meta_audio),
        "meta_lyrics_unicos": len(meta_lyrics),
        "linhas_duplicadas_exatas": int(metadata_df.duplicated().sum()),
        "av_linhas": int(len(av_df)),
        "meta_igual_av": meta_audio == av_audio,
        "audio_sem_meta": len(audio_names - meta_audio),
        "lyrics_sem_meta": len(lyrics_names - meta_lyrics),
        "meta_sem_audio": len(meta_audio - audio_names),
        "meta_sem_lyrics": len(meta_lyrics - lyrics_names),
        "covers_em_falta_no_meta": len(meta_audio - cover_names),
        "covers_sem_meta": len(cover_names - meta_audio),
    }
    print("\n2.2 Verificacao da relacao 1:1 entre as 4 fontes:")
    print(f" - Ficheiros no disco -> Audio: {relatorio['total_audio']} | Letras: {relatorio['total_lyrics']} | Capas: {relatorio['total_covers']}")
    print(f" - metadata.csv: {relatorio['meta_linhas']} linhas ({relatorio['meta_audio_unicos']} musicas unicas; {relatorio['linhas_duplicadas_exatas']} linhas identicas)")
    print(f" - av_values.csv: {relatorio['av_linhas']} linhas (coincide 1:1 com IDs unicos de metadata: {relatorio['meta_igual_av']})")
    print(f" - Audio/Letras no disco fora de metadata.csv: {relatorio['audio_sem_meta']} (subamostragem das classes)")
    print(f" - Musicas em metadata.csv sem capa de album: {relatorio['covers_em_falta_no_meta']}")
    print(" -> Conclusao: o relacionamento NAO e 1 para 1.")
    _save_json(relatorio, os.path.join(OUT_DIR, "section02_source_joins.json"))
    return relatorio


# ==============================================================================
# TAREFA 3: ANALISE EXPLORATORIA (EXPLORATORY ANALYSIS — APENAS TREINO PARA ALVO)
# ==============================================================================
def tarefa_3_1_descrever_colunas(df):
    """
    Tarefa 3.1:
    Descrever TODAS as 27 colunas no treino deduplicado (estatisticas classicas e robustas:
    media, dp, mediana, IQR, MAD normalizado, assimetria, entropia) + histogramas + scatter matrix.
    """
    df_dedup = df.drop_duplicates().copy().reset_index(drop=True)
    esquema_map = {r[0]: (r[1], r[2]) for r in ESQUEMA_COLUNAS}
    resumo = []
    for col in df_dedup.columns:
        s = df_dedup[col]
        n_miss = int(s.isna().sum())
        pct_miss = round(100.0 * n_miss / len(df_dedup), 2)
        n_unique = int(s.nunique(dropna=True))
        papel, escala = esquema_map.get(col, ("Outro", "Outro"))
        entry = {
            "coluna": col, "papel": papel, "escala": escala, "dtype": str(s.dtype),
            "em_falta": n_miss, "pct_em_falta": pct_miss, "unicos": n_unique,
        }
        if pd.api.types.is_numeric_dtype(s):
            v = s.dropna().to_numpy(dtype=float)
            q1, med, q3 = np.percentile(v, [25, 50, 75]) if len(v) else (np.nan, np.nan, np.nan)
            entry.update({
                "min": round(float(np.min(v)), 4) if len(v) else np.nan,
                "max": round(float(np.max(v)), 4) if len(v) else np.nan,
                "media": round(float(np.mean(v)), 4) if len(v) else np.nan,
                "dp": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else np.nan,
                "mediana": round(float(med), 4) if len(v) else np.nan,
                "iqr": round(float(q3 - q1), 4) if len(v) else np.nan,
                "mad_norm": round(_scaled_mad(v), 4) if len(v) else np.nan,
                "assimetria": round(float(stats.skew(v)), 3) if len(v) > 2 else np.nan,
                "entropia_bits": np.nan,
            })
        else:
            entry.update({
                "min": np.nan, "max": np.nan, "media": np.nan, "dp": np.nan,
                "mediana": np.nan, "iqr": np.nan, "mad_norm": np.nan, "assimetria": np.nan,
                "entropia_bits": round(_shannon_entropy(s), 3),
            })
        resumo.append(entry)

    tabela_resumo = pd.DataFrame(resumo)
    tabela_resumo.to_csv(os.path.join(OUT_DIR, "section03_column_summary.csv"), index=False)
    print("\n3.1 Resumo de todas as colunas (treino deduplicado, n =", len(df_dedup), "):")
    print(tabela_resumo[["coluna", "dtype", "em_falta", "pct_em_falta", "unicos", "mediana", "mad_norm", "entropia_bits"]].to_string(index=False))

    # Graficos sugeridos: histogramas (regra de Freedman-Diaconis) e matriz de dispersao
    yr_p = df_dedup["Year"].apply(extrair_ano)
    ly_p = df_dedup["LowestYear"].apply(extrair_ano)
    ay_p = pd.to_numeric(df_dedup["ActualYear"], errors="coerce")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    painels = [
        ("Duration (bruto)", df_dedup["Duration"]),
        ("Duration (plausivel 15-1000 s)", df_dedup["Duration"].where(df_dedup["Duration"].between(15, 1000))),
        ("Relevance (bruto)", df_dedup["Relevance"]),
        ("ActualYear (1920-2045)", ay_p.where(ay_p.between(1920, 2045))),
        ("Year (ano extraido)", yr_p),
        ("LowestYear (ano extraido)", ly_p),
    ]
    for ax, (titulo, ser) in zip(axes.ravel(), painels):
        vals = ser.dropna().to_numpy(dtype=float)
        bins = np.histogram_bin_edges(vals, bins="fd") if len(vals) > 5 else 15
        if len(bins) > 50:
            bins = 35
        ax.hist(vals, bins=bins, color="#2b6cb0", edgecolor="white", alpha=0.85)
        ax.axvline(np.median(vals), color="#dd6b20", linestyle="--", lw=1.4, label=f"med={np.median(vals):.1f}")
        ax.set_title(titulo, fontsize=10)
        ax.set_ylabel("Frequencia")
        ax.legend(fontsize=8)
    fig.suptitle("Seccao 3.1 — Histogramas das Colunas Numericas e Datas (Treino, n=914)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section03_numeric_histograms.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    pair_df = pd.DataFrame({
        "Duration_s": df_dedup["Duration"].where(df_dedup["Duration"].between(15, 1000)),
        "Relevance": df_dedup["Relevance"].where(df_dedup["Relevance"] <= 1.6),
        "ActualYear": ay_p.where(ay_p.between(1920, 2026)),
        "LowestYear": ly_p.where(ly_p.between(1920, 2026)),
        "Quadrant": df_dedup["Quadrant"],
    }).dropna()
    g = sns.pairplot(
        pair_df, hue="Quadrant", hue_order=list(QUADRANTS),
        palette={"Q1": "#e67e22", "Q2": "#c0392b", "Q3": "#2980b9", "Q4": "#27ae60"},
        plot_kws={"alpha": 0.55, "s": 16, "edgecolor": "none"}, diag_kind="kde", height=2.1,
    )
    g.fig.suptitle("Seccao 3.1 — Matriz de Dispersao Par-a-Par (Treino)", y=1.02, fontsize=11, fontweight="bold")
    g.savefig(os.path.join(OUT_DIR, "section03_pairwise_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close(g.fig)
    return tabela_resumo


def tarefa_3_2_colunas_vazias_e_constantes(df):
    """Tarefa 3.2: Colunas quase vazias, constantes/quase constantes e semanticamente distorcidas."""
    df_d = df.drop_duplicates().copy()
    quase_vazias = [col for col in df_d.columns if df_d[col].isna().mean() > 0.90]
    constantes = [col for col in df_d.columns if df_d[col].nunique(dropna=True) <= 1]
    quase_constantes = {}
    for col in df_d.columns:
        vc = df_d[col].dropna().value_counts(normalize=True)
        if len(vc) > 0 and vc.iloc[0] >= 0.90:
            quase_constantes[col] = {"valor_dominante": str(vc.index[0]), "proporcao_nao_nulos": round(float(vc.iloc[0]), 4)}
    anomalas = {
        "Duration": "Mistura segundos, milissegundos (>50000), minutos decimais (<15) e sentinelas (-1, 0, 9999).",
        "Year": "Mistura DD/MM/YYYY e YYYY-??-?? apesar do dicionario indicar apenas YYYY-MM-DD.",
        "LowestYear": "Mistura DD/MM/YYYY e YYYY-??-?? apesar do dicionario indicar DD/MM/YYYY.",
        "ActualYear": "Lida como texto por conter '195?', alem de sentinelas (0, 1900, 9999) e anos futuros (>2026).",
        "AllMusic Id": "Contem a string sentinela 'not_found' em vez de NaN.",
    }
    print("\n3.2 Colunas quase vazias (>90% NaN):", quase_vazias)
    print(" - Estritamente constantes:", constantes)
    print(" - Quase constantes (>=90% nao-nulos num valor):", quase_constantes)
    print(" - Colunas que medem algo diferente do nome:", list(anomalas.keys()))
    return {"quase_vazias": quase_vazias, "constantes": constantes, "quase_constantes": quase_constantes, "anomalas": anomalas}


def _cv_coluna_isolada(col_series, y, tipo):
    """Validacao cruzada 5-fold estratificada honesta para avaliar o poder preditivo de uma coluna isolada."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    f1_knn, f1_lr, acc_lr = [], [], []
    for tr, va in skf.split(np.zeros(len(y)), y):
        y_tr, y_va = y[tr], y[va]
        if tipo == "numerica":
            X_tr = col_series.iloc[tr].to_numpy(dtype=float).reshape(-1, 1)
            X_va = col_series.iloc[va].to_numpy(dtype=float).reshape(-1, 1)
            if np.all(np.isnan(X_tr)):
                maj = pd.Series(y_tr).mode().iloc[0]
                p_k = p_l = np.full(len(y_va), maj)
            else:
                pk = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", KNeighborsClassifier(15))])
                pl = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
                p_k = pk.fit(X_tr, y_tr).predict(X_va)
                p_l = pl.fit(X_tr, y_tr).predict(X_va)
        elif tipo == "multietiqueta":
            vec = CountVectorizer(tokenizer=_comma_tokenizer, token_pattern=None, binary=True, min_df=2)
            try:
                X_tr = vec.fit_transform(col_series.iloc[tr].fillna("").astype(str).tolist())
                X_va = vec.transform(col_series.iloc[va].fillna("").astype(str).tolist())
            except ValueError:
                maj = pd.Series(y_tr).mode().iloc[0]
                p_k = p_l = np.full(len(y_va), maj)
            else:
                if X_tr.shape[1] == 0:
                    maj = pd.Series(y_tr).mode().iloc[0]
                    p_k = p_l = np.full(len(y_va), maj)
                else:
                    p_k = KNeighborsClassifier(15, metric="cosine").fit(X_tr, y_tr).predict(X_va)
                    p_l = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr, y_tr).predict(X_va)
        else:
            enc = OneHotEncoder(handle_unknown="ignore")
            X_tr = enc.fit_transform(col_series.iloc[tr].fillna("__MISSING__").astype(str).to_numpy().reshape(-1, 1))
            X_va = enc.transform(col_series.iloc[va].fillna("__MISSING__").astype(str).to_numpy().reshape(-1, 1))
            p_k = KNeighborsClassifier(15, metric="cosine").fit(X_tr, y_tr).predict(X_va)
            p_l = LogisticRegression(max_iter=1000, random_state=SEED).fit(X_tr, y_tr).predict(X_va)
        f1_knn.append(f1_score(y_va, p_k, average="macro", zero_division=0))
        f1_lr.append(f1_score(y_va, p_l, average="macro", zero_division=0))
        acc_lr.append(accuracy_score(y_va, p_l))
    return float(np.mean(f1_knn)), float(np.mean(f1_lr)), float(np.mean(acc_lr))


def tarefa_3_3_fuga_do_alvo(df):
    """
    Tarefa 3.3 e 3.4:
    Medir a associacao de cada coluna isolada com Quadrant APENAS no treino deduplicado,
    usando metricas adequadas ao tipo de variavel (eta^2, Kruskal-Wallis eps^2, V de Cramer
    corrigido de Bergsma, U de Theil, lambda de Goodman-Kruskal) + Macro-F1 em 5-fold CV honesto
    (com multi-hot dentro da dobra para listas de etiquetas) + teste de leakage na ausencia.
    """
    df_d = df.drop_duplicates().copy().reset_index(drop=True)
    y = df_d["Quadrant"].astype(str).to_numpy()
    tag_cols = {"Moods", "MoodsAll", "Genres", "Themes", "Styles"}
    resultados = []

    for col in df_d.columns:
        if col == "Quadrant":
            continue
        s = df_d[col]
        if 0 < s.isna().sum() < len(df_d):
            p_na, _, v_na = _cramers_v_bergsma(s.isna().to_numpy(), y)
        else:
            p_na, v_na = 1.0, 0.0

        if col in tag_cols:
            fk, fl, al = _cv_coluna_isolada(s, y, "multietiqueta")
            resultados.append({
                "coluna": col, "tipo_analise": "multi-etiqueta (multi-hot CV)",
                "medida_efeito": "CV Macro-F1 (LR)", "efeito": round(fl, 4),
                "cv5_knn_macro_f1": round(fk, 4), "cv5_lr_macro_f1": round(fl, 4),
                "best_cv_macro_f1": round(max(fk, fl), 4), "cv5_lr_acc": round(al, 4),
                "missing_cramers_v": round(v_na, 4), "missing_p": round(p_na, 5),
                "detalhe_estatistico": f"kNN={fk:.3f}, LR={fl:.3f}",
            })
        elif pd.api.types.is_numeric_dtype(s) or col in ("Year", "LowestYear", "ActualYear"):
            num_s = s if pd.api.types.is_numeric_dtype(s) else s.apply(extrair_ano)
            eta2 = _eta2(y, num_s.to_numpy(dtype=float))
            H, p_kw, eps2 = _kruskal_eps2(y, num_s.to_numpy(dtype=float))
            fk, fl, al = _cv_coluna_isolada(num_s, y, "numerica")
            resultados.append({
                "coluna": col, "tipo_analise": "numerica",
                "medida_efeito": "sqrt(eta^2)", "efeito": round(float(np.sqrt(eta2)), 4),
                "cv5_knn_macro_f1": round(fk, 4), "cv5_lr_macro_f1": round(fl, 4),
                "best_cv_macro_f1": round(max(fk, fl), 4), "cv5_lr_acc": round(al, 4),
                "missing_cramers_v": round(v_na, 4), "missing_p": round(p_na, 5),
                "detalhe_estatistico": f"eta2={eta2:.3f}, KW_eps2={eps2:.3f}, p={p_kw:.2e}",
            })
        else:
            s_fill = s.fillna("__MISSING__").astype(str)
            p_c, _, v_corr = _cramers_v_bergsma(s_fill.to_numpy(), y)
            u_t = _theils_u(y, s_fill.to_numpy())
            lam = _goodman_kruskal_lambda(y, s_fill.to_numpy())
            fk, fl, al = _cv_coluna_isolada(s, y, "categorica")
            resultados.append({
                "coluna": col, "tipo_analise": "categorica / ID",
                "medida_efeito": "V Cramer (Bergsma)", "efeito": round(v_corr, 4),
                "cv5_knn_macro_f1": round(fk, 4), "cv5_lr_macro_f1": round(fl, 4),
                "best_cv_macro_f1": round(max(fk, fl), 4), "cv5_lr_acc": round(al, 4),
                "missing_cramers_v": round(v_na, 4), "missing_p": round(p_na, 5),
                "detalhe_estatistico": f"V_corr={v_corr:.3f}, U={u_t:.3f}, lam={lam:.3f}",
            })

    res_df = pd.DataFrame(resultados).sort_values("best_cv_macro_f1", ascending=False).reset_index(drop=True)
    res_df.to_csv(os.path.join(OUT_DIR, "section03_target_association.csv"), index=False)

    # Lista fundamentada de colunas a descartar (3.2 + 3.3)
    descarte = [
        ("Audio_Song", "Identificador de ficheiro (chave)"),
        ("Lyric_Song", "Identificador de ficheiro (chave)"),
        ("AllMusic Id", "Identificador de catalogo (contem sentinela 'not_found')"),
        ("AllMusic Extraction Date", "Administrativa (90.6% Old; proxy do lote de recolha)"),
        ("Artist", "Chave de agrupamento Artist-Disjoint; memoriza estilo do artista"),
        ("Title", "Identificador textual livre"),
        ("Sample", "Administrativa quase constante (99.2% dos nao-nulos = 1.0; NaN no lote New)"),
        ("SampleURL", "URL administrativo unico por musica"),
        ("AppearancesTrackIDs", "IDs de catalogo de outras edicoes (risco de atalho/duplicados)"),
        ("AppearancesAlbumIDs", "IDs de catalogo de albuns"),
        ("num_Genres", "Quase vazia (99.3% NaN)"),
        ("num_MoodsAll", "Quase vazia (99.3% NaN) e derivada de MoodsAll"),
        ("Moods", "FUGA DIRETA DO ALVO: etiquetas emocionais usadas com Warriner para construir Quadrant (CV F1=89.4%)"),
        ("MoodsAll", "FUGA DIRETA DO ALVO: vocabulario completo de humor origem do alvo (CV F1=90.5%)"),
        ("MoodsAllWeights", "FUGA DIRETA DO ALVO: pesos das etiquetas de humor"),
        ("Relevance", "FUGA DE RECUPERACAO: score de pesquisa AllMusic varia fortemente por quadrante (KW eps^2=0.313, p<1e-50) e nao existe para musicas novas"),
        ("Themes", "FUGA SEMANTICA / CATALOGO: temas afetivos ('Feeling Blue', 'Heartache'; CV F1=65.9%) e ausencia dependente do quadrante (V=0.19)"),
        ("ThemeWeights", "Pesos de Themes (fuga + erros C7)"),
        ("GenreWeights", "Pesos de catalogo indisponiveis fora da AllMusic + erros C7"),
        ("StyleWeights", "Pesos de catalogo indisponiveis fora da AllMusic + erros C7"),
    ]
    pd.DataFrame(descarte, columns=["coluna", "motivo_descarte"]).to_csv(
        os.path.join(OUT_DIR, "section03_discard_list.csv"), index=False
    )

    # Grafico de barras ordenado (3.3)
    plot_df = res_df.sort_values("best_cv_macro_f1", ascending=True)
    fuga_set = {"Moods", "MoodsAll", "MoodsAllWeights", "Relevance", "Themes", "ThemeWeights"}
    cuidado_set = {"Styles", "Genres", "Artist"}
    cores = ["#c0392b" if c in fuga_set else ("#e67e22" if c in cuidado_set else "#2b6cb0") for c in plot_df["coluna"]]
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ax.barh(plot_df["coluna"], plot_df["best_cv_macro_f1"], color=cores, alpha=0.88)
    ax.axvline(0.142, color="#555", linestyle="--", lw=1.2, label="Maioritario (0.142)")
    ax.axvline(0.250, color="#888", linestyle=":", lw=1.1, label="Acaso uniforme (0.250)")
    for idx, (_, r) in enumerate(plot_df.iterrows()):
        ax.text(r["best_cv_macro_f1"] + 0.008, idx, f"{r['best_cv_macro_f1']:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, min(1.05, plot_df["best_cv_macro_f1"].max() + 0.12))
    ax.set_xlabel("Macro-F1 em 5-Fold CV Estratificado (coluna isolada, treino)")
    ax.set_title("Seccao 3.3 — Associacao de Cada Coluna Isolada com Quadrant\n(Vermelho = leakage; Laranja = taxonomia/identidade forte; Azul = restante)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section03_target_association.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\n3.3 Top 10 Colunas com Maior Poder Preditivo em 5-Fold CV Honesto (Treino):")
    print(res_df.head(10)[["coluna", "tipo_analise", "best_cv_macro_f1", "missing_cramers_v", "detalhe_estatistico"]].to_string(index=False))
    return res_df


def tarefa_3_5_analise_artistas(meta_df, test_songs_df):
    """
    Tarefa 3.5:
    Contar musicas por artista e calcular sobreposicao treino/teste tanto em strings brutas
    como apos canonizacao de grafias (necessaria para a Seccao 8).
    """
    meta_dedup = meta_df.drop_duplicates(subset=["Audio_Song"]).copy()
    meta_dedup["Artist_canon"] = _normalizar_artistas(meta_dedup)
    is_test = meta_dedup["Audio_Song"].isin(test_songs_df["Audio_Song"])
    res = {}
    for rotulo, col in [("bruto", "Artist"), ("canonizado", "Artist_canon")]:
        vc = meta_dedup[col].value_counts()
        te = meta_dedup[is_test]
        tr = meta_dedup[~is_test]
        comuns = set(te[col]).intersection(set(tr[col]))
        n_part = int(te[col].isin(comuns).sum())
        pct = 100.0 * n_part / len(te)
        res[rotulo] = {
            "artistas_unicos_total": int(len(vc)),
            "artistas_treino": int(tr[col].nunique()),
            "artistas_teste": int(te[col].nunique()),
            "artistas_comuns": int(len(comuns)),
            "musicas_teste_partilhadas": n_part,
            "pct_partilhada": round(pct, 2),
            "min": int(vc.min()),
            "mediana": float(vc.median()),
            "media": round(float(vc.mean()), 2),
            "max": int(vc.max()),
            "top_artista": str(vc.index[0]),
            "artistas_1_musica_pct": round(100.0 * (vc == 1).mean(), 2),
        }
    print("\n3.5 Analise de Artistas (Bruto vs Canonizado):")
    for k, v in res.items():
        print(f" - [{k}] unicos={v['artistas_unicos_total']} (max={v['max']} {v['top_artista']}), "
              f"comuns={v['artistas_comuns']}, teste partilhado={v['musicas_teste_partilhadas']}/409 ({v['pct_partilhada']:.2f}%)")
    _save_json(res, os.path.join(OUT_DIR, "section03_artist_stats.json"))
    return res


# ==============================================================================
# TAREFA 4: LIMPEZA DE DADOS (CLEANING — SEM NUNCA CONSULTAR truth/)
# ==============================================================================
def _similaridade_acustica(path_a, path_b):
    if not path_a or not path_b:
        return None
    try:
        vecs = []
        for p in (path_a, path_b):
            y, sr = sf.read(str(p), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != 22050:
                import soxr
                y = soxr.resample(y, sr, 22050, quality="MQ")
            mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mfcc=20)
            chroma = librosa.feature.chroma_stft(y=y, sr=22050)
            v = np.concatenate([mfcc.mean(1), mfcc.std(1), chroma.mean(1), chroma.std(1)])
            vecs.append(v / (np.linalg.norm(v) + 1e-12))
        return float(np.dot(vecs[0], vecs[1]))
    except Exception:
        return None


def tarefa_4_1_identificar_duplicados(df, test_songs_df):
    """
    Tarefa 4.1:
    Comparar os 4 tipos de evidencia (identificadores, artista+titulo, letras, audio),
    identificar TODAS as sobreposicoes na fronteira de teste e quantificar variacoes
    de grafia dos artistas (Levenshtein e Jaro-Winkler).
    """
    test_ids = set(test_songs_df["Audio_Song"].astype(str))
    dup_mask = df.duplicated(keep="first")
    dup_total = int(dup_mask.sum())
    dup_train = int((dup_mask & ~df["Audio_Song"].isin(test_ids)).sum())
    dup_test = int((dup_mask & df["Audio_Song"].isin(test_ids)).sum())

    df_d = df.drop_duplicates().copy().reset_index(drop=True)
    df_d["is_test"] = df_d["Audio_Song"].isin(test_ids)
    df_d["art_canon"] = _normalizar_artistas(df_d)
    df_d["tit_base"] = df_d["Title"].apply(_titulo_base)

    audio_md5s, lyric_texts, lyric_md5s, audio_paths = [], [], [], []
    for _, r in df_d.iterrows():
        ap = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "audio"), r["Audio_Song"], ".mp3")
        lp = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "lyrics"), r["Lyric_Song"], ".txt")
        audio_paths.append(ap)
        audio_md5s.append(hashlib.md5(open(ap, "rb").read()).hexdigest() if ap else None)
        if lp:
            txt = open(lp, "r", encoding="utf-8-sig", errors="replace").read()
            lyric_texts.append(txt)
            norm = re.sub(r"\W+", " ", txt.lower()).strip()
            lyric_md5s.append(hashlib.md5(norm.encode("utf-8")).hexdigest())
        else:
            lyric_texts.append("")
            lyric_md5s.append(None)

    df_d["audio_md5"] = audio_md5s
    df_d["lyric_norm_md5"] = lyric_md5s
    pair_ev = defaultdict(set)

    # Evidencia 1: Identificadores (AllMusic Id + AppearancesTrackIDs)
    id_map = defaultdict(list)
    for idx, r in df_d.iterrows():
        ids = set()
        am = str(r["AllMusic Id"]).strip()
        if am and am.lower() != "not_found":
            ids.add(am)
        if pd.notna(r["AppearancesTrackIDs"]):
            for x in str(r["AppearancesTrackIDs"]).split(","):
                xs = x.strip()
                if xs and xs.lower() != "not_found":
                    ids.add(xs)
        for tid in ids:
            id_map[tid].append(idx)
    for idxs in id_map.values():
        if len(idxs) > 1:
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    pair_ev[(min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i]))].add("identifiers")

    # Evidencia 2: Artista + Titulo (exato base e fuzzy Jaro-Winkler)
    for _, g in df_d.groupby(["art_canon", "tit_base"]):
        if len(g) > 1:
            idxs = g.index.tolist()
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    pair_ev[(min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i]))].add("artist_title")
    for _, g in df_d.groupby("art_canon"):
        if len(g) > 1:
            idxs = g.index.tolist()
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    i, j = idxs[a_i], idxs[b_i]
                    t1, t2 = df_d.at[i, "tit_base"], df_d.at[j, "tit_base"]
                    if t1 and t2 and (
                        JaroWinkler.normalized_similarity(t1, t2) >= 0.88
                        or (min(len(t1), len(t2)) >= 8 and (t1 in t2 or t2 in t1))
                    ):
                        pair_ev[(min(i, j), max(i, j))].add("artist_title_fuzzy")

    # Evidencia 3: Letras (MD5 normalizado + TF-IDF cosseno >= 0.85)
    for h, g in df_d.groupby("lyric_norm_md5"):
        if h and len(g) > 1:
            idxs = g.index.tolist()
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    pair_ev[(min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i]))].add("lyrics_exact")
    vec_l = TfidfVectorizer(min_df=2, max_features=8000, sublinear_tf=True)
    Xl = vec_l.fit_transform(lyric_texts)
    sim_l = (Xl @ Xl.T).toarray()
    np.fill_diagonal(sim_l, 0.0)
    hi_i, hi_j = np.where(np.triu(sim_l >= 0.85, k=1))
    for i, j in zip(hi_i.tolist(), hi_j.tolist()):
        pair_ev[(i, j)].add("lyrics_tfidf_ge85")

    # Evidencia 4: Audio (MD5 identico + similaridade acustica nos pares candidatos)
    for h, g in df_d.groupby("audio_md5"):
        if h and len(g) > 1:
            idxs = g.index.tolist()
            for a_i in range(len(idxs)):
                for b_i in range(a_i + 1, len(idxs)):
                    pair_ev[(min(idxs[a_i], idxs[b_i]), max(idxs[a_i], idxs[b_i]))].add("audio_exact_md5")

    grupos_rows = []
    remover_treino_fronteira = set()
    remover_treino_interno = set()

    for (i, j), evs in sorted(pair_ev.items()):
        r1, r2 = df_d.iloc[i], df_d.iloc[j]
        aud_eq = r1["audio_md5"] == r2["audio_md5"]
        aud_sim = 1.0 if aud_eq else _similaridade_acustica(audio_paths[i], audio_paths[j])
        same_art = r1["art_canon"] == r2["art_canon"]
        cross = bool(r1["is_test"] != r2["is_test"])
        t1_l, t2_l = str(r1["Title"]).lower(), str(r2["Title"]).lower()
        is_remix = any(kw in t1_l or kw in t2_l for kw in ("remix", "dub", "edit", "live", "extended", "acoustic"))

        if aud_eq or (aud_sim is not None and aud_sim >= 0.992 and same_art):
            tipo = "mesma_gravacao_id_diferente"
        elif same_art and is_remix:
            tipo = "remix_edicao_ou_ao_vivo"
        elif same_art:
            tipo = "mesmo_artista_mesma_cancao"
        else:
            tipo = "cover_ou_dueto_mesma_letra"

        if cross and tipo in ("mesma_gravacao_id_diferente", "remix_edicao_ou_ao_vivo", "mesmo_artista_mesma_cancao"):
            remover_treino_fronteira.add(r1["Audio_Song"] if not r1["is_test"] else r2["Audio_Song"])
        elif (not cross) and (not r1["is_test"]) and tipo == "mesma_gravacao_id_diferente":
            c1, c2 = r1.notna().sum(), r2.notna().sum()
            remover_treino_interno.add(r2["Audio_Song"] if c1 >= c2 else r1["Audio_Song"])

        grupos_rows.append({
            "song_1": r1["Audio_Song"], "song_2": r2["Audio_Song"],
            "artist_1": r1["Artist"], "artist_2": r2["Artist"],
            "title_1": r1["Title"], "title_2": r2["Title"],
            "quad_1": r1["Quadrant"], "quad_2": r2["Quadrant"],
            "test_1": bool(r1["is_test"]), "test_2": bool(r2["is_test"]),
            "cruza_fronteira_teste": cross,
            "ev_ids": "identifiers" in evs,
            "ev_art_tit": ("artist_title" in evs) or ("artist_title_fuzzy" in evs),
            "ev_letras": ("lyrics_exact" in evs) or ("lyrics_tfidf_ge85" in evs),
            "cos_letras": round(float(sim_l[i, j]), 4),
            "ev_audio_md5": aud_eq,
            "sim_acustica": round(aud_sim, 4) if aud_sim is not None else None,
            "tipo": tipo,
        })

    dup_df = pd.DataFrame(grupos_rows).sort_values(["cruza_fronteira_teste", "tipo", "sim_acustica"], ascending=[False, True, False])
    dup_df.to_csv(os.path.join(OUT_DIR, "section04_duplicate_groups.csv"), index=False)
    fronteira_df = dup_df[dup_df["cruza_fronteira_teste"]].copy()
    fronteira_df.to_csv(os.path.join(OUT_DIR, "section04_test_boundary_overlaps.csv"), index=False)

    # 4.1.5 Variacoes de grafia nos artistas (canonizacao + Levenshtein/Jaro-Winkler)
    art_grupos = df_d.groupby("art_canon")["Artist"].unique()
    multi_grafia = {k: list(v) for k, v in art_grupos.items() if len(v) > 1}
    canons = sorted(art_grupos.index.tolist())
    pares_fuzzy = []
    for i in range(len(canons)):
        for j in range(i + 1, len(canons)):
            a, b = canons[i], canons[j]
            if a and b and a[0] == b[0] and abs(len(a) - len(b)) <= 3 and min(len(a), len(b)) >= 5:
                lev = Levenshtein.distance(a, b)
                jw = JaroWinkler.normalized_similarity(a, b)
                if lev <= 2 and jw >= 0.92:
                    pares_fuzzy.append({"canon_1": a, "canon_2": b, "lev": lev, "jw": round(jw, 4)})

    res = {
        "linhas_identicas_total": dup_total, "linhas_identicas_treino": dup_train, "linhas_identicas_teste": dup_test,
        "pares_candidatos": int(len(dup_df)),
        "contagem_por_tipo": dup_df["tipo"].value_counts().to_dict(),
        "conflitos_fronteira_total": int(len(fronteira_df)),
        "remover_treino_fronteira": sorted(remover_treino_fronteira),
        "remover_treino_interno": sorted(remover_treino_interno),
        "artistas_multipla_grafia": len(multi_grafia),
        "artistas_brutos": int(df_d["Artist"].nunique()),
        "artistas_canonicos": int(df_d["art_canon"].nunique()),
        "pares_fuzzy_artistas": pares_fuzzy,
    }
    print(f"\n4.1 Duplicados: {dup_total} linhas identicas ({dup_train} treino, {dup_test} teste)")
    print(f" - Pares por tipo (4 evidencias): {res['contagem_por_tipo']}")
    print(f" - Pares que cruzam a fronteira de teste: {res['conflitos_fronteira_total']} | Removidos do treino: {res['remover_treino_fronteira']} + interno {res['remover_treino_interno']}")
    print(f" - Artistas escritos de mais de uma forma: {res['artistas_multipla_grafia']} ({res['artistas_brutos']} -> {res['artistas_canonicos']})")
    _save_json(res, os.path.join(OUT_DIR, "section04_duplicates.json"))
    return res


def tarefa_4_2_imputar_valores(df, estrategia_numerica="median"):
    """
    Tarefa 4.2:
    Classificar o mecanismo de valores em falta (MCAR, MAR, MNAR) estritamente a partir
    dos dados de treino (testes chi^2, Mann-Whitney U e mapa de ausencias) sem consultar truth/.
    """
    df_d = df.drop_duplicates().copy().reset_index(drop=True)
    df_d["art_canon"] = _normalizar_artistas(df_d)
    df_d["art_n"] = df_d["art_canon"].map(df_d["art_canon"].value_counts())

    evidencias = {}
    for col in ["Relevance", "ActualYear", "Genres", "Duration", "Year", "LowestYear", "Themes", "Styles", "Sample", "Moods"]:
        na = df_d[col].isna()
        if na.sum() == 0:
            continue
        p_ext, _, v_ext = _cramers_v_bergsma(na.to_numpy(), df_d["AllMusic Extraction Date"].to_numpy())
        p_q, _, v_q = _cramers_v_bergsma(na.to_numpy(), df_d["Quadrant"].to_numpy())
        old_m = df_d["AllMusic Extraction Date"] == "Old"
        na_old = df_d.loc[old_m, col].isna()
        if 0 < na_old.sum() < old_m.sum():
            p_q_old, _, v_q_old = _cramers_v_bergsma(na_old.to_numpy(), df_d.loc[old_m, "Quadrant"].to_numpy())
        else:
            p_q_old, v_q_old = 1.0, 0.0
        _, p_art = stats.mannwhitneyu(df_d.loc[na, "art_n"], df_d.loc[~na, "art_n"])
        evidencias[col] = {
            "em_falta": int(na.sum()),
            "pct_em_falta": round(100.0 * na.mean(), 2),
            "V_lote_extracao": round(v_ext, 4),
            "p_lote_extracao": float(p_ext),
            "V_quadrant": round(v_q, 4),
            "p_quadrant": float(p_q),
            "V_quadrant_lote_Old": round(v_q_old, 4),
            "p_quadrant_lote_Old": float(p_q_old),
            "p_mannwhitney_n_musicas_artista": float(p_art),
            "taxa_falta_artista_1musica": round(float(df_d.loc[df_d["art_n"] == 1, col].isna().mean()), 4),
            "taxa_falta_artista_multi": round(float(df_d.loc[df_d["art_n"] > 1, col].isna().mean()), 4),
            "taxa_falta_por_quadrante": {q: round(float(df_d.loc[df_d["Quadrant"] == q, col].isna().mean()), 4) for q in QUADRANTS},
        }
        if col == "Genres":
            evidencias[col]["genres_na_mas_weights_presente"] = int((df_d["Genres"].isna() & df_d["GenreWeights"].notna()).sum())

    # Mapa de valores em falta ordenado por lote de extracao e quadrante
    miss_cols = [c for c in df_d.columns if df_d[c].isna().any()]
    ord_df = df_d.copy()
    ord_df["_ext"] = (ord_df["AllMusic Extraction Date"] == "New").astype(int)
    ord_df["_nna"] = ord_df[miss_cols].isna().sum(axis=1)
    ord_df = ord_df.sort_values(["_ext", "Quadrant", "_nna"])
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.imshow(ord_df[miss_cols].isna().astype(int).to_numpy().T, aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_yticks(range(len(miss_cols)))
    ax.set_yticklabels(miss_cols, fontsize=8.5)
    ax.set_xlabel("Musicas de treino (n=914, ordenadas por lote Old->New e Quadrante)")
    ax.set_title("Seccao 4.2 — Mapa de Valores em Falta (Preto = Em Falta)", fontsize=11, fontweight="bold")
    n_old = int((ord_df["_ext"] == 0).sum())
    ax.axvline(n_old - 0.5, color="#c0392b", linestyle="--", lw=1.6)
    ax.text(n_old + 5, 1.0, "Lote New\n(MAR estrutural)", color="#c0392b", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_missingness_map.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    _save_json(evidencias, os.path.join(OUT_DIR, "section04_missingness_mechanisms.json"))
    print("\n4.2 Evidencias dos mecanismos de ausencia (treino):")
    for c in ["Relevance", "ActualYear", "Genres", "Duration"]:
        e = evidencias[c]
        print(f" - {c:11s}: {e['pct_em_falta']:5.1f}% NaN | V_lote={e['V_lote_extracao']:.3f} | V_Q(Old)={e['V_quadrant_lote_Old']:.3f} (p={e['p_quadrant_lote_Old']:.2e}) | art1={e['taxa_falta_artista_1musica']:.2f} vs multi={e['taxa_falta_artista_multi']:.2f} (p={e['p_mannwhitney_n_musicas_artista']:.2e})")
    return evidencias


def tarefa_4_3_detetar_e_corrigir_erros(df, return_masks=False):
    """
    Tarefa 4.3:
    Regras deterministicas de dominio (sem estatistica) aplicadas na ordem correta:
    1) Sentinelas (-1, 0, 9999) anulados PRIMEIRO (evita corromper 9999 -> 9.999 -> 599.94 s!).
    2) Conversao de milissegundos (> 10000 -> /1000) e minutos decimais (0 < d < 15 -> *60).
    3) ActualYear: nao-numericos ('195?'), sentinelas (0, 1900, 9999), futuros (> 2026) e ActualYear < LowestYear.
    4) AllMusic Id == 'not_found' e desalinhamento entre listas de etiquetas e pesos.
    """
    df_clean = df.copy()
    df_clean["Year_yr"] = df_clean["Year"].apply(extrair_ano)
    df_clean["LowestYear_yr"] = df_clean["LowestYear"].apply(extrair_ano)

    dur = pd.to_numeric(df_clean["Duration"], errors="coerce")
    m_dur_sent = dur.isin([-1.0, 0.0, 9999.0]) | (dur < 0)
    m_dur_ms = (dur > 10000.0) & (~m_dur_sent)
    m_dur_min = (dur > 0.0) & (dur < 15.0) & (~m_dur_sent)

    dur_c = dur.copy()
    dur_c.loc[m_dur_sent] = np.nan
    dur_c.loc[m_dur_ms] = dur_c.loc[m_dur_ms] / 1000.0
    dur_c.loc[m_dur_min] = dur_c.loc[m_dur_min] * 60.0
    df_clean["Duration"] = dur_c

    ay_raw = df_clean["ActualYear"]
    ay_num = pd.to_numeric(ay_raw, errors="coerce")
    m_ay_nonnum = ay_raw.notna() & ay_num.isna()
    m_ay_sent = ay_num.isin([0.0, 1900.0, 9999.0]) | (ay_num < 1901.0)
    m_ay_fut = (ay_num > 2026.0) & (~m_ay_sent)

    ay_c = ay_num.copy()
    ay_c.loc[m_ay_nonnum | m_ay_sent | m_ay_fut] = np.nan
    m_ay_lt_low = ay_c.notna() & df_clean["LowestYear_yr"].notna() & (ay_c < df_clean["LowestYear_yr"])
    ay_c.loc[m_ay_lt_low] = np.nan
    df_clean["ActualYear"] = ay_c

    m_am_nf = df_clean["AllMusic Id"].astype(str).str.strip().str.lower() == "not_found"
    df_clean.loc[m_am_nf, "AllMusic Id"] = np.nan

    masks_w = {}
    c7_total = 0
    for tags, pesos in [("MoodsAll", "MoodsAllWeights"), ("Genres", "GenreWeights"), ("Themes", "ThemeWeights"), ("Styles", "StyleWeights")]:
        if tags in df_clean.columns and pesos in df_clean.columns:
            mm = df_clean[tags].notna() & df_clean[pesos].notna() & (df_clean[tags].apply(conta_itens) != df_clean[pesos].apply(conta_itens))
            masks_w[pesos] = mm
            df_clean.loc[mm, pesos] = np.nan
            c7_total += int(mm.sum())

    masks = {
        "dur_ms": m_dur_ms, "dur_min": m_dur_min, "dur_sentinela": m_dur_sent,
        "ay_nao_numerico": m_ay_nonnum, "ay_sentinela": m_ay_sent, "ay_futuro": m_ay_fut,
        "ay_menor_lowest": m_ay_lt_low, "allmusic_not_found": m_am_nf,
        **{f"pesos_inconsistentes_{k}": v for k, v in masks_w.items()},
    }
    erros = {
        "duracao_ms": int(m_dur_ms.sum()),
        "duracao_min": int(m_dur_min.sum()),
        "duracao_sentinela": int(m_dur_sent.sum()),
        "ano_nao_numerico": int(m_ay_nonnum.sum()),
        "ano_sentinela": int(m_ay_sent.sum()),
        "ano_futuro": int(m_ay_fut.sum()),
        "ano_menor_lowest": int(m_ay_lt_low.sum()),
        "allmusic_not_found": int(m_am_nf.sum()),
        "pesos_inconsistentes_total": c7_total,
    }
    if return_masks:
        return df_clean, erros, masks
    return df_clean, erros


def tarefa_4_4_detetar_outliers(df):
    """
    Tarefa 4.4:
    1) Univariados (Z-score, MAD Modified Z-score, Tukey 1.5*IQR) em todas as colunas numericas
       (incluindo Duration bruto vs limpo vs log(Duration)) + boxplots com cercas de Tukey.
    2) Multivariados (k-means vs DBSCAN) com curvas de seleccao de parametros (k-distance,
       elbow/silhouette) e comparacao lado a lado em 2D.
    """
    df_d = df.drop_duplicates().copy().reset_index(drop=True)
    df_err, _ = tarefa_4_3_detetar_e_corrigir_erros(df_d)

    uni_cols = [
        ("Duration_bruto", pd.to_numeric(df_d["Duration"], errors="coerce")),
        ("Duration_limpo", df_err["Duration"]),
        ("log_Duration_limpo", np.log1p(df_err["Duration"].clip(lower=0))),
        ("Relevance", pd.to_numeric(df_err["Relevance"], errors="coerce")),
        ("ActualYear_limpo", df_err["ActualYear"]),
        ("Year_yr", df_err["Year_yr"]),
        ("LowestYear_yr", df_err["LowestYear_yr"]),
    ]
    uni_rows, uni_flags = [], {}
    for nome, ser in uni_cols:
        s = ser.dropna()
        v = s.to_numpy(dtype=float)
        mean, sd = float(np.mean(v)), float(np.std(v, ddof=1))
        med, smad = float(np.median(v)), _scaled_mad(v)
        q1, q3 = float(np.percentile(v, 25)), float(np.percentile(v, 75))
        iqr = q3 - q1
        zf = np.abs((v - mean) / (sd if sd > 0 else 1.0)) > 3.0
        mf = np.abs((v - med) / (smad if smad > 0 else 1.0)) > 3.5
        tf = (v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)
        uni_flags[nome] = {"vals": v, "z": zf, "mad": mf, "tukey": tf, "q1": q1, "q3": q3, "iqr": iqr}
        uni_rows.append({
            "coluna": nome, "n_obs": int(len(v)),
            "z_gt3": int(zf.sum()), "mad_gt3.5": int(mf.sum()), "tukey_1.5iqr": int(tf.sum()),
            "acordo_todos3": int((zf & mf & tf).sum()),
        })
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(os.path.join(OUT_DIR, "section04_univariate_outliers.csv"), index=False)

    # Boxplots com cercas de Tukey e criterios marcados (4.4.1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    rng = np.random.default_rng(SEED)
    for ax, nome in zip(axes.ravel(), ["Duration_limpo", "log_Duration_limpo", "Relevance", "ActualYear_limpo"]):
        info = uni_flags[nome]
        vals = info["vals"]
        lo_f, hi_f = info["q1"] - 1.5 * info["iqr"], info["q3"] + 1.5 * info["iqr"]
        ax.boxplot(vals, orientation="horizontal", widths=0.45, showfliers=False,
                   boxprops={"color": "#2c3e50"}, medianprops={"color": "#d95f02", "lw": 2})
        ax.axvline(lo_f, color="#7f8c8d", linestyle="--", lw=1.1, label="Cerca Tukey")
        ax.axvline(hi_f, color="#7f8c8d", linestyle="--", lw=1.1)
        m_all = info["z"] & info["mad"] & info["tukey"]
        m_mad = info["mad"] & ~info["z"]
        m_tuk = info["tukey"] & ~info["mad"] & ~info["z"]
        m_z = info["z"] & ~info["mad"]
        for mask, col, mk, lbl in [
            (m_tuk, "#3498db", "o", f"So Tukey ({m_tuk.sum()})"),
            (m_mad, "#e67e22", "^", f"MAD (& Tukey) ({m_mad.sum()})"),
            (m_z, "#9b59b6", "s", f"So Z ({m_z.sum()})"),
            (m_all, "#c0392b", "D", f"Todos 3 ({m_all.sum()})"),
        ]:
            if mask.any():
                ax.scatter(vals[mask], 1.0 + rng.uniform(-0.18, 0.18, size=mask.sum()),
                           c=col, marker=mk, s=32, alpha=0.85, label=lbl, zorder=5)
        ax.set_yticks([])
        ax.set_title(nome, fontsize=10, fontweight="bold")
        ax.legend(fontsize=7.5, loc="best")
    fig.suptitle("Seccao 4.4.1 — Outliers Univariados: Z-Score vs MAD vs Cercas de Tukey (Treino)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_univariate_outliers.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4.4.2-4.4.4 Multivariados: k-means vs DBSCAN em (Duration, Relevance) e (ActualYear, LowestYear)
    sub_dr = df_err[["Audio_Song", "Artist", "Title", "Quadrant", "Duration", "Relevance"]].dropna().copy()
    X_dr = RobustScaler().fit_transform(sub_dr[["Duration", "Relevance"]])
    min_samples = 5
    k_dists = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(X_dr).kneighbors(X_dr)[0][:, -1])
    ks = list(range(2, 10))
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X_dr)
        inertias.append(float(km.inertia_))
        sils.append(float(silhouette_score(X_dr, km.labels_)))
    best_k = ks[int(np.argmax(sils))]
    eps_dr = 1.15

    db_dr = DBSCAN(eps=eps_dr, min_samples=min_samples).fit(X_dr)
    km_dr = KMeans(n_clusters=best_k, n_init=20, random_state=SEED).fit(X_dr)
    km_dists = np.linalg.norm(X_dr - km_dr.cluster_centers_[km_dr.labels_], axis=1)
    km_flag = km_dists > np.percentile(km_dists, 97.5)
    sub_dr["db_label"], sub_dr["km_label"], sub_dr["km_flag"] = db_dr.labels_, km_dr.labels_, km_flag

    sub_yr = df_err[["Audio_Song", "Artist", "Title", "ActualYear", "LowestYear_yr"]].dropna().copy()
    X_yr = RobustScaler().fit_transform(sub_yr[["ActualYear", "LowestYear_yr"]])
    db_yr = DBSCAN(eps=0.35, min_samples=5).fit(X_yr)
    km_yr = KMeans(n_clusters=3, n_init=20, random_state=SEED).fit(X_yr)
    km_yr_dists = np.linalg.norm(X_yr - km_yr.cluster_centers_[km_yr.labels_], axis=1)
    km_yr_flag = km_yr_dists > np.percentile(km_yr_dists, 97.5)
    sub_yr["db_noise"] = db_yr.labels_ == -1
    sub_yr["km_flag"] = km_yr_flag
    sub_yr["yr_gap"] = sub_yr["ActualYear"] - sub_yr["LowestYear_yr"]

    # Curvas de escolha de parametros (4.4.2)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(k_dists, color="#2c3e50", lw=1.6)
    axes[0].axhline(eps_dr, color="#c0392b", linestyle="--", lw=1.3, label=f"eps={eps_dr}")
    axes[0].set_title(f"DBSCAN: distancia ao {min_samples}-esimo vizinho", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Pontos ordenados")
    axes[0].set_ylabel("Distancia (RobustScaler)")
    axes[0].legend(fontsize=8.5)
    axes[1].plot(ks, inertias, "o-", color="#2980b9", lw=1.6)
    axes[1].axvline(best_k, color="#c0392b", linestyle="--", lw=1.2, label=f"k={best_k}")
    axes[1].set_title("k-means: Curva Elbow (Inercia)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("k")
    axes[1].legend(fontsize=8.5)
    axes[2].plot(ks, sils, "s-", color="#27ae60", lw=1.6)
    axes[2].axvline(best_k, color="#c0392b", linestyle="--", lw=1.2, label=f"max silhueta k={best_k}")
    axes[2].set_title("k-means: Coeficiente de Silhueta", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("k")
    axes[2].legend(fontsize=8.5)
    fig.suptitle("Seccao 4.4.2 — Escolha de Parametros Multivariados em (Duration, Relevance)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_multivariate_params.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Comparacao lado a lado k-means vs DBSCAN (4.4.2-4.4.4)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    pal = ["#3498db", "#27ae60", "#9b59b6", "#f39c12", "#1abc9c"]
    for c in sorted(sub_dr["km_label"].unique()):
        m = (sub_dr["km_label"] == c) & (~sub_dr["km_flag"])
        axes[0, 0].scatter(sub_dr.loc[m, "Duration"], sub_dr.loc[m, "Relevance"], s=20, alpha=0.6, color=pal[c % len(pal)], label=f"Cluster {c}")
    axes[0, 0].scatter(sub_dr.loc[sub_dr["km_flag"], "Duration"], sub_dr.loc[sub_dr["km_flag"], "Relevance"], s=55, marker="x", color="#c0392b", lw=1.8, label=f"Sinalizados 2.5% ({sub_dr['km_flag'].sum()})")
    axes[0, 0].set_title(f"k-means (k={best_k}) em (Duration, Relevance)", fontsize=10, fontweight="bold")
    axes[0, 0].set_xlabel("Duration (s)")
    axes[0, 0].set_ylabel("Relevance")
    axes[0, 0].legend(fontsize=8)

    for c in sorted(sub_dr["db_label"].unique()):
        m = sub_dr["db_label"] == c
        if c == -1:
            axes[0, 1].scatter(sub_dr.loc[m, "Duration"], sub_dr.loc[m, "Relevance"], s=60, marker="x", color="#c0392b", lw=1.8, label=f"Ruido / isolados ({m.sum()})")
        else:
            axes[0, 1].scatter(sub_dr.loc[m, "Duration"], sub_dr.loc[m, "Relevance"], s=20, alpha=0.6, color=pal[c % len(pal)], label=f"Cluster {c} (n={m.sum()})")
    axes[0, 1].set_title(f"DBSCAN (eps={eps_dr}, min_samples=5) em (Duration, Relevance)", fontsize=10, fontweight="bold")
    axes[0, 1].set_xlabel("Duration (s)")
    axes[0, 1].set_ylabel("Relevance")
    axes[0, 1].legend(fontsize=8)

    for c in range(3):
        m = (km_yr.labels_ == c) & (~km_yr_flag)
        axes[1, 0].scatter(sub_yr.loc[m, "ActualYear"], sub_yr.loc[m, "LowestYear_yr"], s=20, alpha=0.55, color=pal[c], label=f"Cluster {c}")
    axes[1, 0].scatter(sub_yr.loc[km_yr_flag, "ActualYear"], sub_yr.loc[km_yr_flag, "LowestYear_yr"], s=55, marker="x", color="#c0392b", lw=1.8, label=f"k-means ({km_yr_flag.sum()})")
    axes[1, 0].plot([1950, 2012], [1950, 2012], "k--", lw=0.8, alpha=0.5)
    axes[1, 0].set_title("k-means (k=3) em (ActualYear, LowestYear)", fontsize=10, fontweight="bold")
    axes[1, 0].set_xlabel("ActualYear")
    axes[1, 0].set_ylabel("LowestYear")
    axes[1, 0].legend(fontsize=8)

    for c in sorted(np.unique(db_yr.labels_)):
        m = db_yr.labels_ == c
        if c == -1:
            axes[1, 1].scatter(sub_yr.loc[m, "ActualYear"], sub_yr.loc[m, "LowestYear_yr"], s=60, marker="x", color="#c0392b", lw=1.8, label=f"DBSCAN ruido ({m.sum()})")
        else:
            axes[1, 1].scatter(sub_yr.loc[m, "ActualYear"], sub_yr.loc[m, "LowestYear_yr"], s=20, alpha=0.55, color=pal[c % len(pal)], label=f"Cluster {c} (n={m.sum()})")
    axes[1, 1].plot([1950, 2012], [1950, 2012], "k--", lw=0.8, alpha=0.5)
    axes[1, 1].set_title("DBSCAN (eps=0.35, min_samples=5) em (ActualYear, LowestYear)", fontsize=10, fontweight="bold")
    axes[1, 1].set_xlabel("ActualYear")
    axes[1, 1].set_ylabel("LowestYear")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("Seccao 4.4 — Comparacao Lado a Lado: k-means vs DBSCAN (Treino)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_kmeans_vs_dbscan.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    res = {
        "univariados": uni_rows,
        "kmeans_best_k": best_k,
        "dbscan_dr_clusters": {str(k): int(v) for k, v in Counter(db_dr.labels_).items()},
        "dbscan_dr_ruido": sub_dr[sub_dr["db_label"] == -1][["Audio_Song", "Artist", "Title", "Duration", "Relevance"]].to_dict(orient="records"),
        "dbscan_yr_ruido_top": sub_yr[sub_yr["db_noise"]].sort_values("yr_gap", ascending=False).head(8).to_dict(orient="records"),
    }
    print("\n4.4 Outliers Univariados (Treino):")
    print(uni_df.to_string(index=False))
    print(f" - Multivariado (Duration, Relevance): k-means k={best_k} (sil={max(sils):.3f}) | DBSCAN clusters={res['dbscan_dr_clusters']}")
    _save_json(res, os.path.join(OUT_DIR, "section04_outliers.json"))
    return res


def tarefa_4_5_inspecionar_media(dataset_dir=None, metadata_df=None, test_songs_df=None):
    """
    Tarefa 4.5:
    Inspecionar capas de album (dimensoes, modos, faltas, repeticoes e fugas treino/teste)
    e todos os excertos audio de merge_ecac (duracao, sample rate, canais, RMS, ZCR, silencio).
    """
    if dataset_dir is None:
        dataset_dir = DATASET_DIR
    if metadata_df is None:
        metadata_df = pd.read_csv(os.path.join(ECAC_DIR, "metadata.csv"), encoding="utf-8")
    if test_songs_df is None:
        test_songs_df = pd.read_csv(os.path.join(ECAC_DIR, "test_songs.csv"), encoding="utf-8")

    meta_d = metadata_df.drop_duplicates(subset=["Audio_Song"]).copy().reset_index(drop=True)
    test_ids = set(test_songs_df["Audio_Song"].astype(str))

    # 1) Capas
    cov_rows = []
    hash_map = defaultdict(list)
    cov_missing = 0
    for _, r in meta_d.iterrows():
        sid = r["Audio_Song"]
        cp = _encontrar_ficheiro_media(os.path.join(dataset_dir, "album_covers"), sid, ".jpg")
        if not cp:
            cov_missing += 1
            continue
        md5 = hashlib.md5(open(cp, "rb").read()).hexdigest()
        hash_map[md5].append((sid, sid in test_ids))
        with Image.open(cp) as im:
            cov_rows.append({"Audio_Song": sid, "width": im.width, "height": im.height, "mode": im.mode})
    cov_df = pd.DataFrame(cov_rows)
    rep_groups = {h: v for h, v in hash_map.items() if len(v) > 1}
    cross_cov_groups = sum(1 for v in rep_groups.values() if any(t for _, t in v) and any(not t for _, t in v))
    cross_cov_test_songs = sum(sum(1 for _, t in v if t) for v in rep_groups.values() if any(t for _, t in v) and any(not t for _, t in v))

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    sc_df = cov_df.groupby(["width", "height"]).size().reset_index(name="n")
    sc = ax.scatter(sc_df["width"], sc_df["height"], s=np.clip(sc_df["n"] * 2.5, 18, 420), c=np.log1p(sc_df["n"]), cmap="viridis", alpha=0.82, edgecolor="#222", lw=0.4)
    md = max(cov_df["width"].max(), cov_df["height"].max()) + 20
    ax.plot([0, md], [0, md], "r--", lw=1.0, alpha=0.6, label="1:1 quadrado")
    plt.colorbar(sc, ax=ax, label="log(1 + n capas)")
    ax.set_xlabel("Largura (px)")
    ax.set_ylabel("Altura (px)")
    ax.set_title(f"Seccao 4.5 — Dimensoes das Capas de Album (n={len(cov_df)}, {cov_missing} em falta)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_cover_dimensions.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2) Audio (com cache rapido se ja extraido)
    aud_csv = os.path.join(OUT_DIR, "section04_audio_media_stats.csv")
    if os.path.isfile(aud_csv) and len(pd.read_csv(aud_csv)) == len(meta_d):
        aud_df = pd.read_csv(aud_csv)
    else:
        aud_rows = []
        for _, r in meta_d.iterrows():
            sid = r["Audio_Song"]
            ap = _encontrar_ficheiro_media(os.path.join(dataset_dir, "audio"), sid, ".mp3")
            if not ap:
                continue
            data, sr = sf.read(str(ap), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            aud_rows.append({
                "Audio_Song": sid, "sr": int(sr), "channels": int(data.shape[1]),
                "duration_s": round(len(mono) / float(sr), 3),
                "rms": float(np.sqrt(np.mean(mono ** 2))),
                "zcr": float(np.mean(np.diff(np.signbit(mono)))) if len(mono) > 1 else 0.0,
                "silence_frac": float(np.mean(np.abs(mono) < 1e-3)),
            })
        aud_df = pd.DataFrame(aud_rows)
        aud_df.to_csv(aud_csv, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.5))
    for ax, (col, lbl) in zip(axes.ravel(), [("duration_s", "Duracao do excerto (s)"), ("rms", "Amplitude RMS"), ("zcr", "Taxa de cruzamento por zero"), ("silence_frac", "Fracao de quase-silencio")]):
        vals = aud_df[col].to_numpy()
        ax.hist(vals, bins=35, color="#2b6cb0", edgecolor="white", alpha=0.85)
        ax.axvline(np.median(vals), color="#d95f02", linestyle="--", lw=1.4, label=f"med={np.median(vals):.3f}")
        ax.set_title(lbl, fontsize=10, fontweight="bold")
        ax.set_ylabel("Musicas")
        ax.legend(fontsize=8.5)
    fig.suptitle(f"Seccao 4.5 — Estatisticas dos Excertos Audio (MERGE-ECAC, n={len(aud_df)})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section04_audio_stats.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    non_30 = aud_df[(aud_df["duration_s"] < 28.0) | (aud_df["duration_s"] > 32.0)]
    res = {
        "capas_presentes": int(len(cov_df)), "capas_em_falta": int(cov_missing),
        "capas_modos": cov_df["mode"].value_counts().to_dict(),
        "grupos_capas_repetidas": int(len(rep_groups)),
        "ficheiros_capas_repetidas": int(sum(len(v) for v in rep_groups.values())),
        "grupos_capas_cruzam_fronteira_teste": int(cross_cov_groups),
        "musicas_teste_com_capa_identica_no_treino": int(cross_cov_test_songs),
        "audio_inspecionados": int(len(aud_df)),
        "audio_sample_rates": aud_df["sr"].value_counts().to_dict(),
        "audio_canais": aud_df["channels"].value_counts().to_dict(),
        "audio_duracao_min_med_max": [round(float(aud_df["duration_s"].min()), 3), round(float(aud_df["duration_s"].median()), 3), round(float(aud_df["duration_s"].max()), 3)],
        "audio_fora_30s": int(len(non_30)),
        "audio_fora_30s_exemplos": non_30[["Audio_Song", "duration_s", "sr", "rms"]].head(8).to_dict(orient="records"),
    }
    print(f"\n4.5 Media: {res['capas_presentes']} capas ({res['capas_em_falta']} em falta), {res['grupos_capas_repetidas']} grupos repetidos ({res['grupos_capas_cruzam_fronteira_teste']} cruzam fronteira de teste = {res['musicas_teste_com_capa_identica_no_treino']} musicas de teste)")
    print(f" - Audio: {res['audio_inspecionados']} MP3s, sample rates={res['audio_sample_rates']}, duracao min/med/max={res['audio_duracao_min_med_max']}, fora [28,32]s={res['audio_fora_30s']}")
    _save_json(res, os.path.join(OUT_DIR, "section04_media.json"))
    return res


def tarefa_4_6_limpar_dataset_completo(meta_train, meta_test, dup_info=None):
    """
    Tarefa 4.6:
    Aplicar as decisoes de 4.1 a 4.5 produzindo treino e teste limpos (SEM imputacao global
    pre-CV e SEM ler merge_original/). Limiares de extremos fisicos definidos apenas no treino.
    """
    train_clean = meta_train.drop_duplicates().copy().reset_index(drop=True)
    test_clean = meta_test.drop_duplicates().copy().reset_index(drop=True)

    drop_fronteira = set(dup_info["remover_treino_fronteira"]) if dup_info else {
        "MT0000271454", "MT0001134958", "MT0001284282", "MT0002294387",
        "MT0003503243", "MT0007132421", "MT0011957429",
    }
    drop_interno = set(dup_info["remover_treino_interno"]) if dup_info else {"A114-120"}
    n_drop_front = int(train_clean["Audio_Song"].isin(drop_fronteira).sum())
    n_drop_int = int(train_clean["Audio_Song"].isin(drop_interno).sum())
    train_clean = train_clean[~train_clean["Audio_Song"].isin(drop_fronteira | drop_interno)].copy().reset_index(drop=True)

    train_clean["Artist_canonical"] = _normalizar_artistas(train_clean)
    test_clean["Artist_canonical"] = _normalizar_artistas(test_clean)

    train_clean, err_tr = tarefa_4_3_detetar_e_corrigir_erros(train_clean)
    test_clean, err_te = tarefa_4_3_detetar_e_corrigir_erros(test_clean)

    # Anular apenas extremos fisicamente impossiveis (limiares definidos no treino, nunca em merge_original/)
    tr_ext_dur = train_clean["Duration"] > 1000.0
    te_ext_dur = test_clean["Duration"] > 1000.0
    tr_ext_rel = train_clean["Relevance"] > 1.6
    te_ext_rel = test_clean["Relevance"] > 1.6
    tr_ext_ay = train_clean["ActualYear"] < 1945.0
    te_ext_ay = test_clean["ActualYear"] < 1945.0

    train_clean.loc[tr_ext_dur, "Duration"] = np.nan
    test_clean.loc[te_ext_dur, "Duration"] = np.nan
    train_clean.loc[tr_ext_rel, "Relevance"] = np.nan
    test_clean.loc[te_ext_rel, "Relevance"] = np.nan
    train_clean.loc[tr_ext_ay, "ActualYear"] = np.nan
    test_clean.loc[te_ext_ay, "ActualYear"] = np.nan

    train_clean.to_csv(os.path.join(OUT_DIR, "section04_cleaned_train.csv"), index=False)
    test_clean.to_csv(os.path.join(OUT_DIR, "section04_cleaned_test.csv"), index=False)

    custos = [
        {"seccao": "4.1.1", "decisao": "Remover linhas identicas", "linhas_removidas_treino": int(meta_train.duplicated().sum()), "linhas_removidas_teste": int(meta_test.duplicated().sum()), "celulas_alteradas_treino": 0, "celulas_alteradas_teste": 0},
        {"seccao": "4.1.4", "decisao": "Remover contrapartes no treino de duplicados/remixes na fronteira de teste", "linhas_removidas_treino": n_drop_front, "linhas_removidas_teste": 0, "celulas_alteradas_treino": 0, "celulas_alteradas_teste": 0},
        {"seccao": "4.1.2", "decisao": "Remover gravacao identica duplicada dentro do treino", "linhas_removidas_treino": n_drop_int, "linhas_removidas_teste": 0, "celulas_alteradas_treino": 0, "celulas_alteradas_teste": 0},
        {"seccao": "4.1.5", "decisao": "Canonizar nomes de artistas para agrupamento CV", "linhas_removidas_treino": 0, "linhas_removidas_teste": 0, "celulas_alteradas_treino": int((train_clean["Artist"] != train_clean["Artist_canonical"]).sum()), "celulas_alteradas_teste": int((test_clean["Artist"] != test_clean["Artist_canonical"]).sum())},
        {"seccao": "4.3.1", "decisao": "Converter Duration (ms/min -> s) e anular sentinelas/anos futuros", "linhas_removidas_treino": 0, "linhas_removidas_teste": 0, "celulas_alteradas_treino": err_tr["duracao_ms"] + err_tr["duracao_min"] + err_tr["duracao_sentinela"] + err_tr["ano_nao_numerico"] + err_tr["ano_sentinela"] + err_tr["ano_futuro"], "celulas_alteradas_teste": err_te["duracao_ms"] + err_te["duracao_min"] + err_te["duracao_sentinela"] + err_te["ano_nao_numerico"] + err_te["ano_sentinela"] + err_te["ano_futuro"]},
        {"seccao": "4.3.2", "decisao": "Anular ActualYear < LowestYear e listas de pesos inconsistentes", "linhas_removidas_treino": 0, "linhas_removidas_teste": 0, "celulas_alteradas_treino": err_tr["ano_menor_lowest"] + err_tr["pesos_inconsistentes_total"], "celulas_alteradas_teste": err_te["ano_menor_lowest"] + err_te["pesos_inconsistentes_total"]},
        {"seccao": "4.4.5", "decisao": "Anular apenas extremos impossiveis (Dur>1000s, Rel>1.6, AY<1945); preservar extremos reais", "linhas_removidas_treino": 0, "linhas_removidas_teste": 0, "celulas_alteradas_treino": int(tr_ext_dur.sum() + tr_ext_rel.sum() + tr_ext_ay.sum()), "celulas_alteradas_teste": int(te_ext_dur.sum() + te_ext_rel.sum() + te_ext_ay.sum())},
    ]
    pd.DataFrame(custos).to_csv(os.path.join(OUT_DIR, "section04_cleaning_cost.csv"), index=False)
    print(f"\n4.6 Limpeza concluida (imputacao reservada para dentro das dobras CV): treino={len(train_clean)} linhas, teste={len(test_clean)} linhas")
    return train_clean, test_clean


# ==============================================================================
# TAREFA 5: DISTRIBUICAO DE CLASSES (CLASS DISTRIBUTION)
# ==============================================================================
def tarefa_5_distribuicao_classes(meta_all, train_clean=None, test_clean=None):
    """Tarefa 5: Distribuicao antes e depois da limpeza, razao maior/menor e baseline maioritario."""
    df_dedup = meta_all.drop_duplicates(subset=["Audio_Song"])
    dist_raw = meta_all["Quadrant"].value_counts().reindex(QUADRANTS)
    dist_uniq = df_dedup["Quadrant"].value_counts().reindex(QUADRANTS)
    if train_clean is not None and test_clean is not None:
        dist_clean = pd.concat([train_clean["Quadrant"], test_clean["Quadrant"]]).value_counts().reindex(QUADRANTS)
    else:
        dist_clean = dist_uniq

    maior, menor = int(dist_uniq.max()), int(dist_uniq.min())
    razao = maior / menor
    classe_maj = str(dist_uniq.idxmax())
    acuracia_maj = maior / len(df_dedup)
    macro_f1_maj = float(f1_score(df_dedup["Quadrant"], [classe_maj] * len(df_dedup), average="macro"))

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    x = np.arange(len(QUADRANTS))
    w = 0.27
    ax.bar(x - w, dist_raw.values, width=w, color="#95a5a6", label=f"Tabela bruta (n={int(dist_raw.sum())})")
    ax.bar(x, dist_uniq.values, width=w, color="#2b6cb0", label=f"Musicas unicas (n={int(dist_uniq.sum())})")
    ax.bar(x + w, dist_clean.values, width=w, color="#27ae60", label=f"Apos limpeza (n={int(dist_clean.sum())})")
    for i in range(len(QUADRANTS)):
        ax.text(i - w, dist_raw.values[i] + 8, str(int(dist_raw.values[i])), ha="center", fontsize=8)
        ax.text(i, dist_uniq.values[i] + 8, str(int(dist_uniq.values[i])), ha="center", fontsize=8)
        ax.text(i + w, dist_clean.values[i] + 8, str(int(dist_clean.values[i])), ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(QUADRANTS, fontsize=10, fontweight="bold")
    ax.set_ylabel("Numero de musicas")
    ax.set_ylim(0, dist_raw.max() + 70)
    ax.set_title(f"Seccao 5 — Distribuicao de Classes Antes e Apos Limpeza (Razao = {razao:.2f}:1)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section05_class_distribution.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    res = {
        "distribuicao_unica": {q: int(dist_uniq[q]) for q in QUADRANTS},
        "distribuicao_limpa": {q: int(dist_clean[q]) for q in QUADRANTS},
        "razao": round(razao, 2),
        "classe_maioritaria": classe_maj,
        "acuracia_maioritaria": round(acuracia_maj, 4),
        "macro_f1_maioritaria": round(macro_f1_maj, 4),
        "balanced_accuracy_maioritaria": 0.25,
    }
    print(f"\n5. Distribuicao de Classes (unicas={len(df_dedup)}): {res['distribuicao_unica']} | Razao={razao:.2f}:1")
    print(f" - Classificador Maioritario ({classe_maj}) -> Acuracia: {acuracia_maj*100:.2f}%, Macro-F1: {macro_f1_maj*100:.2f}%, BalAcc: 25.00%")
    _save_json(res, os.path.join(OUT_DIR, "section05_class_distribution.json"))
    return res


# ==============================================================================
# TAREFA 6: AVALIACAO DA LIMPEZA COM GROUND TRUTH (INSTRUMENTO DE AVALIACAO)
# ==============================================================================
def tarefa_6_avaliar_limpeza_truth(meta_all=None, meta_train=None, truth_dir=None):
    """
    Tarefa 6:
    Avaliar TODOS os detetores da Seccao 4 como classificadores contra truth_cells.csv e
    truth_rows.csv (TP, FP, FN, Precisao, Recall, F1, grafico de Recall, curva PR),
    inspecionar 10 registos sinalizados ausentes de truth/ (6.2) e comparar 4 metodos de
    imputacao ajustados apenas no treino contra valores reais reportando MAE, RMSE e Bias (6.3).
    """
    if truth_dir is None:
        truth_dir = TRUTH_DIR
    if meta_all is None:
        meta_all = pd.read_csv(os.path.join(ECAC_DIR, "metadata.csv"), encoding="utf-8")
    if meta_train is None:
        tests = pd.read_csv(os.path.join(ECAC_DIR, "test_songs.csv"), encoding="utf-8")
        train_ids = set(meta_all.loc[~meta_all["Audio_Song"].isin(tests["Audio_Song"]), "Audio_Song"].astype(str))
    else:
        train_ids = set(meta_train["Audio_Song"].astype(str))

    tc = pd.read_csv(os.path.join(truth_dir, "truth_cells.csv"), encoding="utf-8")
    tr_rows = pd.read_csv(os.path.join(truth_dir, "truth_rows.csv"), encoding="utf-8")

    meta_d = meta_all.drop_duplicates().copy().reset_index(drop=True)
    meta_err, _, masks = tarefa_4_3_detetar_e_corrigir_erros(meta_d, return_masks=True)
    sids = meta_d["Audio_Song"].astype(str)
    tr_mask = sids.isin(train_ids)

    # Detetores da Seccao 4
    det_a1 = set(meta_all[meta_all.duplicated(keep="first")]["Audio_Song"].astype(str))
    meta_d["art_canon"] = _normalizar_artistas(meta_d)
    art_modal = meta_d.groupby("art_canon")["Artist"].agg(lambda s: s.value_counts().index[0])
    det_a2 = set()
    for _, r in meta_d.iterrows():
        raw_a = str(r["Artist"])
        if (
            raw_a != art_modal[r["art_canon"]]
            or ("  " in raw_a) or (raw_a != raw_a.strip())
            or (raw_a.islower() and len(raw_a) > 2)
            or (raw_a.isupper() and len(raw_a) > 4 and raw_a not in ("ABBA", "AC/DC", "INXS", "N.W.A", "R.E.M."))
            or raw_a.lower().endswith(", the")
        ):
            det_a2.add((r["Audio_Song"], "Artist"))

    suffix_pat = re.compile(r"(\s+-\s*(remaster|live|radio|single|album|remix|edit|acoustic|mono|stereo|version)|\s*[\(\[].*?(remaster|live|remix|edit|version).*?[\)\]])", re.I)
    det_a3 = set()
    for _, r in meta_d.iterrows():
        t = str(r["Title"])
        if ("  " in t) or (t != t.strip()) or (t.islower() and len(t) > 2) or (t.isupper() and len(t) > 4) or bool(suffix_pat.search(t)) or ("\u2019" in t):
            det_a3.add((r["Audio_Song"], "Title"))

    det_c1 = {(sid, "Duration") for sid in sids[masks["dur_ms"]]}
    det_c2 = {(sid, "Duration") for sid in sids[masks["dur_min"]]}
    det_c3 = {(sid, "Duration") for sid in sids[masks["dur_sentinela"]]} | {(sid, "ActualYear") for sid in sids[masks["ay_sentinela"] | masks["ay_nao_numerico"]]}
    det_c4 = {(sid, "ActualYear") for sid in sids[masks["ay_futuro"]]}
    det_c6 = {(sid, "ActualYear") for sid in sids[masks["ay_menor_lowest"]]}
    det_c7 = set()
    for wcol in ("MoodsAllWeights", "GenreWeights", "ThemeWeights", "StyleWeights"):
        det_c7 |= {(sid, wcol) for sid in sids[masks[f"pesos_inconsistentes_{wcol}"]]}

    det_h_uni = (
        {(sid, "Duration") for sid in sids[meta_err["Duration"] > 1000.0]}
        | {(sid, "Relevance") for sid in sids[meta_err["Relevance"] > 1.6]}
        | {(sid, "ActualYear") for sid in sids[meta_err["ActualYear"] < 1945.0]}
    )
    yr_sub = meta_err[["Audio_Song", "ActualYear", "LowestYear_yr"]].dropna()
    sc_yr = RobustScaler().fit(yr_sub[yr_sub["Audio_Song"].isin(train_ids)][["ActualYear", "LowestYear_yr"]])
    db_yr = DBSCAN(eps=0.35, min_samples=5).fit(sc_yr.transform(yr_sub[["ActualYear", "LowestYear_yr"]]))
    det_h_mv = {(sid, "LowestYear") for sid, lbl in zip(yr_sub["Audio_Song"], db_yr.labels_) if lbl == -1}

    def _tset(codes):
        sub = tc[tc["defect_code"].isin(codes)]
        return set(zip(sub["song_id"].astype(str), sub["column"].astype(str)))

    def _eval(nome, pred_s, true_s):
        tp, fp, fn = len(pred_s & true_s), len(pred_s - true_s), len(true_s - pred_s)
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        return {"familia": nome, "truth_n": len(true_s), "sinalizados": len(pred_s), "TP": tp, "FP": fp, "FN": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    eval_rows = [
        _eval("A1 (Duplicados exatos)", det_a1, set(tr_rows[tr_rows["defect_code"] == "A1"]["song_id"].astype(str))),
        _eval("A2 (Grafia artista)", det_a2, _tset(["A2"])),
        _eval("A3 (Variantes titulo)", det_a3, _tset(["A3"])),
        _eval("C1 (Duration ms)", det_c1, _tset(["C1"])),
        _eval("C2 (Duration min)", det_c2, _tset(["C2"])),
        _eval("C3 (Sentinelas)", det_c3, _tset(["C3"])),
        _eval("C4 (Anos futuros)", det_c4, _tset(["C4"])),
        _eval("C6 (ActualYear<Lowest)", det_c6, _tset(["C6"])),
        _eval("C7 (Pesos desalinhados)", det_c7, _tset(["C7"])),
        _eval("H3-H5 (Extremos univ.)", det_h_uni, _tset(["H3", "H4", "H5"])),
        _eval("H1-H2 (Isolados multiv.)", det_h_mv, _tset(["H1", "H2"])),
    ]
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(os.path.join(OUT_DIR, "section06_detector_evaluation.csv"), index=False)

    # Grafico 6.1a: Recall e Precisao por familia de defeito
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    x, w = np.arange(len(eval_df)), 0.38
    ax.bar(x - w / 2, eval_df["recall"], width=w, color="#2b6cb0", label="Recall")
    ax.bar(x + w / 2, eval_df["precision"], width=w, color="#dd6b20", label="Precisao")
    for i, r in eval_df.iterrows():
        ax.text(i - w / 2, r["recall"] + 0.02, f"{r['recall']:.2f}", ha="center", fontsize=7.5)
        ax.text(i + w / 2, r["precision"] + 0.02, f"{r['precision']:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(eval_df["familia"], rotation=32, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Pontuacao")
    ax.set_title("Seccao 6.1 — Recall e Precisao dos Detetores por Familia de Defeito (vs truth/)", fontsize=11, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section06_recall_by_family.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Grafico 6.1b: Curva Precision-Recall do detetor MAD continuo em Duration bruto
    dur_raw = pd.to_numeric(meta_d["Duration"], errors="coerce")
    dur_tr = dur_raw[tr_mask].dropna().to_numpy(dtype=float)
    med_r, smad_r = float(np.median(dur_tr)), _scaled_mad(dur_tr)
    ok_d = dur_raw.notna()
    y_true_anom = np.array([1 if (sid, "Duration") in _tset(["C1", "C2", "C3", "H3"]) else 0 for sid in sids[ok_d]])
    y_score_mad = np.abs(dur_raw[ok_d].to_numpy(dtype=float) - med_r) / smad_r
    prec_c, rec_c, _ = precision_recall_curve(y_true_anom, y_score_mad)
    ap = float(average_precision_score(y_true_anom, y_score_mad))
    op_m = y_score_mad > 3.5
    op_tp = int(np.sum(op_m & (y_true_anom == 1)))
    op_p, op_r = op_tp / max(int(op_m.sum()), 1), op_tp / max(int(y_true_anom.sum()), 1)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(rec_c, prec_c, color="#2b6cb0", lw=2.0, label=f"MAD |M| em Duration bruto (AP={ap:.3f})")
    ax.scatter([op_r], [op_p], color="#c0392b", s=95, zorder=5, label=f"Ponto operativo |M|>3.5 (P={op_p:.2f}, R={op_r:.2f})")
    ax.axhline(float(y_true_anom.mean()), color="#888", linestyle="--", lw=1.0, label=f"Prevalencia ({y_true_anom.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisao")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.05)
    ax.set_title("Seccao 6.1 — Curva Precision-Recall: Detetor MAD em Anomalias de Duration", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section06_pr_curve.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 6.2 Dez registos sinalizados e ausentes de truth_cells.csv
    all_truth = set(zip(tc["song_id"].astype(str), tc["column"].astype(str)))
    fp10 = []
    for sid, col in sorted(det_c3 - all_truth)[:4]:
        r = meta_d[meta_d["Audio_Song"] == sid].iloc[0]
        fp10.append({"song_id": sid, "artist": r["Artist"], "title": r["Title"], "coluna": col, "valor": str(r[col]), "detetor": "Regra C3", "veredito": "Erro pre-existente no MERGE original"})
    for _, r in meta_err[(meta_err["Duration"] > 420) & (meta_err["Duration"] < 1000)].sort_values("Duration", ascending=False).iterrows():
        if (r["Audio_Song"], "Duration") not in all_truth:
            fp10.append({"song_id": r["Audio_Song"], "artist": r["Artist"], "title": r["Title"], "coluna": "Duration", "valor": f"{r['Duration']:.1f} s", "detetor": "Tukey/MAD", "veredito": "Extremo legitimo (faixa longa real)"})
            if sum(1 for x in fp10 if x["veredito"].startswith("Extremo")) >= 3:
                break
    for _, r in meta_err[meta_err["Relevance"].between(1.45, 1.52)].head(5).iterrows():
        if (r["Audio_Song"], "Relevance") not in all_truth:
            fp10.append({"song_id": r["Audio_Song"], "artist": r["Artist"], "title": r["Title"], "coluna": "Relevance", "valor": f"{r['Relevance']:.4f}", "detetor": "Tukey/MAD", "veredito": "Subpopulacao real (cluster AllMusic ~1.48)"})
            if len(fp10) >= 10:
                break
    fp10_df = pd.DataFrame(fp10[:10])
    fp10_df.to_csv(os.path.join(OUT_DIR, "section06_ten_unlisted_flagged.csv"), index=False)

    # 6.3 Comparacao de 4 metodos de imputacao (ajustados apenas no treino!) contra valores reais
    imp_cols = ["Duration", "Relevance", "ActualYear", "Year_yr", "LowestYear_yr"]
    X_tr_i = meta_err.loc[tr_mask, imp_cols].copy()
    X_all_i = meta_err[imp_cols].copy()
    idx_map = {sid: idx for idx, sid in enumerate(sids)}

    imputers = {
        "Media": SimpleImputer(strategy="mean"),
        "Mediana": SimpleImputer(strategy="median"),
        "KNNImputer (k=5, escalado)": ("scaled", KNNImputer(n_neighbors=5)),
        "IterativeImputer (MICE)": ("scaled", IterativeImputer(random_state=SEED, max_iter=20)),
    }
    rec_mats = {}
    for nome, obj in imputers.items():
        if isinstance(obj, tuple):
            sc = RobustScaler().fit(X_tr_i)
            imp = obj[1].fit(sc.transform(X_tr_i))
            rec = sc.inverse_transform(imp.transform(sc.transform(X_all_i)))
        else:
            rec = obj.fit(X_tr_i).transform(X_all_i)
        rec_mats[nome] = pd.DataFrame(rec, columns=imp_cols, index=meta_err.index)

    imp_bench = []
    for code, col, mec in [("B4", "Relevance", "MCAR"), ("B1", "Duration", "MNAR"), ("B2", "ActualYear", "MAR (n musicas artista)")]:
        sub_t = tc[tc["defect_code"] == code]
        pares = [(idx_map[str(r["song_id"])], float(r["original_value"])) for _, r in sub_t.iterrows() if str(r["song_id"]) in idx_map and pd.notna(r["original_value"])]
        pares = [(i, yv) for i, yv in pares if pd.isna(X_all_i.loc[i, col])]
        y_true = np.array([yv for _, yv in pares])
        r_idx = [i for i, _ in pares]
        for nome, mat in rec_mats.items():
            y_hat = mat.loc[r_idx, col].to_numpy(dtype=float)
            imp_bench.append({
                "codigo": code, "coluna": col, "mecanismo": mec, "n": len(y_true), "metodo": nome,
                "MAE": round(float(mean_absolute_error(y_true, y_hat)), 4),
                "RMSE": round(float(root_mean_squared_error(y_true, y_hat)), 4),
                "Bias": round(float(np.mean(y_hat - y_true)), 4),
            })
    imp_df = pd.DataFrame(imp_bench)
    imp_df.to_csv(os.path.join(OUT_DIR, "section06_imputation_benchmark.csv"), index=False)

    print("\n6.1 Avaliacao dos Detetores vs truth/:")
    print(eval_df.to_string(index=False))
    print(f" - Curva PR (MAD em Duration): AP={ap:.4f} | Ponto operativo |M|>3.5: P={op_p:.3f}, R={op_r:.3f}")
    print("\n6.3 Benchmark de Imputacao (ajustado apenas no treino; MAE, RMSE e Bias):")
    print(imp_df.to_string(index=False))
    return {"detector_eval": eval_rows, "pr_ap": ap, "ten_unlisted": fp10[:10], "imputation_benchmark": imp_bench}


# ==============================================================================
# TAREFA 7: CLASSIFICADOR BASELINE KNN (THE CLASSIFIER — GRELHA UNIFICADA)
# ==============================================================================
def _nested_cv_simples(X, y, cv_splitter, groups=None, scale=False, per_column=False, scaler_cls=StandardScaler):
    """Nested 5x5 CV usando a grelha completa unificada (k impar 1..31 x euclidean/manhattan x uniform/distance)."""
    classes, y_idx = np.unique(y, return_inverse=True)
    n_c = len(classes)
    labels = np.arange(n_c)
    accs, f1s, escolhidos = [], [], []
    splits = cv_splitter.split(X, y_idx, groups) if groups is not None else cv_splitter.split(X, y_idx)
    for fold, (tr_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y_idx[tr_idx], y_idx[val_idx]
        g_tr = groups[tr_idx] if groups is not None else None
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold) if g_tr is not None else StratifiedKFold(n_splits=5, shuffle=True, random_state=fold)

        scores = {cfg: [] for cfg in GRELHA}
        in_splits = inner_cv.split(X_tr, y_tr, g_tr) if g_tr is not None else inner_cv.split(X_tr, y_tr)
        for in_tr, in_val in in_splits:
            imp = IterativeImputer(random_state=SEED, max_iter=15, add_indicator=True) if per_column else SimpleImputer(strategy="median")
            Xi_tr = imp.fit_transform(X_tr[in_tr])
            Xi_val = imp.transform(X_tr[in_val])
            if scale:
                sc = scaler_cls()
                Xi_tr = sc.fit_transform(Xi_tr)
                Xi_val = sc.transform(Xi_val)
            preds_grid = _prever_grelha(Xi_tr, y_tr[in_tr], Xi_val, n_c)
            for cfg, pred in preds_grid.items():
                scores[cfg].append(f1_score(y_tr[in_val], pred, labels=labels, average="macro", zero_division=0))

        best_param = max(GRELHA, key=lambda c: np.mean(scores[c]) if scores[c] else -1.0)
        imp = IterativeImputer(random_state=SEED, max_iter=15, add_indicator=True) if per_column else SimpleImputer(strategy="median")
        X_tr_p = imp.fit_transform(X_tr)
        X_val_p = imp.transform(X_val)
        if scale:
            sc = scaler_cls()
            X_tr_p = sc.fit_transform(X_tr_p)
            X_val_p = sc.transform(X_val_p)
        pred = _prever_grelha(X_tr_p, y_tr, X_val_p, n_c)[best_param]
        accs.append(float(accuracy_score(y_val, pred)))
        f1s.append(float(f1_score(y_val, pred, labels=labels, average="macro", zero_division=0)))
        escolhidos.append(best_param)
    return {
        "accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)), "acc_folds": accs,
        "macro_f1": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)), "f1_folds": f1s,
        "hyperparameters": escolhidos,
    }


def tarefa_7_classificador_knn_baseline(meta_train_df):
    """
    Tarefa 7:
    Pipeline baseline (colunas numericas como lidas de metadata.csv, mediana dentro da dobra,
    sem escala, kNN, 5-fold estratificado nas 914 musicas fora do teste): k=5 vs Nested CV
    com a grelha completa exigida (k impar 1..31 x 2 metricas x 2 pesos).
    """
    df = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols].to_numpy(dtype=float)
    y = df["Quadrant"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    accs_k5, f1s_k5 = [], []
    for tr_idx, val_idx in skf.split(X, y):
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X[tr_idx])
        X_val = imp.transform(X[val_idx])
        preds = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform").fit(X_tr, y[tr_idx]).predict(X_val)
        accs_k5.append(float(accuracy_score(y[val_idx], preds)))
        f1s_k5.append(float(f1_score(y[val_idx], preds, average="macro", zero_division=0)))

    tuned = _nested_cv_simples(X, y, skf, groups=None, scale=False, per_column=False)
    teste_stat = _corrected_resampled_t(tuned["f1_folds"], f1s_k5, n_test_over_n_train=0.25)

    res = {
        "num_cols_as_read": num_cols,
        "k5_acc": float(np.mean(accs_k5)), "k5_acc_std": float(np.std(accs_k5)),
        "k5_f1": float(np.mean(f1s_k5)), "k5_f1_std": float(np.std(f1s_k5)),
        "tuned_acc": tuned["accuracy"], "tuned_acc_std": tuned["accuracy_std"],
        "tuned_f1": tuned["macro_f1"], "tuned_f1_std": tuned["macro_f1_std"],
        "f1_folds_tuned": tuned["f1_folds"], "f1_folds_k5": f1s_k5,
        "best_params": tuned["hyperparameters"],
        "nadeau_bengio_tuned_vs_k5": teste_stat,
    }
    print(f"\n7. kNN Baseline (colunas numericas como lidas = {num_cols}):")
    print(f" - k=5 fixo        -> Acuracia: {res['k5_acc']*100:.2f}% ± {res['k5_acc_std']*100:.2f}% | Macro-F1: {res['k5_f1']*100:.2f}% ± {res['k5_f1_std']*100:.2f}%")
    print(f" - Nested CV (64c) -> Acuracia: {res['tuned_acc']*100:.2f}% ± {res['tuned_acc_std']*100:.2f}% | Macro-F1: {res['tuned_f1']*100:.2f}% ± {res['tuned_f1_std']*100:.2f}%")
    print(f" - Hiperparametros por dobra: {res['best_params']}")
    _save_json(res, os.path.join(OUT_DIR, "section07_baseline.json"))
    return res


# ==============================================================================
# TAREFA 8: PROTOCOLO DE VALIDACAO (EXPERIENCIA 1 — STRATIFIED VS ARTIST-DISJOINT)
# ==============================================================================
def tarefa_8_protocolo_validacao_experiencia(meta_train_df):
    """
    Tarefa 8 (Experiencia 1):
    Comparar a mesma pipeline (com a mesma grelha de 64 configuracoes) em:
    1) 5-fold estratificado por classe
    2) 5-fold Artist-Disjoint (StratifiedGroupKFold com artistas canonizados).
    """
    df = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols].to_numpy(dtype=float)
    y = df["Quadrant"].to_numpy()
    artists = _normalizar_artistas(df).to_numpy()

    strat = _nested_cv_simples(X, y, StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED), groups=None)
    disjoint = _nested_cv_simples(X, y, StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), groups=artists)

    gap_acc = (strat["accuracy"] - disjoint["accuracy"]) * 100.0
    gap_f1 = (strat["macro_f1"] - disjoint["macro_f1"]) * 100.0
    res = {
        "stratified_acc": strat["accuracy"], "stratified_acc_std": strat["accuracy_std"],
        "stratified_f1": strat["macro_f1"], "stratified_f1_std": strat["macro_f1_std"],
        "stratified_params": strat["hyperparameters"],
        "disjoint_acc": disjoint["accuracy"], "disjoint_acc_std": disjoint["accuracy_std"],
        "disjoint_f1": disjoint["macro_f1"], "disjoint_f1_std": disjoint["macro_f1_std"],
        "disjoint_params": disjoint["hyperparameters"],
        "gap_acc_pp": round(gap_acc, 2), "gap_f1_pp": round(gap_f1, 2),
    }
    print("\n8. Experiencia 1 — Protocolo de Validacao (Nested 5x5 CV, grelha completa):")
    print(f" - Estratificado  -> Acc: {strat['accuracy']*100:.2f}% ± {strat['accuracy_std']*100:.2f}% | Macro-F1: {strat['macro_f1']*100:.2f}% ± {strat['macro_f1_std']*100:.2f}%")
    print(f" - Artist-Disjoint-> Acc: {disjoint['accuracy']*100:.2f}% ± {disjoint['accuracy_std']*100:.2f}% | Macro-F1: {disjoint['macro_f1']*100:.2f}% ± {disjoint['macro_f1_std']*100:.2f}%")
    print(f" - Gap (Estrat. - Disjoint): Acc {gap_acc:+.2f} pp | Macro-F1 {gap_f1:+.2f} pp")
    _save_json(res, os.path.join(OUT_DIR, "section08_exp1.json"))
    return res


# ==============================================================================
# TAREFA 9: EFEITO DO PRE-PROCESSAMENTO (EXPERIENCIA 2 — SEM CHEATING)
# ==============================================================================
def _limpar_duplicados_9(df, drop_ids=None):
    clean = df.drop_duplicates(subset=["Audio_Song"]).copy()
    if drop_ids is None:
        drop_ids = {"MT0000271454", "MT0001134958", "MT0001284282", "MT0002294387", "MT0003503243", "MT0007132421", "MT0011957429", "A114-120"}
    clean = clean[~clean["Audio_Song"].isin(drop_ids)].copy().reset_index(drop=True)
    clean["_Artist_Normalized"] = _normalizar_artistas(clean)
    return clean


def _limpar_erros_9(df):
    clean, _ = tarefa_4_3_detetar_e_corrigir_erros(df)
    return clean


def _limpar_outliers_9(df):
    """Anula apenas extremos fisicamente impossiveis definidos no treino (NUNCA le merge_original/)."""
    clean = df.copy()
    dur = pd.to_numeric(clean["Duration"], errors="coerce")
    clean.loc[dur > 1000.0, "Duration"] = np.nan
    rel = pd.to_numeric(clean["Relevance"], errors="coerce")
    clean.loc[(rel <= 0.0) | (rel > 1.6), "Relevance"] = np.nan
    ay = pd.to_numeric(clean["ActualYear"], errors="coerce")
    clean.loc[ay < 1945.0, "ActualYear"] = np.nan
    return clean


def _preparar_subconjunto_9(meta_train_df, family=None):
    clean = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy().reset_index(drop=True)
    if family in ("all", "duplicates"):
        clean = _limpar_duplicados_9(clean)
    if family in ("all", "errors"):
        clean = _limpar_erros_9(clean)
    if family in ("all", "outliers"):
        clean = _limpar_outliers_9(clean)
    if family in ("all", "missing"):
        clean["Duration"] = pd.to_numeric(clean["Duration"], errors="coerce")
        clean["Relevance"] = pd.to_numeric(clean["Relevance"], errors="coerce")
        clean["ActualYear"] = pd.to_numeric(clean["ActualYear"], errors="coerce")
        clean["LowestYear_yr"] = clean["LowestYear"].apply(extrair_ano)
        clean["Year_yr"] = clean["Year"].apply(extrair_ano)
    return clean


def _avaliar_knn_artist_disjoint(df, scale=False, per_column=False, scaler_cls=StandardScaler, cols_override=None, seed=SEED):
    if cols_override is not None:
        num_cols = [c for c in cols_override if c in df.columns]
    else:
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in ("num_Genres", "num_MoodsAll")]
        if not num_cols:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols].to_numpy(dtype=float)
    y = df["Quadrant"].to_numpy()
    groups = df["_Artist_Normalized"].to_numpy() if "_Artist_Normalized" in df.columns else _normalizar_artistas(df).to_numpy()
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return _nested_cv_simples(X, y, outer_cv, groups=groups, scale=scale, per_column=per_column, scaler_cls=scaler_cls)


def tarefa_9_efeito_preprocessamento(meta_train_df):
    """
    Tarefa 9 (Experiencia 2):
    Pipeline de 7 sob protocolo Artist-Disjoint adicionando um passo de cada vez:
    raw -> cleaned -> cleaned+imputed_per_column -> cleaned+imputed+scaled (Standard & Robust),
    mais repeticao da limpeza uma vez por familia de defeito de 4 (sem tocar em merge_original/).
    """
    raw_df = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy().reset_index(drop=True)
    raw_num_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
    all_clean = _preparar_subconjunto_9(meta_train_df, family="all")

    conditions = {
        "raw": _avaliar_knn_artist_disjoint(raw_df, scale=False, per_column=False, cols_override=raw_num_cols),
        "cleaned": _avaliar_knn_artist_disjoint(all_clean, scale=False, per_column=False),
        "cleaned_imputed_per_column": _avaliar_knn_artist_disjoint(all_clean, scale=False, per_column=True),
        "cleaned_imputed_StandardScaler": _avaliar_knn_artist_disjoint(all_clean, scale=True, per_column=True, scaler_cls=StandardScaler),
        "cleaned_imputed_RobustScaler": _avaliar_knn_artist_disjoint(all_clean, scale=True, per_column=True, scaler_cls=RobustScaler),
        "cleaned_imputed_scaled_sem_Relevance": _avaliar_knn_artist_disjoint(
            all_clean, scale=True, per_column=True, scaler_cls=RobustScaler,
            cols_override=["Duration", "ActualYear", "LowestYear_yr", "Year_yr"],
        ),
    }

    defect_results = {}
    for fam in ("duplicates", "missing", "errors", "outliers"):
        fam_df = _preparar_subconjunto_9(meta_train_df, family=fam)
        defect_results[fam] = _avaliar_knn_artist_disjoint(
            fam_df, scale=False, per_column=(fam == "missing"),
            cols_override=(raw_num_cols if fam in ("duplicates", "outliers") else None),
        )
    defect_results["media"] = conditions["raw"]

    step_table, prev = [], None
    for name, r in conditions.items():
        diff = None if prev is None else (r["macro_f1"] - prev)
        step_table.append({
            "step": name, "accuracy": r["accuracy"], "accuracy_std": r["accuracy_std"],
            "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"],
            "difference": diff, "chosen_hyperparameters": str(r["hyperparameters"]),
        })
        if name in ("raw", "cleaned", "cleaned_imputed_per_column", "cleaned_imputed_StandardScaler"):
            prev = r["macro_f1"]

    raw_f1 = conditions["raw"]["macro_f1"]
    defect_table = [
        {
            "cleaning_family": fam, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
            "difference_from_raw": r["macro_f1"] - raw_f1, "chosen_hyperparameters": str(r["hyperparameters"]),
        }
        for fam, r in defect_results.items()
    ]

    # Teste estatistico emparelhado (Nadeau-Bengio) entre raw e cleaned+imputed+scaled
    nb_scale_vs_imp = _corrected_resampled_t(
        conditions["cleaned_imputed_StandardScaler"]["f1_folds"],
        conditions["cleaned_imputed_per_column"]["f1_folds"],
    )

    pd.DataFrame(step_table).to_csv(os.path.join(OUT_DIR, "section9_steps.csv"), index=False)
    pd.DataFrame(defect_table).to_csv(os.path.join(OUT_DIR, "section9_defect_families.csv"), index=False)
    _save_json({"steps": step_table, "defect_families": defect_table, "nadeau_bengio_scale_vs_imp": nb_scale_vs_imp}, os.path.join(OUT_DIR, "section09_exp2.json"))

    print("\n9. Experiencia 2 — Efeito do Pre-Processamento (Artist-Disjoint Nested CV):")
    print(pd.DataFrame(step_table)[["step", "accuracy", "macro_f1", "macro_f1_std", "difference"]].round(4).to_string(index=False))
    print("\n9.4 Um passo por familia de defeito:")
    print(pd.DataFrame(defect_table)[["cleaning_family", "accuracy", "macro_f1", "difference_from_raw"]].round(4).to_string(index=False))
    return {"steps": step_table, "defect_families": defect_table, "nadeau_bengio_scale_vs_imp": nb_scale_vs_imp}


# ==============================================================================
# TAREFA 10: REPRESENTACOES (ENGINEERED + PRE-TREINADAS OFICIAIS + TAGS)
# ==============================================================================
AUDIO_NAMES = (
    ["tempo_bpm", "onset_mean", "onset_std", "beat_count"]                    # rhythm
    + ["rms_mean", "rms_std"]                                                 # dynamics
    + ["zcr_mean", "zcr_std", "centroid_mean", "centroid_std",
       "rolloff_mean", "rolloff_std", "flatness_mean", "flatness_std"]        # tone colour
    + [f"mfcc_mean_{i+1}" for i in range(13)] + [f"mfcc_std_{i+1}" for i in range(13)]
    + [f"chroma_mean_{i+1}" for i in range(12)] + [f"chroma_std_{i+1}" for i in range(12)]  # harmony
    + [f"contrast_mean_{i+1}" for i in range(7)]                              # texture
)
LYRICS_NAMES = [
    "word_count", "unique_word_ratio", "long_word_ratio",                     # content
    "positive_word_ratio", "negative_word_ratio",                             # semantics
    "avg_word_length", "uppercase_ratio", "punctuation_ratio",
    "exclamation_count", "question_count", "first_person_ratio",              # style
    "line_count", "stanza_count", "avg_words_per_line", "repeated_line_ratio" # song structure
]
COVER_NAMES = [
    "rgb_mean_r", "rgb_mean_g", "rgb_mean_b", "rgb_std_r", "rgb_std_g", "rgb_std_b",
    "hue_mean", "saturation_mean", "value_mean", "saturation_std", "value_std",  # colour
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "luminance_entropy",     # texture
    "edge_density", "center_brightness", "left_right_balance", "top_bottom_balance",  # composition
]
AUDIO_GROUP = (["rhythm"] * 4 + ["dynamics"] * 2 + ["tone_colour"] * 34 + ["harmony"] * 24 + ["texture"] * 7)
LYRICS_GROUP = ["content"] * 3 + ["semantics"] * 2 + ["style"] * 6 + ["song_structure"] * 4
COVER_GROUP = ["colour"] * 11 + ["texture"] * 4 + ["composition"] * 4

# Eixo esperado na Figura 1 (valence, arousal ou neither) + descricao/computacao (Seccao 10.1)
AUDIO_EXPECTED_AXIS = (
    ["arousal"] * 4 + ["arousal"] * 2 + ["arousal"] * 8 + ["arousal"] * 26 + ["valence"] * 24 + ["arousal"] * 7
)
LYRICS_EXPECTED_AXIS = (
    ["arousal", "neither", "neither", "valence", "valence"]
    + ["neither", "arousal", "arousal", "arousal", "valence", "valence"]
    + ["arousal", "neither", "arousal", "valence"]
)
COVER_EXPECTED_AXIS = (
    ["valence"] * 3 + ["arousal"] * 3 + ["valence", "arousal", "valence", "arousal", "arousal"]
    + ["arousal", "arousal", "arousal", "arousal"]
    + ["arousal", "valence", "neither", "neither"]
)

META_NUM_NAMES = ["Duration", "ActualYear", "LowestYear_yr", "Year_yr"]
META_TAG_COLS = ["Genres", "Styles"]

POSITIVE = {"love", "happy", "joy", "dance", "sweet", "beautiful", "smile", "light", "free", "dream",
            "alive", "shine", "sun", "heaven", "kiss", "party", "fun", "good", "hope", "wonderful"}
NEGATIVE = {"sad", "hate", "pain", "cry", "death", "dark", "lonely", "broken", "tears", "fear",
            "die", "kill", "hell", "blood", "hurt", "alone", "angry", "scream", "war", "dead"}
FIRST_PERSON = {"i", "me", "my", "mine", "we", "our", "ours", "myself"}


def _audio_features(path):
    n = len(AUDIO_NAMES)
    if not path:
        return np.full(n, np.nan, dtype=np.float32)
    try:
        y, sr = librosa.load(path, sr=22050, mono=True, duration=30.0)
        if y.size < sr:
            return np.full(n, np.nan, dtype=np.float32)
        y = y / (np.max(np.abs(y)) + 1e-12)
        onset = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr)
        tempo = float(np.atleast_1d(tempo)[0])
        rms = librosa.feature.rms(y=y).ravel()
        zcr = librosa.feature.zero_crossing_rate(y).ravel()
        cen = librosa.feature.spectral_centroid(y=y, sr=sr).ravel()
        rol = librosa.feature.spectral_rolloff(y=y, sr=sr).ravel()
        fla = librosa.feature.spectral_flatness(y=y).ravel()
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        v = [tempo, onset.mean(), onset.std(), len(beats), rms.mean(), rms.std()]
        for a in (zcr, cen, rol, fla):
            v += [a.mean(), a.std()]
        v += list(mfcc.mean(1)) + list(mfcc.std(1))
        v += list(chroma.mean(1)) + list(chroma.std(1))
        v += list(contrast.mean(1))
        return np.asarray(v, dtype=np.float32)
    except Exception:
        return np.full(n, np.nan, dtype=np.float32)


def _lyrics_features(path):
    n = len(LYRICS_NAMES)
    if not path:
        return np.full(n, np.nan, dtype=np.float32)
    try:
        text = open(path, "r", encoding="utf-8-sig", errors="ignore").read()
    except Exception:
        return np.full(n, np.nan, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z']+", text.lower())
    w = max(len(tokens), 1)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    letters = max(sum(c.isalpha() for c in text), 1)
    return np.asarray([
        len(tokens), len(set(tokens)) / w, sum(len(t) >= 8 for t in tokens) / w,
        sum(t in POSITIVE for t in tokens) / w, sum(t in NEGATIVE for t in tokens) / w,
        np.mean([len(t) for t in tokens]) if tokens else 0.0,
        sum(c.isupper() for c in text) / letters,
        sum((not c.isalnum()) and (not c.isspace()) for c in text) / max(len(text), 1),
        text.count("!"), text.count("?"), sum(t in FIRST_PERSON for t in tokens) / w,
        len(lines), len(re.findall(r"\n\s*\n", "\n" + text)),
        np.mean([len(re.findall(r"[A-Za-z']+", l)) for l in lines]) if lines else 0.0,
        1.0 - len(set(lines)) / max(len(lines), 1),
    ], dtype=np.float32)


def _cover_features(path):
    n = len(COVER_NAMES)
    if not path:
        return np.full(n, np.nan, dtype=np.float32)
    try:
        img = Image.open(path).convert("RGB").resize((224, 224))
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        hsv = rgb2hsv(rgb)
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
        glcm = graycomatrix(gray // 4, distances=[1], angles=[0], levels=64, symmetric=True, normed=True)
        hist = np.bincount(gray.ravel(), minlength=256)
        p = hist[hist > 0] / hist.sum()
        entropy = float(-(p * np.log2(p)).sum())
        g = gray.astype(np.float32)
        gx = np.abs(np.diff(g, axis=1))[:-1, :]
        gy = np.abs(np.diff(g, axis=0))[:, :-1]
        edge = float((np.sqrt(gx ** 2 + gy ** 2) > 40).mean())
        h, w = gray.shape
        lum = g / 255.0
        return np.asarray(
            list(rgb.reshape(-1, 3).mean(0)) + list(rgb.reshape(-1, 3).std(0))
            + [hsv[..., 0].mean(), hsv[..., 1].mean(), hsv[..., 2].mean(),
               hsv[..., 1].std(), hsv[..., 2].std(),
               graycoprops(glcm, "contrast")[0, 0], graycoprops(glcm, "homogeneity")[0, 0],
               graycoprops(glcm, "energy")[0, 0], entropy, edge,
               lum[h // 3:2 * h // 3, w // 3:2 * w // 3].mean(),
               lum[:, :w // 2].mean() - lum[:, w // 2:].mean(),
               lum[:h // 2, :].mean() - lum[h // 2:, :].mean()],
            dtype=np.float32,
        )
    except Exception:
        return np.full(n, np.nan, dtype=np.float32)


def _audio_features_worker(path):
    return _audio_features(path)


def _engineered_matrices(ids, lyric_ids, cache_dir=None):
    """Features engineered sem ajuste de parametros (stateless), com cache por ID."""
    cdir = cache_dir or OUT_DIR
    os.makedirs(cdir, exist_ok=True)
    files = {k: os.path.join(cdir, f"section10_engineered_{k}.npy") for k in ("audio", "lyrics", "cover")}
    ids_f = os.path.join(cdir, "section10_ids.npy")
    lids_f = os.path.join(cdir, "section10_lyric_ids.npy")
    expected = {"audio": (len(ids), len(AUDIO_NAMES)), "lyrics": (len(ids), len(LYRICS_NAMES)), "cover": (len(ids), len(COVER_NAMES))}

    if os.path.isfile(ids_f) and os.path.isfile(lids_f):
        if np.array_equal(np.load(ids_f), ids) and np.array_equal(np.load(lids_f), lyric_ids):
            if all(os.path.isfile(f) for f in files.values()):
                mats = {k: np.load(f) for k, f in files.items()}
                if all(mats[k].shape == expected[k] for k in files):
                    print(f"  Engineered features ({cdir}): carregadas da cache ({len(ids)} musicas)")
                    return mats["audio"], mats["lyrics"], mats["cover"]

    t0 = time.time()
    aud_paths = [_encontrar_ficheiro_media(os.path.join(DATASET_DIR, "audio"), sid, ".mp3") for sid in ids]
    lyr_paths = [_encontrar_ficheiro_media(os.path.join(DATASET_DIR, "lyrics"), lid, ".txt") for lid in lyric_ids]
    cov_paths = [_encontrar_ficheiro_media(os.path.join(DATASET_DIR, "album_covers"), sid, ".jpg") for sid in ids]

    # Audio em paralelo (ate 8 workers CPU) para rapidez mantendo determinismo exato por ordem
    n_workers = min(8, os.cpu_count() or 4)
    print(f"  A extrair features engineered de audio ({len(ids)} musicas, {n_workers} workers)...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        A = np.asarray(list(pool.map(_audio_features_worker, aud_paths)), dtype=np.float32)
    L = np.asarray([_lyrics_features(p) for p in lyr_paths], dtype=np.float32)
    C = np.asarray([_cover_features(p) for p in cov_paths], dtype=np.float32)
    print(f"  Engineered extraidas em {time.time() - t0:.1f}s")

    for k, m in zip(("audio", "lyrics", "cover"), (A, L, C)):
        np.save(files[k], m)
    np.save(ids_f, np.asarray(ids))
    np.save(lids_f, np.asarray(lyric_ids))
    return A, L, C


def _learned_matrices_oficiais(ids, lyric_ids, cache_dir=None):
    """
    Seccao 10.2: Extratores pre-treinados oficiais congelados (ecac_extractors):
    - Audio:  PANNs CNN14 (2048D, 32 kHz mono, 3x10s log-mel, media sobre janelas)
    - Lyrics: all-MiniLM-L6-v2 (384D, modo 'chunks' com media ponderada normalizada L2)
    - Covers: ResNet-50 IMAGENET1K_V2 (2048D, RGB, resize 232, center crop 224x224)
    """
    from ecac_extractors import AudioEmbedder, CoverEmbedder, LyricsEmbedder
    from ecac_extractors.covers import load_image as _load_cover_image

    cdir = cache_dir or OUT_DIR
    os.makedirs(cdir, exist_ok=True)
    f_a = os.path.join(cdir, "section10_learned_audio_panns.npy")
    f_l = os.path.join(cdir, "section10_learned_lyrics_sbert.npy")
    f_c = os.path.join(cdir, "section10_learned_cover_resnet50.npy")
    f_ids = os.path.join(cdir, "section10_learned_ids.npy")
    f_meta = os.path.join(cdir, "section10_models_used.json")

    if all(os.path.isfile(p) for p in (f_a, f_l, f_c, f_ids, f_meta)) and np.array_equal(np.load(f_ids), ids):
        Aa, Ll, Cc = np.load(f_a), np.load(f_l), np.load(f_c)
        if Aa.shape == (len(ids), 2048) and Ll.shape == (len(ids), 384) and Cc.shape == (len(ids), 2048):
            print(f"  Embeddings oficiais ecac_extractors ({cdir}): carregadas da cache ({len(ids)} musicas)")
            with open(f_meta, encoding="utf-8") as fh:
                models_used = json.load(fh)
            return Aa, Ll, Cc, models_used

    torch.set_num_threads(min(os.cpu_count() or 8, 16))
    models_folder = os.environ.get("ECAC_MODELS_DIR") or None
    models_used = {}

    # 1) Audio: PANNs CNN14
    t0 = time.time()
    if os.path.isfile(f_a) and os.path.isfile(f_ids) and np.array_equal(np.load(f_ids), ids) and np.load(f_a).shape == (len(ids), 2048):
        Aa = np.load(f_a)
        aud_emb = AudioEmbedder(models_folder=models_folder)
        models_used["audio"] = {"card": aud_emb.card(), "elapsed_s": 0.0, "cached": True}
    else:
        print(f"  [10.2] A extrair embeddings Audio (PANNs CNN14, {len(ids)} musicas)...")
        aud_emb = AudioEmbedder(models_folder=models_folder)
        Aa = np.full((len(ids), 2048), np.nan, dtype=np.float32)
        rates, chans, secs, failed_a = Counter(), Counter(), [], 0
        for i, sid in enumerate(ids):
            p = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "audio"), sid, ".mp3")
            if not p:
                failed_a += 1
                continue
            try:
                r = aud_emb.embed_file(p)
                Aa[i] = r["mean"].astype(np.float32)
                rates[r["info"]["file_sample_rate"]] += 1
                chans[r["info"]["file_channels"]] += 1
                secs.append(r["info"]["seconds"])
            except Exception:
                failed_a += 1
            if (i + 1) % 200 == 0 or (i + 1) == len(ids):
                print(f"    PANNs CNN14: {i + 1}/{len(ids)} ({time.time() - t0:.1f}s)")
        np.save(f_a, Aa)
        models_used["audio"] = {
            "card": aud_emb.card(), "elapsed_s": round(time.time() - t0, 1), "failed": failed_a,
            "sample_rates": dict(rates), "channels": dict(chans),
            "seconds_min_max": [min(secs, default=None), max(secs, default=None)],
        }

    # 2) Lyrics: all-MiniLM-L6-v2 (chunks mode — sem truncatura silenciosa!)
    t0 = time.time()
    print(f"  [10.2] A extrair embeddings Letras (all-MiniLM-L6-v2 chunks, {len(ids)} musicas)...")
    lyr_emb = LyricsEmbedder(models_folder=models_folder, mode="chunks")
    Ll = np.full((len(ids), 384), np.nan, dtype=np.float32)
    pieces_c, wp_list, failed_l = Counter(), [], 0
    for i, lid in enumerate(lyric_ids):
        p = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "lyrics"), lid, ".txt")
        if not p:
            failed_l += 1
            continue
        try:
            r = lyr_emb.embed_file(p)
            Ll[i] = r["vector"].astype(np.float32)
            pieces_c[r["info"]["pieces"]] += 1
            wp_list.append(r["info"]["word_pieces"])
        except Exception:
            failed_l += 1
    np.save(f_l, Ll)
    models_used["lyrics"] = {
        "card": lyr_emb.card(), "elapsed_s": round(time.time() - t0, 1), "failed": failed_l,
        "pieces_distribution": dict(sorted(pieces_c.items())),
        "lyrics_longer_than_254_wp": int(sum(n > lyr_emb.max_tokens - 2 for n in wp_list)),
        "median_word_pieces": float(np.median(wp_list)) if wp_list else None,
    }
    print(f"    MiniLM-L6-v2 (chunks): {len(ids)} letras em {time.time() - t0:.1f}s (>{lyr_emb.max_tokens-2} tokens: {models_used['lyrics']['lyrics_longer_than_254_wp']})")

    # 3) Covers: ResNet-50 IMAGENET1K_V2 (em batches de 32)
    t0 = time.time()
    print(f"  [10.2] A extrair embeddings Capas (ResNet-50 IMAGENET1K_V2, {len(ids)} musicas)...")
    cov_emb = CoverEmbedder(models_folder=models_folder)
    Cc = np.full((len(ids), 2048), np.nan, dtype=np.float32)
    modes_c, missing_c = Counter(), 0
    batch_idx, batch_imgs = [], []
    for i, sid in enumerate(ids):
        p = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "album_covers"), sid, ".jpg")
        if not p:
            missing_c += 1
            continue
        try:
            im, info = _load_cover_image(p)
            modes_c[info["mode"]] += 1
            batch_idx.append(i)
            batch_imgs.append(im)
        except Exception:
            missing_c += 1
        if len(batch_imgs) == 32:
            vecs = cov_emb.embed_images(batch_imgs)
            for bi, v in zip(batch_idx, vecs):
                Cc[bi] = v.astype(np.float32)
            batch_idx, batch_imgs = [], []
    if batch_imgs:
        vecs = cov_emb.embed_images(batch_imgs)
        for bi, v in zip(batch_idx, vecs):
            Cc[bi] = v.astype(np.float32)
    np.save(f_c, Cc)
    np.save(f_ids, np.asarray(ids))
    models_used["covers"] = {
        "card": cov_emb.card(), "elapsed_s": round(time.time() - t0, 1),
        "missing_covers": missing_c, "image_modes": dict(modes_c),
    }
    print(f"    ResNet-50: {len(ids) - missing_c} capas em {time.time() - t0:.1f}s ({missing_c} em falta)")
    _save_json(models_used, f_meta)
    return Aa, Ll, Cc, models_used


def _limpar_tabela_para_10(df):
    """Limpa metadados de forma deterministica (sem leakage e sem imputacao global)."""
    clean = df.drop_duplicates(subset=["Audio_Song"]).copy().reset_index(drop=True)
    clean, _ = tarefa_4_3_detetar_e_corrigir_erros(clean)
    clean.loc[clean["Duration"] > 1000.0, "Duration"] = np.nan
    clean.loc[clean["ActualYear"] < 1945.0, "ActualYear"] = np.nan
    clean["Artist_canonical"] = _normalizar_artistas(clean)
    return clean


def _corr_pair(col, target):
    ok = np.isfinite(col) & np.isfinite(target)
    if ok.sum() < 5 or np.std(col[ok]) == 0:
        return np.nan, np.nan
    return float(np.corrcoef(col[ok], target[ok])[0, 1]), float(spearmanr(col[ok], target[ok]).correlation)


def tarefa_10_representacoes(meta_train_df, meta_test_df, meta_all_df):
    """
    Tarefa 10:
    10.1 Features engineered (audio 71, letras 15, capas 19, metadados limpos sem leakage)
         com documentacao completa + comparacao eixo esperado vs observado (Valence/Arousal no treino).
    10.2-10.4 Representacoes aprendidas congeladas via ecac_extractors (PANNs CNN14, all-MiniLM-L6-v2
         chunks, ResNet-50 IMAGENET1K_V2).
    10.5 Colunas de tags (Genres, Styles) guardadas em bruto limpo para codificacao multi-hot
         AJUSTADA ESTRITAMENTE DENTRO DE CADA DOBRA CV (zero leakage de vocabulario!).
    """
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_clean = _limpar_tabela_para_10(meta_all_df)
    test_ids = set(meta_test_df["Audio_Song"].astype(str))
    train_mask = ~meta_clean["Audio_Song"].astype(str).isin(test_ids).to_numpy()
    ids = meta_clean["Audio_Song"].astype(str).tolist()
    lyric_ids = meta_clean["Lyric_Song"].astype(str).tolist()

    # 10.1 Engineered (stateless)
    A, L, C = _engineered_matrices(ids, lyric_ids, cache_dir=OUT_DIR)

    # 10.2 Learned (frozen ecac_extractors)
    A_l, L_l, C_l, models_used = _learned_matrices_oficiais(ids, lyric_ids, cache_dir=OUT_DIR)

    # 10.5 Metadados limpos SEM LEAKAGE (exclui Relevance, Moods, MoodsAll, Themes, num_Genres, num_MoodsAll!)
    # Numericas limpas: Duration, ActualYear, LowestYear_yr, Year_yr
    # Tags (Genres, Styles) guardadas como texto para multi-hot ajustado DENTRO DE CADA DOBRA!
    meta_num = meta_clean[META_NUM_NAMES].to_numpy(dtype=np.float32)
    meta_tags = meta_clean[["Audio_Song", "Genres", "Styles"]].copy()
    meta_tags["Genres"] = meta_tags["Genres"].fillna("").astype(str)
    meta_tags["Styles"] = meta_tags["Styles"].fillna("").astype(str)

    np.save(os.path.join(OUT_DIR, "section10_ids.npy"), np.asarray(ids))
    np.save(os.path.join(OUT_DIR, "section10_lyric_ids.npy"), np.asarray(lyric_ids))
    np.save(os.path.join(OUT_DIR, "section10_train_mask.npy"), train_mask)
    np.save(os.path.join(OUT_DIR, "section10_metadata_num.npy"), meta_num)
    meta_tags.to_csv(os.path.join(OUT_DIR, "section10_metadata_tags.csv"), index=False)

    # 10.1 Verificacao do eixo esperado vs associacao empirica com Valence e Arousal APENAS NO TREINO
    av = pd.read_csv(os.path.join(ECAC_DIR, "av_values.csv"))[["Audio_Song", "Valence", "Arousal"]].drop_duplicates("Audio_Song")
    av_aligned = meta_clean[["Audio_Song"]].merge(av, on="Audio_Song", how="left")
    val_tr = av_aligned["Valence"].to_numpy(dtype=float)[train_mask]
    aro_tr = av_aligned["Arousal"].to_numpy(dtype=float)[train_mask]

    doc_rows = []
    comp_map = {
        "rhythm": "librosa onset_strength + beat_track (22.05 kHz mono, 30s)",
        "dynamics": "librosa rms (frame=2048, hop=512, peak-normalized)",
        "tone_colour": "librosa zcr/centroid/rolloff/flatness + 13 MFCCs (mean, std)",
        "harmony": "librosa chroma_stft 12 pitch classes (mean, std)",
        "texture": "librosa spectral_contrast 7 bands (mean)" ,
        "content": "regex tokenizacao letras (contagem, diversidade lexical, palavras >=8 chars)",
        "semantics": "lexico fixo positivo/negativo (20 palavras cada, stateless)",
        "style": "estatisticas ortograficas/pontuacao e pronomes 1a pessoa",
        "song_structure": "linhas, estrofes, palavras/linha e taxa de repeticao",
        "colour": "PIL RGB/HSV mean e std em 224x224",
        "composition": "gradiente finito (>40), brilho central e simetrias L/R e T/B",
    }
    for domain, names, groups, exp_axes, M in (
        ("audio", AUDIO_NAMES, AUDIO_GROUP, AUDIO_EXPECTED_AXIS, A),
        ("lyrics", LYRICS_NAMES, LYRICS_GROUP, LYRICS_EXPECTED_AXIS, L),
        ("cover", COVER_NAMES, COVER_GROUP, COVER_EXPECTED_AXIS, C),
    ):
        Mt = M[train_mask]
        for j, (n, g, ea) in enumerate(zip(names, groups, exp_axes)):
            rv, rhov = _corr_pair(Mt[:, j], val_tr)
            ra, rhoa = _corr_pair(Mt[:, j], aro_tr)
            av_abs = max(abs(np.nan_to_num(rv)), abs(np.nan_to_num(rhov)))
            aa_abs = max(abs(np.nan_to_num(ra)), abs(np.nan_to_num(rhoa)))
            if max(av_abs, aa_abs) < 0.08:
                obs_axis = "neither"
            else:
                obs_axis = "valence" if av_abs > aa_abs else "arousal"
            comp = "skimage GLCM (levels=64) + entropia luminancia" if (domain == "cover" and g == "texture") else comp_map[g]
            doc_rows.append({
                "domain": domain, "feature": n, "group": g, "computation": comp,
                "expected_axis": ea, "pearson_valence": round(rv, 4) if np.isfinite(rv) else np.nan,
                "pearson_arousal": round(ra, 4) if np.isfinite(ra) else np.nan,
                "spearman_valence": round(rhov, 4) if np.isfinite(rhov) else np.nan,
                "spearman_arousal": round(rhoa, 4) if np.isfinite(rhoa) else np.nan,
                "observed_axis": obs_axis, "matches_expected": (obs_axis == ea),
            })

    feat_df = pd.DataFrame(doc_rows)
    feat_df.to_csv(os.path.join(OUT_DIR, "section10_feature_documentation.csv"), index=False)
    feat_df.to_csv(os.path.join(OUT_DIR, "section10_feature_axis_correlations.csv"), index=False)

    # 10.1 Graficos sugeridos: distribuicoes por classe das melhores features + matrizes de correlacao
    q_tr = meta_clean["Quadrant"].to_numpy()[train_mask]
    top_feats = []
    for dom, names, M in (("audio", AUDIO_NAMES, A), ("lyrics", LYRICS_NAMES, L), ("cover", COVER_NAMES, C)):
        sub = feat_df[feat_df["domain"] == dom].copy()
        sub["max_r"] = sub[["pearson_valence", "pearson_arousal"]].abs().max(axis=1)
        best2 = sub.sort_values("max_r", ascending=False).head(2)["feature"].tolist()
        for fn in best2:
            top_feats.append((dom, fn, M[train_mask, names.index(fn)]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8))
    for ax, (dom, fn, vals) in zip(axes.ravel(), top_feats):
        tmp = pd.DataFrame({"val": vals, "Quadrant": q_tr}).dropna()
        sns.boxplot(data=tmp, x="Quadrant", y="val", order=list(QUADRANTS), ax=ax, palette=["#e67e22", "#c0392b", "#2980b9", "#27ae60"])
        ax.set_title(f"{dom}: {fn}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Seccao 10.1 — Distribuicao por Quadrante das Features Engineered Mais Discriminativas (Treino)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section10_best_features_by_class.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (dom, names, M) in zip(axes, [("Audio (71)", AUDIO_NAMES, A), ("Lyrics (15)", LYRICS_NAMES, L), ("Cover (19)", COVER_NAMES, C)]):
        corr_m = pd.DataFrame(M[train_mask], columns=names).corr().fillna(0.0).to_numpy()
        im = ax.imshow(corr_m, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(f"Correlacao — {dom}", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Pearson r")
    fig.suptitle("Seccao 10.1 — Matrizes de Correlacao por Dominio (Treino)", fontsize=11.5, fontweight="bold")
    fig.savefig(os.path.join(OUT_DIR, "section10_correlation_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Tabela resumo de dimensoes e custos
    nan_rate = lambda M: round(float(np.mean(np.isnan(M).any(axis=1))), 4)
    # Contagem de tags multi-hot no treino apenas para documentacao (ajuste real acontece dentro de cada dobra CV!)
    tag_vocab_train = {}
    for col in META_TAG_COLS:
        v = CountVectorizer(tokenizer=_comma_tokenizer, token_pattern=None, binary=True, min_df=3)
        v.fit(meta_tags.loc[train_mask, col])
        tag_vocab_train[col] = len(v.vocabulary_)

    rep_table = pd.DataFrame([
        {"domain": "audio", "family": "engineered", "dimension": A.shape[1], "rows_with_nan": nan_rate(A), "cost": "librosa 30s @22.05 kHz (stateless)"},
        {"domain": "lyrics", "family": "engineered", "dimension": L.shape[1], "rows_with_nan": nan_rate(L), "cost": "regex + lexico fixo (<1s total, stateless)"},
        {"domain": "cover", "family": "engineered", "dimension": C.shape[1], "rows_with_nan": nan_rate(C), "cost": "PIL/skimage 224x224 (~6s total, stateless)"},
        {"domain": "metadata", "family": "numeric + multi-hot (in-fold)", "dimension": len(META_NUM_NAMES) + sum(tag_vocab_train.values()), "rows_with_nan": nan_rate(meta_num), "cost": f"4 num limpas + multi-hot in-fold (Genres~{tag_vocab_train['Genres']}, Styles~{tag_vocab_train['Styles']})"},
        {"domain": "audio", "family": "learned (PANNs CNN14)", "dimension": A_l.shape[1], "rows_with_nan": nan_rate(A_l), "cost": f"PANNs CNN14 32kHz 3x10s ({models_used['audio']['elapsed_s']}s)"},
        {"domain": "lyrics", "family": "learned (MiniLM chunks)", "dimension": L_l.shape[1], "rows_with_nan": nan_rate(L_l), "cost": f"all-MiniLM-L6-v2 chunks ({models_used['lyrics']['elapsed_s']}s)"},
        {"domain": "cover", "family": "learned (ResNet-50 V2)", "dimension": C_l.shape[1], "rows_with_nan": nan_rate(C_l), "cost": f"ResNet-50 IMAGENET1K_V2 ({models_used['covers']['elapsed_s']}s)"},
    ])
    rep_table.to_csv(os.path.join(OUT_DIR, "section10_representation_matrices.csv"), index=False)

    model_table = pd.DataFrame([
        {"domain": "audio", "model": models_used["audio"]["card"]["model"], "version": (models_used["audio"]["card"].get("checkpoint") or {}).get("sha256", "Cnn14_mAP=0.431.pth")[:16], "source": models_used["audio"]["card"]["source"], "trained_on": models_used["audio"]["card"]["trained_on"], "input_transform": "mono, 32 kHz soxr, janelas 10s, log-mel 64 bandas (50Hz-14kHz), media 2048D", "lost": "estereo, <50Hz e >14kHz, dinamica/arco temporal (media), afinacao fina"},
        {"domain": "lyrics", "model": models_used["lyrics"]["card"]["model"], "version": str(models_used["lyrics"]["card"].get("commit", "latest"))[:16], "source": models_used["lyrics"]["card"]["source"], "trained_on": models_used["lyrics"]["card"]["trained_on"], "input_transform": "UTF-8, chunks por linhas <=254 word pieces, media ponderada normalizada L2 (384D)", "lost": "estrutura global entre chunks, prosodia/entrega vocal, polaridade/antonimos"},
        {"domain": "cover", "model": models_used["covers"]["card"]["model"], "version": "IMAGENET1K_V2", "source": models_used["covers"]["card"]["source"], "trained_on": models_used["covers"]["card"]["trained_on"], "input_transform": "RGB (sem alpha), resize lado menor 232px, center crop 224x224, norm ImageNet (2048D)", "lost": "bordas/aspect ratio (crop central), canal alpha, tipografia fina, composicao espacial (GAP)"},
    ])
    model_table.to_csv(os.path.join(OUT_DIR, "section10_learned_models.csv"), index=False)

    print("\n10. REPRESENTACOES (sem leakage em metadados + ecac_extractors oficiais):")
    print(rep_table.to_string(index=False))
    print(f" - 10.1 Concordancia eixo esperado vs observado (treino): {feat_df['matches_expected'].mean()*100:.1f}% ({int(feat_df['matches_expected'].sum())}/{len(feat_df)})")
    for dom, g in feat_df.groupby("domain"):
        print(f"   * {dom:6s}: max |r| valence={g['pearson_valence'].abs().max():.3f}, arousal={g['pearson_arousal'].abs().max():.3f}, concordancia={g['matches_expected'].mean()*100:.1f}%")
    print(f" - 10.5 Tags multi-hot (vocabulario ajustado dentro de cada dobra CV; referencia treino): {tag_vocab_train}")
    return {
        "feature_table": feat_df, "representation_table": rep_table, "model_table": model_table, "models_used": models_used,
        "matrices": {"audio_eng": A, "lyrics_eng": L, "cover_eng": C, "meta_num": meta_num, "meta_tags": meta_tags,
                     "audio_learned": A_l, "lyrics_learned": L_l, "cover_learned": C_l},
        "train_mask": train_mask,
    }


# ==============================================================================
# TAREFA 11: SELECAO E TRANSFORMACAO (IN-FOLD TAG ENCODING + NOGUEIRA STABILITY)
# ==============================================================================
N_SELECT = 20
K_WRAPPER = 15
SEL_DIMS = [3, 5, 10, 20, 40]
LDA_DIM = 3
SELECAO_PARA_12 = "filter"

ENGINEERED_BLOCKS = ["audio_eng", "lyrics_eng", "cover_eng", "meta_num", "meta_tags"]
LEARNED_BLOCKS = ["audio_learned", "lyrics_learned", "cover_learned"]
REPRESENTACOES = {
    "engineered": ENGINEERED_BLOCKS,
    "learned": LEARNED_BLOCKS,
    "both": ENGINEERED_BLOCKS + LEARNED_BLOCKS,
}
for _b in ["audio_eng", "lyrics_eng", "cover_eng", "audio_learned", "lyrics_learned", "cover_learned"]:
    REPRESENTACOES[_b] = [_b]
REPRESENTACOES["metadata"] = ["meta_num", "meta_tags"]
FAMILIAS = ["engineered", "learned", "both"]


class PreparadorMultimodal(BaseEstimator, TransformerMixin):
    """
    Transformador stateful compativel com sklearn Pipeline e base_app/model.joblib.
    Ajusta TUDO estritamente dentro de fit() (dobra de treino):
      - Multi-hot CountVectorizer (binary=True, min_df=3) nas colunas de tags (Genres, Styles)
      - Imputacao pela mediana nas colunas numericas/embeddings
      - Estandardizacao (z-score)
      - Ponderacao opcional por bloco 1/sqrt(d_bloco) para que blocos maiores nao dominem
        a distancia euclidiana nem a variancia vista pela PCA (Seccao 12.4).
    """

    def __init__(self, numeric_slices=None, tag_cols=None, weight_blocks=False, min_df_tags=3):
        self.numeric_slices = numeric_slices or []  # list of (block_name, [col_names])
        self.tag_cols = tag_cols or []              # list of tag column names in DataFrame
        self.weight_blocks = weight_blocks
        self.min_df_tags = min_df_tags

    def fit(self, X_df, y=None):
        self.num_cols_ = [c for _, cols in self.numeric_slices for c in cols]
        self.medians_ = {}
        self.means_ = {}
        self.scales_ = {}
        self.tag_vectorizers_ = {}
        self.feature_names_out_ = []
        self.block_of_feature_ = []
        weights = []

        # Blocos numericos / embeddings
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
            self.feature_names_out_.extend(cols)
            self.block_of_feature_.extend([bname] * len(cols))
            w = (1.0 / np.sqrt(len(cols))) if self.weight_blocks else 1.0
            weights.extend([w] * len(cols))

        # Blocos de tags (multi-hot ajustado APENAS na dobra de treino!)
        if self.tag_cols:
            tag_blocks_n = 0
            tag_names_all = []
            tag_mats = []
            for tcol in self.tag_cols:
                vec = CountVectorizer(
                    tokenizer=_comma_tokenizer, token_pattern=None,
                    binary=True, min_df=self.min_df_tags,
                )
                docs = X_df[tcol].fillna("").astype(str).tolist()
                try:
                    mat = vec.fit_transform(docs).toarray().astype(float)
                    vocab_names = [f"{tcol}:{tok}" for tok in vec.get_feature_names_out()]
                except ValueError:
                    vec = None
                    mat = np.zeros((len(X_df), 0), dtype=float)
                    vocab_names = []
                self.tag_vectorizers_[tcol] = vec
                if mat.shape[1] > 0:
                    tag_mats.append(mat)
                    tag_names_all.extend(vocab_names)
            if tag_mats:
                M_tags = np.hstack(tag_mats)
                mu_t = M_tags.mean(axis=0)
                sd_t = M_tags.std(axis=0)
                sd_t = np.where(sd_t > 1e-12, sd_t, 1.0)
                self.means_["_tags"] = mu_t
                self.scales_["_tags"] = sd_t
                self.feature_names_out_.extend(tag_names_all)
                self.block_of_feature_.extend(["meta_tags"] * len(tag_names_all))
                w_t = (1.0 / np.sqrt(len(tag_names_all))) if self.weight_blocks else 1.0
                weights.extend([w_t] * len(tag_names_all))
            else:
                self.means_["_tags"] = np.zeros(0)
                self.scales_["_tags"] = np.ones(0)

        self.weights_ = np.asarray(weights, dtype=float)
        return self

    def transform(self, X_df):
        parts = []
        for bname, cols in self.numeric_slices:
            arr = X_df[cols].to_numpy(dtype=float)
            filled = np.where(np.isnan(arr), self.medians_[bname], arr)
            parts.append((filled - self.means_[bname]) / self.scales_[bname])

        if self.tag_cols:
            tag_mats = []
            for tcol in self.tag_cols:
                vec = self.tag_vectorizers_.get(tcol)
                if vec is not None:
                    docs = X_df[tcol].fillna("").astype(str).tolist()
                    tag_mats.append(vec.transform(docs).toarray().astype(float))
            if tag_mats:
                M_tags = np.hstack(tag_mats)
                parts.append((M_tags - self.means_["_tags"]) / self.scales_["_tags"])

        Z = np.hstack(parts) if parts else np.zeros((len(X_df), 0), dtype=float)
        return Z * self.weights_

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    """SelectKBest que limita k ao numero real de colunas disponiveis na dobra."""
    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        k_eff = min(int(self.k), X.shape[1])
        self.sel_ = SelectKBest(f_classif, k=k_eff).fit(X, y)
        return self

    def transform(self, X):
        return self.sel_.transform(X)

    def get_support(self, indices=False):
        return self.sel_.get_support(indices=indices)


class SafePCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=10, random_state=SEED):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        d = min(int(self.n_components), X.shape[0] - 1, X.shape[1])
        self.pca_ = PCA(n_components=max(1, d), random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def _dual_lw_factors(X):
    """Decomposicao exata de sklearn._cov(X, shrinkage='auto') = A^T A + diag(d) em O(n^2 p)."""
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


class SafeLDA(BaseEstimator, TransformerMixin):
    """LDA com encolhimento de Ledoit-Wolf (identico a sklearn eigen+auto, com aceleracao exata de Woodbury para d >> n)."""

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

                op_Sb = LinearOperator((d, d), matvec=lambda v: At.T @ (At @ v) - Aw.T @ (Aw @ v) + db * v, dtype=np.float64)
                op_Sw = LinearOperator((d, d), matvec=lambda v: Aw.T @ (Aw @ v) + dw * v, dtype=np.float64)

                def _sw_inv(u):
                    iu = inv_dw * u
                    sol = scipy_linalg.cho_solve(cho, Aw @ iu, check_finite=False)
                    return iu - Aw_inv.T @ sol

                op_Sw_inv = LinearOperator((d, d), matvec=_sw_inv, dtype=np.float64)
                v0 = np.ones(d, dtype=np.float64) / np.sqrt(d)
                evals, evecs = eigsh(op_Sb, k=k, M=op_Sw, Minv=op_Sw_inv, which="LA", v0=v0, tol=1e-11)
                order = np.argsort(evals)[::-1]
                W = evecs[:, order]
                # Canonizar sinal de cada vetor proprio para determinismo absoluto
                for j in range(W.shape[1]):
                    if W[np.argmax(np.abs(W[:, j])), j] < 0:
                        W[:, j] *= -1.0
                self.scalings_ = W
                self.eigenvalues_ = evals[order]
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


def _construir_tratamento_df(treatment, dimension, numeric_slices, tag_cols, weight_blocks=None):
    if weight_blocks is None:
        weight_blocks = treatment in ("pca", "lda")
    prep = PreparadorMultimodal(numeric_slices=numeric_slices, tag_cols=tag_cols, weight_blocks=weight_blocks)
    if treatment in ("selected", "filter"):
        red = SafeSelectKBest(k=dimension)
    elif treatment == "embedded":
        red = SelectFromModel(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), max_features=dimension, threshold=-np.inf)
    elif treatment == "pca":
        red = SafePCA(n_components=dimension, random_state=SEED)
    elif treatment == "lda":
        red = SafeLDA(n_components=min(dimension, LDA_DIM))
    else:
        raise ValueError(treatment)
    return Pipeline([("prep", prep), ("red", red)])


def _prever_grelha(Z_train, y_train, Z_test, n_classes, class_weight=None, metrics=("euclidean", "manhattan")):
    k_max = min(31, Z_train.shape[0])
    votes = {}
    for metric in metrics:
        nn = NearestNeighbors(n_neighbors=k_max, metric=metric).fit(Z_train)
        dist, idx = nn.kneighbors(Z_test)
        onehot = np.eye(n_classes)[y_train[idx]]
        for weights in ("uniform", "distance"):
            if weights == "uniform":
                w = np.ones_like(dist)
            else:
                with np.errstate(divide="ignore"):
                    w = 1.0 / dist
                exact = np.isinf(w)
                rows = exact.any(axis=1)
                w[rows] = exact[rows].astype(float)
            if class_weight is not None:
                w = w * class_weight[y_train[idx]]
            votes[(metric, weights)] = np.cumsum(onehot * w[:, :, None], axis=1)
    predictions = {}
    for k in range(1, 32, 2):
        if k > k_max:
            continue
        for metric in metrics:
            for weights in ("uniform", "distance"):
                predictions[(k, metric, weights)] = votes[(metric, weights)][:, k - 1, :].argmax(axis=1)
    return predictions


def _avaliar_condicao_df(X_df, y, groups, construtor, n_classes, seed=SEED, metrics=("euclidean", "manhattan")):
    """Avaliacao aninhada Artist-Disjoint 5x5 CV. Todo ajuste ocorre estritamente dentro de cada dobra."""
    t0 = time.time()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    labels = np.arange(n_classes)
    grelha_local = [(k, m, w) for k in range(1, 32, 2) for m in metrics for w in ("uniform", "distance")]
    accs, f1s, chosen = [], [], []
    for fold, (tr_idx, val_idx) in enumerate(outer.split(X_df, y, groups)):
        X_tr, y_tr, g_tr = X_df.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
        scores = {cfg: [] for cfg in grelha_local}
        for in_tr, in_val in inner.split(X_tr, y_tr, g_tr):
            pipe = construtor()
            pipe.fit(X_tr.iloc[in_tr], y_tr[in_tr])
            Zt = pipe.transform(X_tr.iloc[in_tr])
            Zv = pipe.transform(X_tr.iloc[in_val])
            preds = _prever_grelha(Zt, y_tr[in_tr], Zv, n_classes, metrics=metrics)
            for cfg, p in preds.items():
                scores[cfg].append(f1_score(y_tr[in_val], p, labels=labels, average="macro", zero_division=0))
        best_cfg = max(grelha_local, key=lambda c: np.mean(scores[c]) if scores[c] else -1.0)
        pipe = construtor()
        pipe.fit(X_tr, y_tr)
        Zt = pipe.transform(X_tr)
        Zv = pipe.transform(X_df.iloc[val_idx])
        p = _prever_grelha(Zt, y_tr, Zv, n_classes, metrics=metrics)[best_cfg]
        accs.append(float(accuracy_score(y[val_idx], p)))
        f1s.append(float(f1_score(y[val_idx], p, labels=labels, average="macro", zero_division=0)))
        chosen.append(best_cfg)
    return {
        "accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)), "acc_folds": accs,
        "macro_f1": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)), "f1_folds": f1s,
        "hyperparameters": chosen, "seconds": float(time.time() - t0),
    }


def _carregar_dados_multimodais(meta_all_df, train_clean_ids=None, resultado_10=None):
    """Monta DataFrame completo alinhado por Audio_Song para treino (limpo) e teste (congelado)."""
    ids = np.load(os.path.join(OUT_DIR, "section10_ids.npy"))
    train_mask = np.load(os.path.join(OUT_DIR, "section10_train_mask.npy"))
    A = np.load(os.path.join(OUT_DIR, "section10_engineered_audio.npy"))
    L = np.load(os.path.join(OUT_DIR, "section10_engineered_lyrics.npy"))
    C = np.load(os.path.join(OUT_DIR, "section10_engineered_cover.npy"))
    Mn = np.load(os.path.join(OUT_DIR, "section10_metadata_num.npy"))
    Mt = pd.read_csv(os.path.join(OUT_DIR, "section10_metadata_tags.csv"), dtype=str, keep_default_na=False)
    Al = np.load(os.path.join(OUT_DIR, "section10_learned_audio_panns.npy"))
    Ll = np.load(os.path.join(OUT_DIR, "section10_learned_lyrics_sbert.npy"))
    Cl = np.load(os.path.join(OUT_DIR, "section10_learned_cover_resnet50.npy"))

    block_cols = {
        "audio_eng": [f"audio_eng:{c}" for c in AUDIO_NAMES],
        "lyrics_eng": [f"lyrics_eng:{c}" for c in LYRICS_NAMES],
        "cover_eng": [f"cover_eng:{c}" for c in COVER_NAMES],
        "meta_num": [f"meta_num:{c}" for c in META_NUM_NAMES],
        "meta_tags": [f"meta_tag:{c}" for c in META_TAG_COLS],
        "audio_learned": [f"panns_{i:04d}" for i in range(Al.shape[1])],
        "lyrics_learned": [f"sbert_{i:03d}" for i in range(Ll.shape[1])],
        "cover_learned": [f"resnet_{i:04d}" for i in range(Cl.shape[1])],
    }
    dfs = [
        pd.DataFrame(A, columns=block_cols["audio_eng"]),
        pd.DataFrame(L, columns=block_cols["lyrics_eng"]),
        pd.DataFrame(C, columns=block_cols["cover_eng"]),
        pd.DataFrame(Mn, columns=block_cols["meta_num"]),
        pd.DataFrame({"meta_tag:Genres": Mt["Genres"].values, "meta_tag:Styles": Mt["Styles"].values}),
        pd.DataFrame(Al, columns=block_cols["audio_learned"]),
        pd.DataFrame(Ll, columns=block_cols["lyrics_learned"]),
        pd.DataFrame(Cl, columns=block_cols["cover_learned"]),
    ]
    full_df = pd.concat(dfs, axis=1)

    meta_idx = meta_all_df.drop_duplicates(subset=["Audio_Song"]).set_index("Audio_Song").loc[ids].reset_index()
    artists = _normalizar_artistas(meta_idx).to_numpy()
    classes = np.array(list(QUADRANTS))
    cls_map = {q: i for i, q in enumerate(classes)}
    y_all = meta_idx["Quadrant"].map(cls_map).to_numpy()

    if train_clean_ids is None:
        cleaned_tr_path = os.path.join(OUT_DIR, "section04_cleaned_train.csv")
        if os.path.isfile(cleaned_tr_path):
            train_clean_ids = set(pd.read_csv(cleaned_tr_path)["Audio_Song"].astype(str))
        else:
            train_clean_ids = set(ids[train_mask])

    tr_sel = np.array([sid in train_clean_ids for sid in ids], dtype=bool)
    te_sel = ~train_mask
    return {
        "full_df": full_df, "block_cols": block_cols, "meta": meta_idx,
        "ids": ids, "y_all": y_all, "artists_all": artists, "classes": classes,
        "train_idx": np.flatnonzero(tr_sel), "test_idx": np.flatnonzero(te_sel),
        "X_train_df": full_df.iloc[np.flatnonzero(tr_sel)].reset_index(drop=True),
        "y_train": y_all[tr_sel], "groups_train": artists[tr_sel], "ids_train": ids[tr_sel],
        "X_test_df": full_df.iloc[np.flatnonzero(te_sel)].reset_index(drop=True),
        "y_test": y_all[te_sel], "groups_test": artists[te_sel], "ids_test": ids[te_sel],
    }


def _spec_blocos(representation, dados):
    blocks = REPRESENTACOES[representation]
    num_slices = [(b, dados["block_cols"][b]) for b in blocks if b != "meta_tags"]
    tag_cols = dados["block_cols"]["meta_tags"] if "meta_tags" in blocks else []
    return num_slices, tag_cols


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan


def tarefa_11_selecao_transformacao(meta_all_df, resultado_10=None):
    """
    Tarefa 11:
    11.1 Filtro (ANOVA F), Wrapper (SequentialFeatureSelector com Pipeline sem leakage!),
         Embutido (RandomForest MDI) nas features engineered de treino + estabilidade de Nogueira.
    11.2-11.3 Desempenho in-fold, estabilidade e custo (wrapper).
    11.4 PCA (variancia explicada + analise paralela de Horn) e LDA (max 3 dims, shrinkage).
    11.5-11.6 Sinal por dimensao individual de embeddings e concentracao de distancias.
    """
    dados = _carregar_dados_multimodais(meta_all_df, resultado_10=resultado_10)
    X_df, y, groups, classes = dados["X_train_df"], dados["y_train"], dados["groups_train"], dados["classes"]
    n_classes = len(classes)
    num_slices_e, tag_cols_e = _spec_blocos("engineered", dados)

    # 11.1 Selecao nas features engineered (treino)
    prep_full = PreparadorMultimodal(num_slices_e, tag_cols_e, weight_blocks=False).fit(X_df)
    Xs = prep_full.transform(X_df)
    names = list(prep_full.feature_names_out_)
    blocks_of = list(prep_full.block_of_feature_)
    p = len(names)

    t0 = time.time()
    F, _ = f_classif(Xs, y)
    F = np.nan_to_num(F)
    t_filter = time.time() - t0
    sel_filter = set(np.argsort(-F, kind="stable")[:N_SELECT].tolist())

    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xs, y)
    imp = rf.feature_importances_
    t_embedded = time.time() - t0
    sel_embedded = set(np.argsort(-imp, kind="stable")[:N_SELECT].tolist())

    # Wrapper: SequentialFeatureSelector com StandardScaler + kNN dentro das dobras Artist-Disjoint (sem leakage!)
    cache_w = os.path.join(OUT_DIR, "section11_wrapper_cache_v2.npz")
    checksum = float(np.nansum(Xs))
    if os.path.isfile(cache_w) and int(np.load(cache_w)["p"]) == p and np.isclose(float(np.load(cache_w)["chk"]), checksum):
        cw = np.load(cache_w)
        w_sup, t_wrapper = cw["support"], float(cw["seconds"])
        print("  11.1 Wrapper: carregado da cache")
    else:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xs, y, groups))
        # Pre-filtra top 60 por F ou executa em todas? Executa em todas as features engineered para fidelidade total!
        pipe_w = Pipeline([("sc", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=K_WRAPPER))])
        sfs = SequentialFeatureSelector(pipe_w, n_features_to_select=N_SELECT, direction="forward", scoring="f1_macro", cv=splits, n_jobs=-1)
        t0 = time.time()
        sfs.fit(Xs, y)
        t_wrapper = time.time() - t0
        w_sup = sfs.get_support()
        np.savez(cache_w, support=w_sup, seconds=t_wrapper, p=p, chk=checksum)
    sel_wrapper = set(np.flatnonzero(w_sup).tolist())

    sets = {"filter": sel_filter, "wrapper": sel_wrapper, "embedded": sel_embedded}
    all3 = sorted(sets["filter"] & sets["wrapper"] & sets["embedded"])
    at_least2 = sorted(i for i in range(p) if sum(i in s for s in sets.values()) >= 2)
    rank_sp = float(spearmanr(F, imp).correlation)

    methods = ["filter", "wrapper", "embedded"]
    overlap = pd.DataFrame([[len(sets[a] & sets[b]) for b in methods] for a in methods], index=methods, columns=methods)
    jaccard = pd.DataFrame([[_jaccard(sets[a], sets[b]) for b in methods] for a in methods], index=methods, columns=methods)
    overlap.to_csv(os.path.join(OUT_DIR, "section11_selection_overlap.csv"))
    jaccard.to_csv(os.path.join(OUT_DIR, "section11_selection_jaccard.csv"))

    sel_tbl = pd.DataFrame({
        "feature": names, "block": blocks_of, "F_score": F, "rf_importance": imp,
        "in_filter": [i in sel_filter for i in range(p)],
        "in_wrapper": [i in sel_wrapper for i in range(p)],
        "in_embedded": [i in sel_embedded for i in range(p)],
    })
    sel_tbl["n_methods"] = sel_tbl[["in_filter", "in_wrapper", "in_embedded"]].sum(axis=1)
    sel_tbl = sel_tbl.sort_values(["n_methods", "F_score"], ascending=[False, False])
    sel_tbl[sel_tbl["n_methods"] > 0].to_csv(os.path.join(OUT_DIR, "section11_selected_features.csv"), index=False)

    # 11.2 Filtro vs Embutido in-fold em Nested Artist-Disjoint CV
    infold = {}
    for m in ("filter", "embedded"):
        infold[m] = _avaliar_condicao_df(X_df, y, groups, lambda trt=m: _construir_tratamento_df(trt, N_SELECT, num_slices_e, tag_cols_e), n_classes)
    infold_df = pd.DataFrame([{"method": m, "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"], "accuracy": r["accuracy"], "seconds": r["seconds"]} for m, r in infold.items()])
    infold_df.to_csv(os.path.join(OUT_DIR, "section11_selection_infold_scores.csv"), index=False)

    # 11.3 Estabilidade (Jaccard + Nogueira Phi) nas 5 dobras externas + custo
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_df, y, groups))
    stab_j, stab_nog, fit_sec = {}, {}, {}
    name_to_idx = {nm: i for i, nm in enumerate(names)}
    for m in ("filter", "embedded"):
        chosen_sets, Z_rows, times = [], [], []
        for tr_i, _ in outer:
            pipe = _construir_tratamento_df(m, N_SELECT, num_slices_e, tag_cols_e)
            t0 = time.time()
            pipe.fit(X_df.iloc[tr_i], y[tr_i])
            times.append(time.time() - t0)
            fnames_fold = pipe.named_steps["prep"].feature_names_out_
            sup_names = {fnames_fold[idx] for idx in np.flatnonzero(pipe.named_steps["red"].get_support())}
            chosen_sets.append(sup_names)
            Z_rows.append([1 if nm in sup_names else 0 for nm in names])
        stab_j[m] = float(np.mean([_jaccard(chosen_sets[i], chosen_sets[j]) for i in range(5) for j in range(i + 1, 5)]))
        stab_nog[m] = float(_nogueira_stability(np.asarray(Z_rows)))
        fit_sec[m] = float(np.mean(times))
    fit_sec["wrapper"] = t_wrapper

    fits_per_cell = 5 * (1 + 5)
    p_fam = {}
    for fam in FAMILIAS:
        ns, tc = _spec_blocos(fam, dados)
        p_fam[fam] = PreparadorMultimodal(ns, tc).fit(X_df).transform(X_df).shape[1]
    cost_rows = []
    for m in ("filter", "embedded", "wrapper"):
        tot_s = sum(fit_sec[m] * (p_fam[f] / p) * ((d / N_SELECT) if m == "wrapper" else 1.0) * fits_per_cell for f in FAMILIAS for d in SEL_DIMS)
        cost_rows.append({"method": m, "sec_per_fit_eng": round(fit_sec[m], 4), "jaccard_stability": round(stab_j.get(m, np.nan), 4), "nogueira_phi": round(stab_nog.get(m, np.nan), 4), "est_hours_in_12": round(tot_s / 3600.0, 2)})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(os.path.join(OUT_DIR, "section11_selection_cost.csv"), index=False)

    # 11.4 PCA (variancia explicada + analise paralela de Horn) e LDA (max 3 dims)
    pca_summary, pca_models = [], {}
    rng_pa = np.random.default_rng(SEED)
    for rep in FAMILIAS + ["audio_eng", "lyrics_eng", "cover_eng", "metadata", "audio_learned", "lyrics_learned", "cover_learned"]:
        ns, tc = _spec_blocos(rep, dados)
        Xw = PreparadorMultimodal(ns, tc, weight_blocks=True).fit_transform(X_df)
        pca = PCA(svd_solver="full", random_state=SEED).fit(Xw)
        cum = np.cumsum(pca.explained_variance_ratio_)
        # Analise paralela de Horn (10 matrizes Gaussianas com a mesma escala marginal por coluna)
        n_horn = np.nan
        if rep in FAMILIAS:
            eig = pca.explained_variance_
            col_sd = np.std(Xw, axis=0, keepdims=True)
            m_cmp = min(120, min(Xw.shape) - 1, len(eig))
            noise_eigs = np.array([
                PCA(svd_solver="randomized", n_components=m_cmp, random_state=i).fit(rng_pa.normal(size=Xw.shape) * col_sd).explained_variance_
                for i in range(10)
            ])
            n_horn = int((eig[:m_cmp] > np.percentile(noise_eigs, 95, axis=0)[:m_cmp]).sum())
        pca_models[rep] = (Xw, pca, cum)
        pca_summary.append({
            "representation": rep, "native_dim": Xw.shape[1],
            "comps_90pct": int(np.searchsorted(cum, 0.90) + 1),
            "horn_parallel_dims": n_horn,
            "var_2": round(float(cum[min(1, len(cum) - 1)]), 4),
            "var_20": round(float(cum[min(19, len(cum) - 1)]), 4),
        })
    pca_sum_df = pd.DataFrame(pca_summary)
    pca_sum_df.to_csv(os.path.join(OUT_DIR, "section11_pca_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for rep, (_, _, cum) in pca_models.items():
        bold = rep in FAMILIAS
        ax.plot(np.arange(1, len(cum) + 1), cum, lw=2.3 if bold else 1.0, ls="-" if bold else "--", label=rep)
    ax.axhline(0.90, color="#888", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Numero de componentes principais")
    ax.set_ylabel("Variancia explicada acumulada")
    ax.set_title("Seccao 11.4 — Variancia Explicada PCA (Treino, Blocos Ponderados 1/sqrt(d_b))", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section11_explained_variance.png"), dpi=160)
    plt.close(fig)

    # Projecoes 2D PCA vs LDA in-sample vs LDA held-out (dobra 1)
    tr0, va0 = outer[0]
    fig, axes = plt.subplots(len(FAMILIAS), 3, figsize=(14.5, 4.2 * len(FAMILIAS)))
    lda_info = []
    for row, rep in enumerate(FAMILIAS):
        ns, tc = _spec_blocos(rep, dados)
        Xw, pca, _ = pca_models[rep]
        p_pca = pca.transform(Xw)[:, :2]
        lda_full = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=LDA_DIM).fit(Xw, y)
        p_lda_in = lda_full.transform(Xw)[:, :2]
        lda_info.append({"representation": rep, "max_lda_dims": n_classes - 1, "lda_evr": [round(float(x), 4) for x in lda_full.explained_variance_ratio_]})
        pipe_cv = _construir_tratamento_df("lda", LDA_DIM, ns, tc).fit(X_df.iloc[tr0], y[tr0])
        p_lda_out = pipe_cv.transform(X_df.iloc[va0])[:, :2]
        for col_i, (pts, lbls, ttl) in enumerate([
            (p_pca, y, f"{rep}: PCA (nao supervisionada)"),
            (p_lda_in, y, f"{rep}: LDA ajustada e projetada no treino"),
            (p_lda_out, y[va0], f"{rep}: LDA ajustada em 4/5, projetada em 1/5"),
        ]):
            for ci, cname in enumerate(classes):
                m = lbls == ci
                axes[row, col_i].scatter(pts[m, 0], pts[m, 1], s=10, alpha=0.65, label=cname)
            axes[row, col_i].set_title(ttl, fontsize=9, fontweight="bold")
        axes[row, 0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section11_projections_2d.png"), dpi=150)
    plt.close(fig)
    pd.DataFrame(lda_info).to_csv(os.path.join(OUT_DIR, "section11_lda_info.csv"), index=False)

    # 11.5 Sinal por dimensao individual (engineered vs learned)
    sd_rows = []
    for rep in ["audio_eng", "lyrics_eng", "cover_eng", "metadata", "audio_learned", "lyrics_learned", "cover_learned"]:
        ns, tc = _spec_blocos(rep, dados)
        Xtmp = PreparadorMultimodal(ns, tc, weight_blocks=False).fit_transform(X_df)
        Fv, pv = f_classif(Xtmp, y)
        Fv, pv = np.nan_to_num(Fv), np.nan_to_num(pv, nan=1.0)
        sd_rows.append({
            "representation": rep, "dimensions": Xtmp.shape[1],
            "max_F": round(float(Fv.max()), 2), "median_F": round(float(np.median(Fv)), 2),
            "share_sig_bonferroni": round(float(np.mean(pv < 0.05 / Xtmp.shape[1])), 4),
        })
    sd_df = pd.DataFrame(sd_rows)
    sd_df.to_csv(os.path.join(OUT_DIR, "section11_single_dimension_signal.csv"), index=False)

    # 11.6 Concentracao das distancias com o crescimento de d
    ns_b, tc_b = _spec_blocos("both", dados)
    Xb = PreparadorMultimodal(ns_b, tc_b, weight_blocks=False).fit_transform(X_df)
    n_obs, p_b = Xb.shape
    rng_d = np.random.RandomState(SEED)
    perm = rng_d.permutation(p_b)
    noise = rng_d.normal(size=(n_obs, p_b))
    dims_c = sorted(set([d for d in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if d < p_b] + [p_b]))
    c_rows = []
    for d in dims_c:
        for src, mat in (("musicas (colunas aleatorias de both)", Xb[:, perm[:d]]), ("ruido Gaussiano (mesmo n)", noise[:, :d])):
            D = pairwise_distances(mat)
            np.fill_diagonal(D, np.nan)
            near, far = np.nanmin(D, axis=1), np.nanmax(D, axis=1)
            c_rows.append({"source": src, "dimension": d, "nearest_over_mean": round(float(np.mean(near) / np.nanmean(D)), 4), "relative_contrast": round(float(np.mean((far - near) / near)), 4)})
    conc_df = pd.DataFrame(c_rows)
    conc_df.to_csv(os.path.join(OUT_DIR, "section11_distance_concentration.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for src, g in conc_df.groupby("source"):
        axes[0].plot(g["dimension"], g["nearest_over_mean"], marker="o", label=src)
        axes[1].plot(g["dimension"], g["relative_contrast"], marker="o", label=src)
    for ax, lbl in zip(axes, ["dist. vizinho mais proximo / dist. media", "(mais distante - mais proximo) / mais proximo"]):
        ax.set_xscale("log")
        ax.set_xlabel("Numero de dimensoes (d)")
        ax.set_ylabel(lbl)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Seccao 11.6 — Concentracao das Distancias (n={n_obs} musicas de treino)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section11_distance_concentration.png"), dpi=160)
    plt.close(fig)

    print(f"\n11. SELECAO E TRANSFORMACAO (n={n_obs} musicas limpas de treino; engineered p={p}):")
    print(" - 11.1 Sobreposicao (top 20):\n", overlap.to_string())
    print(f" - Spearman F vs RF: {rank_sp:.3f} | Nos 3 metodos ({len(all3)}): {[names[i] for i in all3]}")
    print(" - 11.2 In-fold kNN (Artist-Disjoint):\n", infold_df.round(4).to_string(index=False))
    print(" - 11.3 Custo e estabilidade (Jaccard + Nogueira Phi):\n", cost_df.to_string(index=False))
    print(" - 11.4 PCA resumo:\n", pca_sum_df.to_string(index=False))
    print(" - 11.5 Sinal univariado por bloco:\n", sd_df.to_string(index=False))
    return {"overlap": overlap, "jaccard": jaccard, "all3": [names[i] for i in all3], "in_fold": infold_df, "cost": cost_df, "pca_summary": pca_sum_df, "single_dim": sd_df, "concentration": conc_df}


# ==============================================================================
# TAREFA 12: REPRESENTACAO CONTRA TRATAMENTO (EXPERIENCIAS 3 E 4)
# ==============================================================================
DIMS_12 = list(SEL_DIMS)  # [3, 5, 10, 20, 40]
TRATAMENTOS_12 = {"selected": SELECAO_PARA_12, "pca": "pca", "lda": "lda"}
COLUNAS_12 = list(TRATAMENTOS_12)
DOMINIOS_12 = {
    "audio": ["audio_eng", "audio_learned"],
    "lyrics": ["lyrics_eng", "lyrics_learned"],
    "cover": ["cover_eng", "cover_learned"],
    "metadata": ["meta_num", "meta_tags"],
}
CACHE_12 = os.path.join(OUT_DIR, "section12_cells_v2.json")


def _hp_str(hp):
    return "; ".join(f"k={k},{m[:3]},{w[:4]}" for k, m, w in hp)


def tarefa_12_representacao_vs_tratamento(meta_all_df, resultado_10=None):
    """
    Tarefa 12 (Experiencias 3 e 4):
    Grelha {engineered, learned, both} x {selected, pca, lda} em 5 dimensoes [3, 5, 10, 20, 40]
    (LDA apenas em d=3). Todo o pre-processamento (incluindo tags multi-hot, imputacao,
    estandardizacao, pesos 1/sqrt(d_b), selecao/PCA/LDA e afinacao kNN) decorre dentro de cada dobra.
    """
    dados = _carregar_dados_multimodais(meta_all_df, resultado_10=resultado_10)
    X_df, y, groups, classes = dados["X_train_df"], dados["y_train"], dados["groups_train"], dados["classes"]
    n_classes = len(classes)
    chk = round(float(X_df.select_dtypes(include=[np.number]).sum().sum()), 3)

    cells = {}
    if os.path.isfile(CACHE_12):
        with open(CACHE_12, encoding="utf-8") as fh:
            c = json.load(fh)
        if c.get("n") == len(y) and c.get("seed") == SEED and np.isclose(c.get("chk", -1), chk, rtol=1e-4):
            cells = c["cells"]

    rows = []
    for rep in FAMILIAS:
        ns, tc = _spec_blocos(rep, dados)
        for col, metodo in TRATAMENTOS_12.items():
            dims = [LDA_DIM] if col == "lda" else DIMS_12
            for d in dims:
                key = f"{rep}|{col}|{d}"
                if key not in cells:
                    print(f"  [12] A avaliar {key} ...")
                    r = _avaliar_condicao_df(X_df, y, groups, lambda m=metodo, dim=d, n_s=ns, t_c=tc: _construir_tratamento_df(m, dim, n_s, t_c), n_classes)
                    r["hyperparameters"] = [list(h) for h in r["hyperparameters"]]
                    cells[key] = r
                    _save_json({"n": len(y), "seed": SEED, "chk": chk, "cells": cells}, CACHE_12)
                else:
                    print(f"  [12 cache] {key}")
                r = cells[key]
                hp = [tuple(h) for h in r["hyperparameters"]]
                rows.append({
                    "representation": rep, "treatment": col, "dimension": d,
                    "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"], "f1_folds": r["f1_folds"],
                    "accuracy": r["accuracy"], "accuracy_std": r["accuracy_std"],
                    "seconds": r["seconds"], "hyperparameters": hp,
                    "metric_chosen": [h[1] for h in hp],
                })

    grid = pd.DataFrame(rows)
    grid_csv = grid.copy()
    grid_csv["hyperparameters"] = grid_csv["hyperparameters"].apply(_hp_str)
    grid_csv.drop(columns=["f1_folds", "metric_chosen"]).to_csv(os.path.join(OUT_DIR, "section12_grid_long.csv"), index=False)

    g_txt = grid.copy()
    g_txt["cell"] = g_txt.apply(lambda r: f"{r.macro_f1:.3f} ± {r.macro_f1_std:.3f}", axis=1)
    piv_txt = g_txt.pivot(index="representation", columns=["treatment", "dimension"], values="cell").reindex(FAMILIAS)
    piv_txt.to_csv(os.path.join(OUT_DIR, "section12_grid_report.csv"))

    best = grid.loc[grid["macro_f1"].idxmax()]

    # 12.1-12.3 Analises e leituras 14.1 com teste t corrigido de Nadeau-Bengio
    best_by_rep = grid.loc[grid.groupby("representation")["macro_f1"].idxmax()].sort_values("macro_f1", ascending=False)
    best_by_trt = grid.loc[grid.groupby("treatment")["macro_f1"].idxmax()].sort_values("macro_f1", ascending=False)
    nb_exp3 = _corrected_resampled_t(best_by_rep.iloc[0]["f1_folds"], best_by_rep.iloc[1]["f1_folds"])
    nb_exp4 = _corrected_resampled_t(best_by_trt.iloc[0]["f1_folds"], best_by_trt.iloc[1]["f1_folds"])

    # 12.4 Juncao de blocos (com vs sem pesos 1/sqrt(d_b) em both/PCA)
    ns_b, tc_b = _spec_blocos("both", dados)
    sub_bp = grid[(grid["representation"] == "both") & (grid["treatment"] == "pca")]
    d_bp = int(sub_bp.loc[sub_bp["macro_f1"].idxmax(), "dimension"])
    unw = _avaliar_condicao_df(X_df, y, groups, lambda: _construir_tratamento_df("pca", d_bp, ns_b, tc_b, weight_blocks=False), n_classes)
    w_row = sub_bp[sub_bp["dimension"] == d_bp].iloc[0]
    shares = {}
    for wb in (False, True):
        pipe = _construir_tratamento_df("pca", d_bp, ns_b, tc_b, weight_blocks=wb).fit(X_df, y)
        pca_o = pipe.named_steps["red"].pca_
        bof = np.asarray(pipe.named_steps["prep"].block_of_feature_)
        contrib = (pca_o.components_ ** 2 * pca_o.explained_variance_[:, None]).sum(axis=0)
        contrib = contrib / contrib.sum()
        shares[wb] = {b: round(float(contrib[bof == b].sum()), 4) for b in REPRESENTACOES["both"]}
    join_tbl = pd.DataFrame([{"block": b, "var_share_unweighted": shares[False][b], "var_share_weighted": shares[True][b]} for b in REPRESENTACOES["both"]])
    join_cmp = pd.DataFrame([
        {"join": "sem pesos por bloco", "dimension": d_bp, "macro_f1": unw["macro_f1"], "macro_f1_std": unw["macro_f1_std"]},
        {"join": "com pesos 1/sqrt(d_bloco)", "dimension": d_bp, "macro_f1": w_row["macro_f1"], "macro_f1_std": w_row["macro_f1_std"]},
    ])
    join_tbl.to_csv(os.path.join(OUT_DIR, "section12_join_block_shares.csv"), index=False)
    join_cmp.to_csv(os.path.join(OUT_DIR, "section12_join_comparison.csv"), index=False)

    # 12.5 Comparacao de distancias (euclidean vs manhattan vs cosine) na melhor celula de cada representacao
    # Partilha o ajuste do pipeline nas dobras para avaliar as 3 metricas de distancia numa so passagem
    dist_rows = []
    outer_12_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    labels_12_5 = np.arange(n_classes)
    for rep in FAMILIAS:
        b_rep = grid[grid["representation"] == rep].sort_values("macro_f1", ascending=False).iloc[0]
        ns_r, tc_r = _spec_blocos(rep, dados)
        m_key, dim_r = TRATAMENTOS_12[b_rep["treatment"]], int(b_rep["dimension"])
        f1_by_met = {met: [] for met in ("euclidean", "manhattan", "cosine")}
        for fold, (tr_idx, val_idx) in enumerate(outer_12_5.split(X_df, y, groups)):
            X_tr, y_tr, g_tr = X_df.iloc[tr_idx], y[tr_idx], groups[tr_idx]
            inner_12_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
            in_scores = {met: {(k, met, w): [] for k in range(1, 32, 2) for w in ("uniform", "distance")} for met in f1_by_met}
            for in_tr, in_val in inner_12_5.split(X_tr, y_tr, g_tr):
                pipe = _construir_tratamento_df(m_key, dim_r, ns_r, tc_r).fit(X_tr.iloc[in_tr], y_tr[in_tr])
                Zt, Zv = pipe.transform(X_tr.iloc[in_tr]), pipe.transform(X_tr.iloc[in_val])
                preds_all = _prever_grelha(Zt, y_tr[in_tr], Zv, n_classes, metrics=("euclidean", "manhattan", "cosine"))
                for (k, met, w), p in preds_all.items():
                    in_scores[met][(k, met, w)].append(f1_score(y_tr[in_val], p, labels=labels_12_5, average="macro", zero_division=0))
            pipe = _construir_tratamento_df(m_key, dim_r, ns_r, tc_r).fit(X_tr, y_tr)
            Zt, Zv = pipe.transform(X_tr), pipe.transform(X_df.iloc[val_idx])
            preds_out = _prever_grelha(Zt, y_tr, Zv, n_classes, metrics=("euclidean", "manhattan", "cosine"))
            for met in f1_by_met:
                best_cfg = max(in_scores[met], key=lambda c: np.mean(in_scores[met][c]))
                f1_by_met[met].append(float(f1_score(y[val_idx], preds_out[best_cfg], labels=labels_12_5, average="macro", zero_division=0)))
        for met in ("euclidean", "manhattan", "cosine"):
            dist_rows.append({"representation": rep, "cell": f"{b_rep['treatment']}, d={dim_r}", "metric": met, "macro_f1": round(float(np.mean(f1_by_met[met])), 4), "macro_f1_std": round(float(np.std(f1_by_met[met])), 4)})
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(os.path.join(OUT_DIR, "section12_metric_forced.csv"), index=False)

    # 12.6 Melhor celula repetida por dominio isolado
    best_blocks = REPRESENTACOES[best["representation"]]
    dom_rows = [{"domain": f"todos ({best['representation']})", "blocks": "+".join(best_blocks), "macro_f1": round(best["macro_f1"], 4), "macro_f1_std": round(best["macro_f1_std"], 4)}]
    for dom, cands in DOMINIOS_12.items():
        use_b = [b for b in cands if b in best_blocks]
        if not use_b:
            continue
        ns_d = [(b, dados["block_cols"][b]) for b in use_b if b != "meta_tags"]
        tc_d = dados["block_cols"]["meta_tags"] if "meta_tags" in use_b else []
        r_d = _avaliar_condicao_df(X_df, y, groups, lambda m=TRATAMENTOS_12[best["treatment"]], dim=int(best["dimension"]), n_s=ns_d, t_c=tc_d: _construir_tratamento_df(m, dim, n_s, t_c), n_classes)
        dom_rows.append({"domain": dom, "blocks": "+".join(use_b), "macro_f1": round(r_d["macro_f1"], 4), "macro_f1_std": round(r_d["macro_f1_std"], 4)})
    dom_df = pd.DataFrame(dom_rows)
    dom_df.to_csv(os.path.join(OUT_DIR, "section12_per_domain.csv"), index=False)

    # 12.7 Custo e grafico grelha
    tol = float(best["macro_f1_std"])
    cost_df = grid[["representation", "treatment", "dimension", "macro_f1", "macro_f1_std", "seconds"]].copy()
    cost_df["loss_vs_best"] = best["macro_f1"] - cost_df["macro_f1"]
    cost_df["within_tol"] = cost_df["loss_vs_best"] <= tol
    cost_df = cost_df.sort_values("seconds").reset_index(drop=True)
    cost_df.to_csv(os.path.join(OUT_DIR, "section12_cost.csv"), index=False)
    cheapest = cost_df[cost_df["within_tol"]].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    colors = {"engineered": "#2b6cb0", "learned": "#dd6b20", "both": "#27ae60"}
    for rep in FAMILIAS:
        for trt, ls in (("selected", "-"), ("pca", "--")):
            s = grid[(grid["representation"] == rep) & (grid["treatment"] == trt)].sort_values("dimension")
            axes[0].errorbar(s["dimension"], s["macro_f1"], yerr=s["macro_f1_std"], color=colors[rep], ls=ls, marker="o", capsize=2, label=f"{rep}/{trt}")
        s = grid[(grid["representation"] == rep) & (grid["treatment"] == "lda")]
        axes[0].errorbar(s["dimension"], s["macro_f1"], yerr=s["macro_f1_std"], color=colors[rep], marker="s", ms=8, ls="none", capsize=2, label=f"{rep}/lda")
    axes[0].set_xscale("log")
    axes[0].set_xticks(DIMS_12)
    axes[0].set_xticklabels(DIMS_12)
    axes[0].set_xlabel("Dimensao (d)")
    axes[0].set_ylabel("Macro-F1 (Artist-Disjoint, media ± dp)")
    axes[0].set_title("Seccao 12 — Macro-F1 vs Dimensao (Grelha Exp 3 e 4)", fontweight="bold")
    axes[0].legend(fontsize=7.5, ncol=2)

    markers = {"selected": "o", "pca": "^", "lda": "s"}
    for _, r in cost_df.iterrows():
        axes[1].scatter(r["seconds"], r["macro_f1"], color=colors[r["representation"]], marker=markers[r["treatment"]], s=55, alpha=0.85)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Tempo de avaliacao aninhada (s)")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("Custo vs Pontuacao (cor=rep., forma=trat.)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section12_grid.png"), dpi=160)
    plt.close(fig)

    carried = {
        "representation": str(best["representation"]), "treatment": str(best["treatment"]),
        "treatment_key": TRATAMENTOS_12[str(best["treatment"])], "dimension": int(best["dimension"]),
        "macro_f1": float(best["macro_f1"]), "macro_f1_std": float(best["macro_f1_std"]),
        "f1_folds": list(best["f1_folds"]),
        "accuracy": float(best["accuracy"]), "accuracy_std": float(best["accuracy_std"]),
        "hyperparameters_per_fold": [list(h) for h in best["hyperparameters"]],
        "exp3_best_vs_next": {
            "A": f"{best_by_rep.iloc[0]['representation']} ({best_by_rep.iloc[0]['treatment']}, d={int(best_by_rep.iloc[0]['dimension'])})",
            "B": f"{best_by_rep.iloc[1]['representation']} ({best_by_rep.iloc[1]['treatment']}, d={int(best_by_rep.iloc[1]['dimension'])})",
            "score_A": float(best_by_rep.iloc[0]["macro_f1"]), "score_B": float(best_by_rep.iloc[1]["macro_f1"]),
            "nadeau_bengio": nb_exp3,
        },
        "exp4_best_vs_next": {
            "A": f"{best_by_trt.iloc[0]['treatment']} ({best_by_trt.iloc[0]['representation']}, d={int(best_by_trt.iloc[0]['dimension'])})",
            "B": f"{best_by_trt.iloc[1]['treatment']} ({best_by_trt.iloc[1]['representation']}, d={int(best_by_trt.iloc[1]['dimension'])})",
            "score_A": float(best_by_trt.iloc[0]["macro_f1"]), "score_B": float(best_by_trt.iloc[1]["macro_f1"]),
            "nadeau_bengio": nb_exp4,
        },
        "cheapest_within_tol": {"representation": str(cheapest["representation"]), "treatment": str(cheapest["treatment"]), "dimension": int(cheapest["dimension"]), "macro_f1": float(cheapest["macro_f1"]), "seconds": float(cheapest["seconds"])},
    }
    _save_json(carried, os.path.join(OUT_DIR, "section12_carried_cell.json"))

    print("\n12. GRELHA (Experiencias 3 e 4 — Macro-F1 ± dp):")
    print(piv_txt.to_string())
    print(f" - Melhor celula levada para 13: {carried['representation']} / {carried['treatment']} / d={carried['dimension']} -> Macro-F1={carried['macro_f1']*100:.2f}% ± {carried['macro_f1_std']*100:.2f}%")
    print(" - 12.4 Juncao de blocos:\n", join_cmp.round(4).to_string(index=False))
    print(" - 12.5 Distancias (incl. cosine):\n", dist_df.to_string(index=False))
    print(" - 12.6 Ablacao por dominio:\n", dom_df.to_string(index=False))
    return {"grid": grid, "carried": carried, "join": (join_tbl, join_cmp), "distances": dist_df, "per_domain": dom_df, "cost": cost_df}


# ==============================================================================
# TAREFA 13: BALANCEAMENTO DE CLASSES (EXPERIENCIA 5)
# ==============================================================================
SMOTE_K = 5
OUTRO_REMEDIO = "balanced_vote"
CONDICOES_13 = ["untreated", "smote", OUTRO_REMEDIO, "ceiling"]


def _smote(Z, y, n_classes, rng, k=SMOTE_K):
    counts = np.bincount(y, minlength=n_classes)
    target = counts.max()
    new_Z, new_y, parents = [], [], []
    for c in range(n_classes):
        need = int(target - counts[c])
        if need <= 0 or counts[c] < 2:
            continue
        idx = np.flatnonzero(y == c)
        Zc = Z[idx]
        kk = min(k, len(idx) - 1)
        nbrs = NearestNeighbors(n_neighbors=kk + 1).fit(Zc).kneighbors(Zc)[1]
        base = rng.randint(0, len(idx), need)
        partner = nbrs[base, rng.randint(1, kk + 1, need)]
        gap = rng.rand(need, 1)
        new_Z.append(Zc[base] + gap * (Zc[partner] - Zc[base]))
        new_y.append(np.full(need, c))
        parents.append(idx[base])
    if not new_Z:
        return Z, y, np.zeros(len(y), dtype=bool), np.arange(len(y))
    syn_Z, syn_y, p_idx = np.vstack(new_Z), np.concatenate(new_y), np.concatenate(parents)
    return (
        np.vstack([Z, syn_Z]), np.concatenate([y, syn_y]),
        np.concatenate([np.zeros(len(y), dtype=bool), np.ones(len(syn_y), dtype=bool)]),
        np.concatenate([np.arange(len(y)), p_idx]),
    )


def _aplicar_remedio_13(Z, y, remedy, n_classes, rng):
    cw = None
    if remedy == "smote":
        Z, y, _, _ = _smote(Z, y, n_classes, rng)
    elif remedy == OUTRO_REMEDIO:
        counts = np.bincount(y, minlength=n_classes).astype(float)
        cw = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    return Z, y, cw


def _restaurar_dados_13(meta_all_df, dados, needed_blocks):
    """Restaura as musicas subamostradas de Q2/Q4 a partir de merge_original/ (NUNCA entra no teste)."""
    orig = pd.read_csv(os.path.join(ORIG_DIR, "metadata.csv"), encoding="utf-8")
    present = set(meta_all_df["Audio_Song"].astype(str))
    tests = set(pd.read_csv(os.path.join(ECAC_DIR, "test_songs.csv"))["Audio_Song"].astype(str))
    cands = orig[~orig["Audio_Song"].astype(str).isin(present)].drop_duplicates(subset=["Audio_Song"]).copy()
    assert not cands["Audio_Song"].astype(str).isin(tests).any(), "Musica restaurada pertence ao teste!"

    # Exclui qualquer musica restaurada que partilhe artista+titulo base com treino OU teste
    key_fn = lambda df: (_normalizar_artistas(df) + "||" + df["Title"].apply(_titulo_base))
    all_ecac_keys = set(key_fn(meta_all_df.drop_duplicates(subset=["Audio_Song"])))
    cands = cands[~key_fn(cands).isin(all_ecac_keys)].copy().reset_index(drop=True)
    cands = _limpar_tabela_para_10(cands)

    rdir = os.path.join(OUT_DIR, "section13_restored")
    os.makedirs(rdir, exist_ok=True)
    r_ids = cands["Audio_Song"].astype(str).tolist()
    r_lids = cands["Lyric_Song"].astype(str).tolist()

    parts = []
    if any(b in needed_blocks for b in ("audio_eng", "lyrics_eng", "cover_eng")):
        A_r, L_r, C_r = _engineered_matrices(r_ids, r_lids, cache_dir=rdir)
        parts.extend([
            pd.DataFrame(A_r, columns=dados["block_cols"]["audio_eng"]),
            pd.DataFrame(L_r, columns=dados["block_cols"]["lyrics_eng"]),
            pd.DataFrame(C_r, columns=dados["block_cols"]["cover_eng"]),
        ])
    if any(b in needed_blocks for b in ("audio_learned", "lyrics_learned", "cover_learned")):
        Al_r, Ll_r, Cl_r, _ = _learned_matrices_oficiais(r_ids, r_lids, cache_dir=rdir)
        parts.extend([
            pd.DataFrame(Al_r, columns=dados["block_cols"]["audio_learned"]),
            pd.DataFrame(Ll_r, columns=dados["block_cols"]["lyrics_learned"]),
            pd.DataFrame(Cl_r, columns=dados["block_cols"]["cover_learned"]),
        ])
    parts.append(pd.DataFrame(cands[META_NUM_NAMES].to_numpy(dtype=np.float32), columns=dados["block_cols"]["meta_num"]))
    parts.append(pd.DataFrame({
        "meta_tag:Genres": cands["Genres"].fillna("").astype(str).values,
        "meta_tag:Styles": cands["Styles"].fillna("").astype(str).values,
    }))
    X_rest_df = pd.concat(parts, axis=1)
    cls_map = {q: i for i, q in enumerate(dados["classes"])}
    return {
        "X_df": X_rest_df,
        "y": cands["Quadrant"].map(cls_map).to_numpy(),
        "groups": cands["Artist_canonical"].to_numpy(),
        "ids": np.asarray(r_ids),
    }


def _avaliar_condicao_13_df(X_df, y, groups, construtor, n_classes, remedy="untreated", extra=None, seed=SEED):
    t0 = time.time()
    labels = np.arange(n_classes)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s, chosen, recalls = [], [], [], []
    cm_tot = np.zeros((n_classes, n_classes), dtype=int)

    def _merge_extra(X_base, y_base, forbidden):
        if extra is None:
            return X_base, y_base
        keep = ~np.isin(extra["groups"], list(forbidden))
        if not np.any(keep):
            return X_base, y_base
        return pd.concat([X_base, extra["X_df"].iloc[np.flatnonzero(keep)]], ignore_index=True), np.concatenate([y_base, extra["y"][keep]])

    for fold, (tr_idx, val_idx) in enumerate(outer.split(X_df, y, groups)):
        outer_forb = set(groups[val_idx])
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
        X_f, y_f, g_f = X_df.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        scores = {cfg: [] for cfg in GRELHA}
        for step, (in_tr, in_val) in enumerate(inner.split(X_f, y_f, g_f)):
            forb = outer_forb | set(g_f[in_val])
            Xt, yt = _merge_extra(X_f.iloc[in_tr], y_f[in_tr], forb)
            pipe = construtor().fit(Xt, yt)
            Zt, Zv = pipe.transform(Xt), pipe.transform(X_f.iloc[in_val])
            rng = np.random.RandomState(seed + 1000 * fold + step)
            Zt, yt, cw = _aplicar_remedio_13(Zt, yt, remedy, n_classes, rng)
            preds = _prever_grelha(Zt, yt, Zv, n_classes, class_weight=cw)
            for cfg, p in preds.items():
                scores[cfg].append(f1_score(y_f[in_val], p, labels=labels, average="macro", zero_division=0))
        best_cfg = max(GRELHA, key=lambda c: np.mean(scores[c]) if scores[c] else -1.0)
        Xt, yt = _merge_extra(X_f, y_f, outer_forb)
        pipe = construtor().fit(Xt, yt)
        Zt, Zv = pipe.transform(Xt), pipe.transform(X_df.iloc[val_idx])
        rng = np.random.RandomState(seed + 1000 * fold + 999)
        Zt, yt, cw = _aplicar_remedio_13(Zt, yt, remedy, n_classes, rng)
        pred = _prever_grelha(Zt, yt, Zv, n_classes, class_weight=cw)[best_cfg]
        accs.append(float(accuracy_score(y[val_idx], pred)))
        f1s.append(float(f1_score(y[val_idx], pred, labels=labels, average="macro", zero_division=0)))
        recalls.append(recall_score(y[val_idx], pred, labels=labels, average=None, zero_division=0))
        cm_tot += confusion_matrix(y[val_idx], pred, labels=labels)
        chosen.append(best_cfg)

    return {
        "accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
        "macro_f1": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)), "f1_folds": f1s,
        "recall_per_class": np.mean(recalls, axis=0), "recall_per_class_std": np.std(recalls, axis=0),
        "confusion": cm_tot, "hyperparameters": chosen, "seconds": float(time.time() - t0),
    }


def tarefa_13_balanceamento(meta_all_df, resultado_10=None, resultado_12=None):
    """
    Tarefa 13 (Experiencia 5):
    Quatro condicoes: untreated, smote (dentro da dobra), balanced_vote (pesos inversos de classe),
    e ceiling (restauro de Q2/Q4 a partir de merge_original/ apenas no treino).
    Inclui analise por classe Q2 vs Q4 (13.2), geometria de vizinhos SMOTE + grafico 2D (13.3)
    e demonstracao de SMOTE no sitio errado antes da divisao CV (13.4).
    """
    dados = _carregar_dados_multimodais(meta_all_df, resultado_10=resultado_10)
    if resultado_12 is not None:
        carried = resultado_12["carried"]
    else:
        with open(os.path.join(OUT_DIR, "section12_carried_cell.json"), encoding="utf-8") as fh:
            carried = json.load(fh)
    rep, trt, trt_key, dim = carried["representation"], carried["treatment"], carried["treatment_key"], int(carried["dimension"])
    ns, tc = _spec_blocos(rep, dados)
    X_df, y, groups, classes = dados["X_train_df"], dados["y_train"], dados["groups_train"], list(dados["classes"])
    n_classes = len(classes)

    print(f"\n13. BALANCEAMENTO DE CLASSES (celula levada: {rep} / {trt} / d={dim}, n={len(y)}):")
    restored = _restaurar_dados_13(meta_all_df, dados, REPRESENTACOES[rep])
    construtor = lambda: _construir_tratamento_df(trt_key, dim, ns, tc)

    # Partilha a transformacao por dobra entre untreated, smote e balanced_vote (identico matematicamente, 3x mais rapido)
    results = {}
    t0_sh = time.time()
    print("  [13] A avaliar untreated, smote e balanced_vote (partilhando dobras) ...")
    remedies_shared = ["untreated", "smote", OUTRO_REMEDIO]
    labels_13 = np.arange(n_classes)
    outer_13 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    acc_s = {r: [] for r in remedies_shared}
    f1_s = {r: [] for r in remedies_shared}
    ch_s = {r: [] for r in remedies_shared}
    rec_s = {r: [] for r in remedies_shared}
    cm_s = {r: np.zeros((n_classes, n_classes), dtype=int) for r in remedies_shared}
    for fold, (tr_idx, val_idx) in enumerate(outer_13.split(X_df, y, groups)):
        inner_13 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
        X_f, y_f, g_f = X_df.iloc[tr_idx], y[tr_idx], groups[tr_idx]
        in_scores = {r: {cfg: [] for cfg in GRELHA} for r in remedies_shared}
        for step, (in_tr, in_val) in enumerate(inner_13.split(X_f, y_f, g_f)):
            pipe = construtor().fit(X_f.iloc[in_tr], y_f[in_tr])
            Zt, Zv = pipe.transform(X_f.iloc[in_tr]), pipe.transform(X_f.iloc[in_val])
            for rem in remedies_shared:
                rng = np.random.RandomState(SEED + 1000 * fold + step)
                Zt_r, yt_r, cw_r = _aplicar_remedio_13(Zt, y_f[in_tr], rem, n_classes, rng)
                preds = _prever_grelha(Zt_r, yt_r, Zv, n_classes, class_weight=cw_r)
                for cfg, p in preds.items():
                    in_scores[rem][cfg].append(f1_score(y_f[in_val], p, labels=labels_13, average="macro", zero_division=0))
        pipe = construtor().fit(X_f, y_f)
        Zt, Zv = pipe.transform(X_f), pipe.transform(X_df.iloc[val_idx])
        for rem in remedies_shared:
            best_cfg = max(GRELHA, key=lambda c: np.mean(in_scores[rem][c]))
            rng = np.random.RandomState(SEED + 1000 * fold + 999)
            Zt_r, yt_r, cw_r = _aplicar_remedio_13(Zt, y_f, rem, n_classes, rng)
            pred = _prever_grelha(Zt_r, yt_r, Zv, n_classes, class_weight=cw_r)[best_cfg]
            acc_s[rem].append(float(accuracy_score(y[val_idx], pred)))
            f1_s[rem].append(float(f1_score(y[val_idx], pred, labels=labels_13, average="macro", zero_division=0)))
            rec_s[rem].append(recall_score(y[val_idx], pred, labels=labels_13, average=None, zero_division=0))
            cm_s[rem] += confusion_matrix(y[val_idx], pred, labels=labels_13)
            ch_s[rem].append(best_cfg)
    for rem in remedies_shared:
        results[rem] = {
            "accuracy": float(np.mean(acc_s[rem])), "accuracy_std": float(np.std(acc_s[rem])),
            "macro_f1": float(np.mean(f1_s[rem])), "macro_f1_std": float(np.std(f1_s[rem])), "f1_folds": f1_s[rem],
            "recall_per_class": np.mean(rec_s[rem], axis=0), "recall_per_class_std": np.std(rec_s[rem], axis=0),
            "confusion": cm_s[rem], "hyperparameters": ch_s[rem], "seconds": float((time.time() - t0_sh) / len(remedies_shared)),
        }
    print("  [13] A avaliar ceiling (dados restaurados de merge_original/ apenas no treino) ...")
    results["ceiling"] = _avaliar_condicao_13_df(X_df, y, groups, construtor, n_classes, "untreated", extra=restored)

    unt, ceil = results["untreated"]["macro_f1"], results["ceiling"]["macro_f1"]
    gap = ceil - unt
    cond_rows = []
    for cond in CONDICOES_13:
        r = results[cond]
        row = {
            "condition": cond, "macro_f1": round(r["macro_f1"], 4), "macro_f1_std": round(r["macro_f1_std"], 4),
            "accuracy": round(r["accuracy"], 4), "diff_vs_untreated": round(r["macro_f1"] - unt, 4),
            "gap_recovered": round((r["macro_f1"] - unt) / gap, 4) if gap > 1e-9 else np.nan,
            "hyperparameters": _hp_str(r["hyperparameters"]),
        }
        for i, c in enumerate(classes):
            row[f"recall_{c}"] = round(float(r["recall_per_class"][i]), 4)
        cond_rows.append(row)
        pd.DataFrame(r["confusion"], index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes]).to_csv(
            os.path.join(OUT_DIR, f"section13_confusion_{cond}.csv")
        )
    cond_df = pd.DataFrame(cond_rows)
    cond_df.to_csv(os.path.join(OUT_DIR, "section13_conditions.csv"), index=False)

    # Testes Nadeau-Bengio vs untreated
    nb_smote = _corrected_resampled_t(results["smote"]["f1_folds"], results["untreated"]["f1_folds"])
    nb_other = _corrected_resampled_t(results[OUTRO_REMEDIO]["f1_folds"], results["untreated"]["f1_folds"])

    # 13.2 Analise por classe (foco Q2 vs Q4)
    pc_rows = []
    for i, c in enumerate(classes):
        cm_row = results["untreated"]["confusion"][i].astype(float)
        cm_share = cm_row / max(cm_row.sum(), 1.0)
        cm_share[i] = 0.0
        pc_rows.append({
            "class": c, "train_n": int((y == i).sum()), "restored_n": int((restored["y"] == i).sum()),
            "recall_untreated": round(float(results["untreated"]["recall_per_class"][i]), 4),
            "recall_smote": round(float(results["smote"]["recall_per_class"][i]), 4),
            f"recall_{OUTRO_REMEDIO}": round(float(results[OUTRO_REMEDIO]["recall_per_class"][i]), 4),
            "recall_ceiling": round(float(results["ceiling"]["recall_per_class"][i]), 4),
            "most_confused_untreated": classes[int(cm_share.argmax())],
            "confused_share": round(float(cm_share.max()), 4),
        })
    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(os.path.join(OUT_DIR, "section13_per_class.csv"), index=False)

    # 13.3 Amostras sinteticas entre as reais em 2D + vizinhos sinteticos
    tr0, va0 = next(iter(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_df, y, groups)))
    p0 = construtor().fit(X_df.iloc[tr0], y[tr0])
    Zt0, Zv0 = p0.transform(X_df.iloc[tr0]), p0.transform(X_df.iloc[va0])
    Z_res, y_res, is_syn, _ = _smote(Zt0, y[tr0], n_classes, np.random.RandomState(SEED))
    _, nbrs = NearestNeighbors(n_neighbors=5).fit(Z_res).kneighbors(Zv0)
    syn_stats = []
    for i, c in enumerate(classes):
        vc = y[va0] == i
        syn_stats.append({
            "class": c, "real_train": int((y[tr0] == i).sum()), "synthetic_added": int((y_res[is_syn] == i).sum()),
            "share_5NN_synthetic_on_val": round(float(is_syn[nbrs[vc]].mean()), 4) if vc.any() else np.nan,
        })
    pd.DataFrame(syn_stats).to_csv(os.path.join(OUT_DIR, "section13_smote_neighbours.csv"), index=False)

    P2 = PCA(n_components=2, random_state=SEED).fit(Zt0).transform(Z_res) if Zt0.shape[1] > 2 else Z_res
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    cols_q = ["#e67e22", "#c0392b", "#2980b9", "#27ae60"]
    for i, c in enumerate(classes):
        r_m, s_m = (~is_syn) & (y_res == i), is_syn & (y_res == i)
        ax.scatter(P2[r_m, 0], P2[r_m, 1], s=18, alpha=0.72, color=cols_q[i], label=f"{c} reais ({r_m.sum()})")
        if s_m.any():
            ax.scatter(P2[s_m, 0], P2[s_m, 1], s=30, marker="x", alpha=0.75, color=cols_q[i], label=f"{c} SMOTE ({s_m.sum()})")
    ax.set_xlabel("Componente 1")
    ax.set_ylabel("Componente 2")
    ax.set_title("Seccao 13.3 — Amostras Sinteticas SMOTE Entre as Musicas Reais (Dobra 1)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section13_smote_2d.png"), dpi=160)
    plt.close(fig)

    # 13.4 SMOTE aplicado no sitio errado (ANTES da divisao CV!)
    pipe_all = construtor().fit(X_df, y)
    Z_all = pipe_all.transform(X_df)
    Z_wrong, y_wrong, syn_w, parents_w = _smote(Z_all, y, n_classes, np.random.RandomState(SEED))
    g_wrong = np.concatenate([groups, groups[parents_w[len(y):]]])
    labels_arr = np.arange(n_classes)

    def _eval_z_wrong(splitter, grp, only_real=False):
        f1s_w, accs_w = [], []
        splits = splitter.split(Z_wrong, y_wrong, grp) if grp is not None else splitter.split(Z_wrong, y_wrong)
        for tr_i, va_i in splits:
            if only_real:
                va_i = va_i[~syn_w[va_i]]
            preds = _prever_grelha(Z_wrong[tr_i], y_wrong[tr_i], Z_wrong[va_i], n_classes)
            best_p = max(preds.values(), key=lambda p: f1_score(y_wrong[va_i], p, labels=labels_arr, average="macro", zero_division=0))
            f1s_w.append(float(f1_score(y_wrong[va_i], best_p, labels=labels_arr, average="macro", zero_division=0)))
            accs_w.append(float(accuracy_score(y_wrong[va_i], best_p)))
        return float(np.mean(f1s_w)), float(np.std(f1s_w)), float(np.mean(accs_w))

    wf_strat_all = _eval_z_wrong(StratifiedKFold(5, shuffle=True, random_state=SEED), None, only_real=False)
    wf_strat_real = _eval_z_wrong(StratifiedKFold(5, shuffle=True, random_state=SEED), None, only_real=True)
    wf_grp_all = _eval_z_wrong(StratifiedGroupKFold(5, shuffle=True, random_state=SEED), g_wrong, only_real=False)
    right_f1 = results["smote"]["macro_f1"]
    wrong_df = pd.DataFrame([
        {"cenario": "SMOTE dentro da dobra de treino (CORRETO)", "macro_f1": round(right_f1, 4), "std": round(results["smote"]["macro_f1_std"], 4), "accuracy": round(results["smote"]["accuracy"], 4), "inflacao_pp": 0.0},
        {"cenario": "SMOTE antes de CV Artist-Disjoint (sinteticas avaliadas)", "macro_f1": round(wf_grp_all[0], 4), "std": round(wf_grp_all[1], 4), "accuracy": round(wf_grp_all[2], 4), "inflacao_pp": round((wf_grp_all[0] - right_f1) * 100, 2)},
        {"cenario": "SMOTE antes de CV Estratificado (so reais avaliadas)", "macro_f1": round(wf_strat_real[0], 4), "std": round(wf_strat_real[1], 4), "accuracy": round(wf_strat_real[2], 4), "inflacao_pp": round((wf_strat_real[0] - right_f1) * 100, 2)},
        {"cenario": "SMOTE antes de CV Estratificado (todas avaliadas)", "macro_f1": round(wf_strat_all[0], 4), "std": round(wf_strat_all[1], 4), "accuracy": round(wf_strat_all[2], 4), "inflacao_pp": round((wf_strat_all[0] - right_f1) * 100, 2)},
    ])
    wrong_df.to_csv(os.path.join(OUT_DIR, "section13_wrong_place.csv"), index=False)

    # Melhor remedio valido para levar para a Seccao 14 (nunca ceiling!)
    valid_remedies = ["untreated", "smote", OUTRO_REMEDIO]
    best_remedy = max(valid_remedies, key=lambda c: results[c]["macro_f1"])
    exp5_summary = {
        "carried_cell": {"representation": rep, "treatment": trt, "treatment_key": trt_key, "dimension": dim},
        "best_remedy": best_remedy,
        "best_remedy_f1": float(results[best_remedy]["macro_f1"]),
        "best_remedy_f1_std": float(results[best_remedy]["macro_f1_std"]),
        "untreated_f1": float(unt), "ceiling_f1": float(ceil), "gap": float(gap),
        "conditions": cond_rows, "per_class": pc_rows, "wrong_place": wrong_df.to_dict(orient="records"),
        "nadeau_bengio_smote_vs_untreated": nb_smote,
        "nadeau_bengio_other_vs_untreated": nb_other,
    }
    _save_json(exp5_summary, os.path.join(OUT_DIR, "section13_exp5.json"))

    print("\n13.1 Quatro condicoes (Experiencia 5):")
    print(cond_df.drop(columns=["hyperparameters"]).to_string(index=False))
    print("\n13.2 Recall por classe (Q2 vs Q4):")
    print(pc_df.to_string(index=False))
    print("\n13.4 SMOTE no sitio errado:")
    print(wrong_df.to_string(index=False))
    print(f" -> Remedio selecionado para a pipeline final (Seccao 14): {best_remedy} (Macro-F1={results[best_remedy]['macro_f1']*100:.2f}%)")
    return exp5_summary


# ==============================================================================
# CLASSIFICADOR KNN COM REMEDIO DE BALANCEAMENTO (COMPATIVEL COM PIPELINE/JOBLIB)
# ==============================================================================
class BalancedKNNClassifier(BaseEstimator):
    """Wrapper sklearn de KNeighborsClassifier com suporte a balanced_vote ou SMOTE no fit()."""

    def __init__(self, n_neighbors=5, metric="euclidean", weights="uniform", remedy="untreated", random_state=SEED):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.remedy = remedy
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_c = len(self.classes_)
        self.class_weight_ = None
        if self.remedy == "smote":
            X, y_idx, _, _ = _smote(X, y_idx, n_c, np.random.RandomState(self.random_state))
        elif self.remedy == OUTRO_REMEDIO:
            counts = np.bincount(y_idx, minlength=n_c).astype(float)
            self.class_weight_ = counts.sum() / (n_c * np.maximum(counts, 1.0))
        self.X_fit_ = X
        self.y_fit_idx_ = y_idx
        self.nn_ = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(X)), metric=self.metric).fit(X)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        dist, idx = self.nn_.kneighbors(X)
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
        if self.class_weight_ is not None:
            w = w * self.class_weight_[self.y_fit_idx_[idx]]
        scores = (onehot * w[:, :, None]).sum(axis=1)
        denom = scores.sum(axis=1, keepdims=True)
        return np.where(denom > 0, scores / denom, 1.0 / n_c)

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[probs.argmax(axis=1)]

    def kneighbors(self, X, n_neighbors=None):
        return self.nn_.kneighbors(np.asarray(X, dtype=float), n_neighbors=n_neighbors or self.n_neighbors)


# ==============================================================================
# TAREFA 14: MODELO FINAL E AVALIACAO UNICA NO CONJUNTO DE TESTE
# ==============================================================================
def tarefa_14_modelo_final_e_teste(meta_all_df):
    """
    Tarefa 14:
    14.1 Reune as 5 experiencias numa tabela e num grafico unico.
    14.2 Constroi a pipeline final, escolhe hiperparametros por CV Artist-Disjoint nas
         musicas de treino, reajusta em TODAS elas e pontua UMA UNICA VEZ nas 409 de teste.
    14.3-14.7 IC 95% (bootstrap percentil + Wilson), comparacao com validacao (incluindo
         decomposicao artistas vistos vs ineditos no teste), matriz de confusao, metricas
         por classe com IC, curva score vs k, comparacao vs baselines (+ McNemar) e classe Q4 (41).
    """
    dados = _carregar_dados_multimodais(meta_all_df)
    X_tr_df, y_tr, g_tr = dados["X_train_df"], dados["y_train"], dados["groups_train"]
    X_te_df, y_te, g_te = dados["X_test_df"], dados["y_test"], dados["groups_test"]
    classes = list(dados["classes"])
    n_classes = len(classes)

    with open(os.path.join(OUT_DIR, "section08_exp1.json"), encoding="utf-8") as fh:
        exp1 = json.load(fh)
    with open(os.path.join(OUT_DIR, "section09_exp2.json"), encoding="utf-8") as fh:
        exp2 = json.load(fh)
    with open(os.path.join(OUT_DIR, "section12_carried_cell.json"), encoding="utf-8") as fh:
        exp34 = json.load(fh)
    with open(os.path.join(OUT_DIR, "section13_exp5.json"), encoding="utf-8") as fh:
        exp5 = json.load(fh)

    # 14.1 Tabela unificada das 5 experiencias
    s9_map = {r["step"]: r for r in exp2["steps"]}
    remedy_final = exp5["best_remedy"]
    rep_final = exp34["representation"]
    trt_final = exp34["treatment"]
    trt_key = exp34["treatment_key"]
    dim_final = int(exp34["dimension"])

    five_exp = [
        {"experiment": "E1 (Protocolo)", "condition A": "5-fold Stratified", "condition B": "5-fold Artist-Disjoint", "score A": round(exp1["stratified_f1"], 4), "score B": round(exp1["disjoint_f1"], 4), "difference": round(exp1["disjoint_f1"] - exp1["stratified_f1"], 4), "hyperparameters": str(exp1["disjoint_params"]), "kept": "B (Artist-Disjoint — cold-start app)"},
        {"experiment": "E2 (Pre-processamento)", "condition A": "Raw (Artist-Disjoint)", "condition B": "Cleaned + Imputed + RobustScaler", "score A": round(s9_map["raw"]["macro_f1"], 4), "score B": round(s9_map["cleaned_imputed_RobustScaler"]["macro_f1"], 4), "difference": round(s9_map["cleaned_imputed_RobustScaler"]["macro_f1"] - s9_map["raw"]["macro_f1"], 4), "hyperparameters": s9_map["cleaned_imputed_RobustScaler"]["chosen_hyperparameters"], "kept": "B (Limpeza + Imputacao + RobustScaler)"},
        {"experiment": "E3 (Representacao — linhas)", "condition A": exp34["exp3_best_vs_next"]["B"], "condition B": exp34["exp3_best_vs_next"]["A"], "score A": round(exp34["exp3_best_vs_next"]["score_B"], 4), "score B": round(exp34["exp3_best_vs_next"]["score_A"], 4), "difference": round(exp34["exp3_best_vs_next"]["score_A"] - exp34["exp3_best_vs_next"]["score_B"], 4), "hyperparameters": _hp_str(exp34["hyperparameters_per_fold"]), "kept": f"B ({rep_final})"},
        {"experiment": "E4 (Tratamento — colunas)", "condition A": exp34["exp4_best_vs_next"]["B"], "condition B": exp34["exp4_best_vs_next"]["A"], "score A": round(exp34["exp4_best_vs_next"]["score_B"], 4), "score B": round(exp34["exp4_best_vs_next"]["score_A"], 4), "difference": round(exp34["exp4_best_vs_next"]["score_A"] - exp34["exp4_best_vs_next"]["score_B"], 4), "hyperparameters": _hp_str(exp34["hyperparameters_per_fold"]), "kept": f"B ({trt_final}, d={dim_final})"},
        {"experiment": "E5 (Balanceamento)", "condition A": "Untreated", "condition B": f"{remedy_final} (teto={exp5['ceiling_f1']:.3f})", "score A": round(exp5["untreated_f1"], 4), "score B": round(exp5["best_remedy_f1"], 4), "difference": round(exp5["best_remedy_f1"] - exp5["untreated_f1"], 4), "hyperparameters": next(r["hyperparameters"] for r in exp5["conditions"] if r["condition"] == remedy_final), "kept": f"{'B' if remedy_final != 'untreated' else 'A'} ({remedy_final})"},
    ]
    five_df = pd.DataFrame(five_exp)
    five_df.to_csv(os.path.join(OUT_DIR, "section14_five_experiments.csv"), index=False)

    # Grafico unico das 5 experiencias (14.1)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x, w = np.arange(len(five_df)), 0.35
    ax.bar(x - w / 2, five_df["score A"], width=w, color="#95a5a6", label="Condicao A (referencia)")
    ax.bar(x + w / 2, five_df["score B"], width=w, color="#2b6cb0", label="Condicao B (vencedora/tratada)")
    for i, r in five_df.iterrows():
        ax.text(i - w / 2, r["score A"] + 0.012, f"{r['score A']:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, r["score B"] + 0.012, f"{r['score B']:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(five_df["experiment"], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Macro-F1 (CV)")
    ax.set_title("Seccao 14.1 — Progressao do Macro-F1 ao Longo das Cinco Experiencias", fontsize=11.5, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section14_five_experiments_chart.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 14.2 Escolher hiperparametros finais por CV Artist-Disjoint nas musicas de treino
    ns_f, tc_f = _spec_blocos(rep_final, dados)
    construtor_f = lambda: _construir_tratamento_df(trt_key, dim_final, ns_f, tc_f)
    cv_sel = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    labels_arr = np.arange(n_classes)
    cv_scores_grid = {cfg: [] for cfg in GRELHA}
    for fold, (tr_i, va_i) in enumerate(cv_sel.split(X_tr_df, y_tr, g_tr)):
        p_f = construtor_f().fit(X_tr_df.iloc[tr_i], y_tr[tr_i])
        Zt, Zv = p_f.transform(X_tr_df.iloc[tr_i]), p_f.transform(X_tr_df.iloc[va_i])
        Zt, yt_b, cw = _aplicar_remedio_13(Zt, y_tr[tr_i], remedy_final, n_classes, np.random.RandomState(SEED + fold))
        preds = _prever_grelha(Zt, yt_b, Zv, n_classes, class_weight=cw)
        for cfg, p in preds.items():
            cv_scores_grid[cfg].append(f1_score(y_tr[va_i], p, labels=labels_arr, average="macro", zero_division=0))

    best_hp = max(GRELHA, key=lambda c: np.mean(cv_scores_grid[c]))
    best_k, best_metric, best_weights = best_hp
    val_best_f1 = float(exp5["best_remedy_f1"])

    # Refit em TODAS as musicas limpas de treino e pontuacao UNICA nas 409 de teste!
    final_pipeline = Pipeline([
        ("prep", PreparadorMultimodal(ns_f, tc_f, weight_blocks=(trt_key in ("pca", "lda")))),
        ("red", _construir_tratamento_df(trt_key, dim_final, ns_f, tc_f).named_steps["red"]),
        ("knn", BalancedKNNClassifier(n_neighbors=best_k, metric=best_metric, weights=best_weights, remedy=remedy_final, random_state=SEED)),
    ])
    final_pipeline.fit(X_tr_df, np.array([classes[i] for i in y_tr]))
    y_te_labels = np.array([classes[i] for i in y_te])
    y_pred_labels = final_pipeline.predict(X_te_df)
    y_proba = final_pipeline.predict_proba(X_te_df)

    # 14.3 Pontuacao no teste com IC 95% (bootstrap percentil + Wilson)
    test_f1 = float(f1_score(y_te_labels, y_pred_labels, labels=classes, average="macro", zero_division=0))
    test_acc = float(accuracy_score(y_te_labels, y_pred_labels))
    f1_ci = _bootstrap_ci(lambda yt, yp: f1_score(yt, yp, labels=classes, average="macro", zero_division=0), y_te_labels, y_pred_labels)
    acc_boot_ci = _bootstrap_ci(accuracy_score, y_te_labels, y_pred_labels)
    acc_wilson_ci = _wilson_ci(int(np.sum(y_te_labels == y_pred_labels)), len(y_te_labels))

    # 14.4 Decomposicao no teste: artistas vistos no treino vs artistas ineditos
    tr_artists = set(g_tr)
    seen_mask = np.array([a in tr_artists for a in g_te], dtype=bool)
    f1_seen = float(f1_score(y_te_labels[seen_mask], y_pred_labels[seen_mask], labels=classes, average="macro", zero_division=0))
    f1_unseen = float(f1_score(y_te_labels[~seen_mask], y_pred_labels[~seen_mask], labels=classes, average="macro", zero_division=0))
    acc_seen = float(accuracy_score(y_te_labels[seen_mask], y_pred_labels[seen_mask]))
    acc_unseen = float(accuracy_score(y_te_labels[~seen_mask], y_pred_labels[~seen_mask]))

    # 14.5 & 14.7 Metricas por classe com IC 95% Wilson (Recall/Precision) e Bootstrap (F1) + Matriz de confusao
    cm = confusion_matrix(y_te_labels, y_pred_labels, labels=classes)
    per_class = []
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        sup = int(cm[i, :].sum())
        pred_pos = int(cm[:, i].sum())
        rec = tp / max(sup, 1)
        prec = tp / max(pred_pos, 1)
        f1_c = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rec_ci = _wilson_ci(tp, sup)
        prec_ci = _wilson_ci(tp, pred_pos) if pred_pos > 0 else (0.0, 0.0)
        f1_c_ci = _bootstrap_ci(lambda yt, yp, cls=c: f1_score(yt == cls, yp == cls, zero_division=0), y_te_labels, y_pred_labels)
        per_class.append({
            "class": c, "support": sup, "TP": tp, "FP": fp, "FN": fn,
            "precision": round(prec, 4), "precision_wilson95": [round(prec_ci[0], 4), round(prec_ci[1], 4)],
            "recall": round(rec, 4), "recall_wilson95": [round(rec_ci[0], 4), round(rec_ci[1], 4)],
            "f1": round(f1_c, 4), "f1_boot95": [round(f1_c_ci[0], 4), round(f1_c_ci[1], 4)],
        })
    per_class_df = pd.DataFrame(per_class)
    per_class_df.to_csv(os.path.join(OUT_DIR, "section14_per_class_test.csv"), index=False)

    # Par de classes mais confundido (soma nas duas direcoes M_ij + M_ji, per MT2!)
    pair_conf = {}
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            pair_conf[f"{classes[i]}<->{classes[j]}"] = int(cm[i, j] + cm[j, i])
    most_confused_pair = max(pair_conf.items(), key=lambda kv: kv[1])

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax, cbar=False, annot_kws={"size": 12, "weight": "bold"})
    ax.set_xlabel("Quadrante Previsto")
    ax.set_ylabel("Quadrante Verdadeiro")
    ax.set_title(f"Seccao 14.5 — Matriz de Confusao no Teste (n=409)\nMacro-F1={test_f1*100:.2f}% [{f1_ci[0]*100:.1f}%, {f1_ci[1]*100:.1f}%] | Acc={test_acc*100:.2f}%", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section14_confusion_matrix.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 14.6 Comparacao com baseline da Seccao 7 no teste + teste de McNemar + grafico score vs k
    meta_tr_raw, meta_te_raw, _ = tarefa_1_separar_teste()
    raw_tr_d = meta_tr_raw.drop_duplicates(subset=["Audio_Song"]).copy()
    raw_te_d = meta_te_raw.drop_duplicates(subset=["Audio_Song"]).set_index("Audio_Song").loc[dados["ids_test"]].reset_index()
    num_cols_7 = raw_tr_d.select_dtypes(include=[np.number]).columns.tolist()
    imp7 = SimpleImputer(strategy="median").fit(raw_tr_d[num_cols_7])
    X7_tr, X7_te = imp7.transform(raw_tr_d[num_cols_7]), imp7.transform(raw_te_d[num_cols_7])
    y7_tr, y7_te = raw_tr_d["Quadrant"].to_numpy(), raw_te_d["Quadrant"].to_numpy()
    knn7 = KNeighborsClassifier(n_neighbors=1, metric="euclidean", weights="uniform").fit(X7_tr, y7_tr)
    pred7_te = knn7.predict(X7_te)
    base7_test_f1 = float(f1_score(y7_te, pred7_te, labels=classes, average="macro", zero_division=0))
    base7_test_acc = float(accuracy_score(y7_te, pred7_te))
    mcnemar = _mcnemar_test(y_te_labels, y_pred_labels, pred7_te)

    # Curva score vs k (em CV de treino — NUNCA escolher k no teste!) comparando baseline 7 vs pipeline final
    ks_curve = list(range(1, 32, 2))
    base7_cv_k, final_cv_k = [], []
    skf_k = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k_val in ks_curve:
        # Final pipeline no mesmo metric/weights em CV Artist-Disjoint
        final_cv_k.append(float(np.mean(cv_scores_grid[(k_val, best_metric, best_weights)])))
        # Baseline 7 em CV Artist-Disjoint
        sc7 = []
        g7 = _normalizar_artistas(raw_tr_d).to_numpy()
        for tri, vai in skf_k.split(X7_tr, y7_tr, g7):
            im_f = SimpleImputer(strategy="median")
            p7 = KNeighborsClassifier(n_neighbors=k_val).fit(im_f.fit_transform(raw_tr_d[num_cols_7].iloc[tri]), y7_tr[tri]).predict(im_f.transform(raw_tr_d[num_cols_7].iloc[vai]))
            sc7.append(f1_score(y7_tr[vai], p7, labels=classes, average="macro", zero_division=0))
        base7_cv_k.append(float(np.mean(sc7)))

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(ks_curve, base7_cv_k, "o--", color="#7f8c8d", lw=1.6, label="Baseline Seccao 7 (raw numerico)")
    ax.plot(ks_curve, final_cv_k, "s-", color="#2b6cb0", lw=2.0, label=f"Pipeline Final ({rep_final}/{trt_final}/d={dim_final}/{remedy_final})")
    ax.axvline(best_k, color="#c0392b", linestyle=":", lw=1.3, label=f"k final escolhido = {best_k}")
    ax.set_xlabel("Numero de vizinhos k")
    ax.set_ylabel("Macro-F1 (5-Fold Artist-Disjoint CV no treino)")
    ax.set_title("Seccao 14.6 — Macro-F1 em Funcao de k: Baseline vs Pipeline Final", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section14_score_vs_k.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Guardar predicoes e pipeline ajustada para Seccoes 15 e 16
    pred_df = pd.DataFrame({
        "Audio_Song": dados["ids_test"], "Artist": dados["meta"].iloc[dados["test_idx"]]["Artist"].values,
        "Title": dados["meta"].iloc[dados["test_idx"]]["Title"].values,
        "seen_artist_in_train": seen_mask,
        "true_quadrant": y_te_labels, "pred_quadrant": y_pred_labels,
        **{f"prob_{c}": y_proba[:, i] for i, c in enumerate(classes)},
    })
    pred_df.to_csv(os.path.join(OUT_DIR, "section14_test_predictions.csv"), index=False)
    joblib.dump({"pipeline": final_pipeline, "config": {"representation": rep_final, "treatment": trt_final, "treatment_key": trt_key, "dimension": dim_final, "remedy": remedy_final, "best_hp": list(best_hp)}}, os.path.join(OUT_DIR, "section14_final_model.joblib"))

    res14 = {
        "final_config": {"representation": rep_final, "treatment": trt_final, "dimension": dim_final, "remedy": remedy_final, "k": best_k, "metric": best_metric, "weights": best_weights},
        "best_val_macro_f1": round(val_best_f1, 4),
        "test_macro_f1": round(test_f1, 4), "test_macro_f1_boot95": [round(f1_ci[0], 4), round(f1_ci[1], 4)],
        "test_accuracy": round(test_acc, 4), "test_accuracy_wilson95": [round(acc_wilson_ci[0], 4), round(acc_wilson_ci[1], 4)],
        "test_accuracy_boot95": [round(acc_boot_ci[0], 4), round(acc_boot_ci[1], 4)],
        "gap_test_minus_val_pp": round((test_f1 - val_best_f1) * 100.0, 2),
        "test_seen_artist_n": int(seen_mask.sum()), "test_seen_artist_f1": round(f1_seen, 4), "test_seen_artist_acc": round(acc_seen, 4),
        "test_unseen_artist_n": int((~seen_mask).sum()), "test_unseen_artist_f1": round(f1_unseen, 4), "test_unseen_artist_acc": round(acc_unseen, 4),
        "confusion_matrix": cm.tolist(), "pair_confusions": pair_conf, "most_confused_pair": {"pair": most_confused_pair[0], "count": most_confused_pair[1]},
        "per_class": per_class,
        "baseline_majority_test_acc": round(float(np.mean(y_te_labels == "Q1")), 4),
        "baseline_majority_test_f1": round(float(f1_score(y_te_labels, ["Q1"] * len(y_te_labels), labels=classes, average="macro", zero_division=0)), 4),
        "baseline_sec7_test_f1": round(base7_test_f1, 4), "baseline_sec7_test_acc": round(base7_test_acc, 4),
        "mcnemar_final_vs_sec7": mcnemar,
    }
    _save_json(res14, os.path.join(OUT_DIR, "section14_test_results.json"))

    print("\n14. MODELO FINAL E AVALIACAO UNICA NO TESTE (n=409):")
    print(" - 14.1 Tabela das 5 experiencias:\n", five_df[["experiment", "condition A", "condition B", "score A", "score B", "difference", "kept"]].to_string(index=False))
    print(f" - 14.2 Config final: {res14['final_config']}")
    print(f" - 14.3 Teste Macro-F1 = {test_f1*100:.2f}% (IC 95% bootstrap: [{f1_ci[0]*100:.2f}%, {f1_ci[1]*100:.2f}%]) | Acuracia = {test_acc*100:.2f}% (Wilson 95%: [{acc_wilson_ci[0]*100:.2f}%, {acc_wilson_ci[1]*100:.2f}%])")
    print(f" - 14.4 Gap Teste - Validacao = {res14['gap_test_minus_val_pp']:+.2f} pp | Artistas vistos ({int(seen_mask.sum())}): F1={f1_seen*100:.2f}% vs Ineditos ({int((~seen_mask).sum())}): F1={f1_unseen*100:.2f}%")
    print(f" - 14.5 Par mais confundido: {most_confused_pair[0]} ({most_confused_pair[1]} erros)")
    print(per_class_df.to_string(index=False))
    print(f" - 14.6 Baseline Sec7 teste F1={base7_test_f1*100:.2f}% | McNemar chi2={mcnemar['chi2']:.2f} (p={mcnemar['p_value']:.2e})")
    return res14, final_pipeline, dados


# ==============================================================================
# TAREFA 15: INTERPRETACAO (IMPORTANCIA POR PERMUTACAO EM BLOCOS + VIZINHOS KNN)
# ==============================================================================
def tarefa_15_interpretacao(meta_all_df, final_pipeline=None, dados=None):
    """
    Tarefa 15:
    15.1 Metodo agnostico ao modelo: Importancia por Permutacao (em grupos correlacionados
         com ordem de linhas partilhada para blocos/embeddings + individual para features
         engineered) no conjunto retido + direcao do efeito em Valence e Arousal.
    15.2 Explicacao local nativa do kNN: 2 musicas certas e 2 erradas atraves dos seus k
         vizinhos mais proximos no espaco reduzido.
    15.3 Auditoria face a Seccao 3: confirmar ausencia total de colunas de leakage.
    """
    if dados is None:
        dados = _carregar_dados_multimodais(meta_all_df)
    if final_pipeline is None:
        bundle = joblib.load(os.path.join(OUT_DIR, "section14_final_model.joblib"))
        final_pipeline = bundle["pipeline"]
        cfg = bundle["config"]
    else:
        with open(os.path.join(OUT_DIR, "section14_test_results.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)["final_config"]

    X_te_df, y_te = dados["X_test_df"], dados["y_test"]
    classes = list(dados["classes"])
    y_te_lbl = np.array([classes[i] for i in y_te])
    base_f1 = float(f1_score(y_te_lbl, final_pipeline.predict(X_te_df), labels=classes, average="macro", zero_division=0))

    # 15.1a Importancia por permutacao agrupada por bloco/modalidade (uma permutacao partilhada por bloco!)
    rep_blocks = REPRESENTACOES[cfg["representation"]]
    rng = np.random.default_rng(SEED)
    n_repeats = 30
    base_per_cls = f1_score(y_te_lbl, final_pipeline.predict(X_te_df), labels=classes, average=None, zero_division=0)
    block_imp = []
    block_per_class_drops = {}
    for b in rep_blocks:
        cols = dados["block_cols"][b]
        drops, cls_drops = [], []
        for _ in range(n_repeats):
            order = rng.permutation(len(X_te_df))
            Z_df = X_te_df.copy()
            Z_df[cols] = X_te_df[cols].iloc[order].to_numpy()
            yp = final_pipeline.predict(Z_df)
            sc = f1_score(y_te_lbl, yp, labels=classes, average="macro", zero_division=0)
            sc_c = f1_score(y_te_lbl, yp, labels=classes, average=None, zero_division=0)
            drops.append(base_f1 - sc)
            cls_drops.append(base_per_cls - sc_c)
        mean_cd = np.mean(cls_drops, axis=0)
        block_per_class_drops[b] = {c: round(float(mean_cd[i]), 4) for i, c in enumerate(classes)}
        block_imp.append({
            "group": b, "n_cols": len(cols),
            "mean_f1_drop": round(float(np.mean(drops)), 4), "std_f1_drop": round(float(np.std(drops)), 4),
            **{f"drop_{c}": round(float(mean_cd[i]), 4) for i, c in enumerate(classes)},
        })
    block_imp_df = pd.DataFrame(block_imp).sort_values("mean_f1_drop", ascending=False)
    block_imp_df.to_csv(os.path.join(OUT_DIR, "section15_block_permutation_importance.csv"), index=False)

    # 15.1b Direcao dos eixos discriminantes (LDA/PCA) face a Valence e Arousal no treino + importancia individual engineered
    av = pd.read_csv(os.path.join(ECAC_DIR, "av_values.csv"))[["Audio_Song", "Valence", "Arousal"]].drop_duplicates("Audio_Song")
    av_tr = pd.DataFrame({"Audio_Song": dados["ids_train"]}).merge(av, on="Audio_Song", how="left")
    val_tr, aro_tr = av_tr["Valence"].to_numpy(dtype=float), av_tr["Arousal"].to_numpy(dtype=float)

    Z_tr_red = final_pipeline[:-1].transform(dados["X_train_df"])
    axis_dir_rows = []
    for j in range(Z_tr_red.shape[1]):
        rv, rhov = _corr_pair(Z_tr_red[:, j], val_tr)
        ra, rhoa = _corr_pair(Z_tr_red[:, j], aro_tr)
        dom_ax = f"{'+' if ra >= 0 else '-'}Arousal (r={ra:+.3f})" if abs(np.nan_to_num(ra)) >= abs(np.nan_to_num(rv)) else f"{'+' if rv >= 0 else '-'}Valence (r={rv:+.3f})"
        axis_dir_rows.append({
            "component": f"{cfg['treatment'].upper()}_{j+1}",
            "pearson_valence": round(rv, 4), "spearman_valence": round(rhov, 4),
            "pearson_arousal": round(ra, 4), "spearman_arousal": round(rhoa, 4),
            "primary_direction": dom_ax,
        })
    axis_dir_df = pd.DataFrame(axis_dir_rows)
    axis_dir_df.to_csv(os.path.join(OUT_DIR, "section15_reduced_axes_va_direction.csv"), index=False)

    ind_cols = []
    for b in rep_blocks:
        if b in ("audio_eng", "lyrics_eng", "cover_eng", "meta_num", "meta_tags"):
            ind_cols.extend(dados["block_cols"][b])
    ind_imp = []
    for col in ind_cols:
        drops = []
        for _ in range(15):
            order = rng.permutation(len(X_te_df))
            Z_df = X_te_df.copy()
            Z_df[col] = X_te_df[col].iloc[order].to_numpy()
            sc = f1_score(y_te_lbl, final_pipeline.predict(Z_df), labels=classes, average="macro", zero_division=0)
            drops.append(base_f1 - sc)
        if col.startswith("meta_tag:"):
            r_v, r_a, dir_txt = np.nan, np.nan, "multi-etiqueta"
        else:
            r_v, _ = _corr_pair(dados["X_train_df"][col].to_numpy(dtype=float), val_tr)
            r_a, _ = _corr_pair(dados["X_train_df"][col].to_numpy(dtype=float), aro_tr)
            if abs(np.nan_to_num(r_a)) >= abs(np.nan_to_num(r_v)):
                dir_txt = f"{'+' if r_a >= 0 else '-'}Arousal (r={r_a:+.2f})"
            else:
                dir_txt = f"{'+' if r_v >= 0 else '-'}Valence (r={r_v:+.2f})"
        ind_imp.append({"feature": col, "mean_f1_drop": round(float(np.mean(drops)), 4), "std_f1_drop": round(float(np.std(drops)), 4), "corr_valence": round(r_v, 3) if np.isfinite(r_v) else np.nan, "corr_arousal": round(r_a, 3) if np.isfinite(r_a) else np.nan, "direction": dir_txt})
    ind_imp_df = pd.DataFrame(ind_imp).sort_values("mean_f1_drop", ascending=False) if ind_imp else pd.DataFrame(columns=["feature", "mean_f1_drop", "std_f1_drop", "corr_valence", "corr_arousal", "direction"])
    ind_imp_df.to_csv(os.path.join(OUT_DIR, "section15_feature_permutation_importance.csv"), index=False)

    # Grafico 15.1 (blocos agrupados + top 12 features OU queda por quadrante por modalidade + direcao LDA)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    b_p = block_imp_df.sort_values("mean_f1_drop", ascending=True)
    axes[0].barh(b_p["group"], b_p["mean_f1_drop"], xerr=b_p["std_f1_drop"], color="#2b6cb0", alpha=0.88, capsize=3)
    for idx, (_, r) in enumerate(b_p.iterrows()):
        axes[0].text(max(0, r["mean_f1_drop"]) + r["std_f1_drop"] + 0.005, idx, f"{r['mean_f1_drop']:+.3f}", va="center", fontsize=8.5, fontweight="bold")
    axes[0].axvline(0, color="#333", lw=0.9)
    axes[0].set_xlim(right=max(b_p["mean_f1_drop"].max() + 0.06, 0.08))
    axes[0].set_xlabel("Queda media no Macro-F1 (permutacao em bloco, 30 rep.)")
    axes[0].set_title("Importancia por Bloco / Modalidade (Permutacao Agrupada)", fontsize=10, fontweight="bold")

    if len(ind_imp_df) > 0:
        top12 = ind_imp_df.head(12).iloc[::-1]
        bar_c = ["#c0392b" if "+Arousal" in d else ("#2980b9" if "-Arousal" in d else ("#27ae60" if "+Valence" in d else ("#8e44ad" if "-Valence" in d else "#e67e22"))) for d in top12["direction"]]
        axes[1].barh(top12["feature"], top12["mean_f1_drop"], xerr=top12["std_f1_drop"], color=bar_c, alpha=0.88, capsize=2)
        for idx, (_, r) in enumerate(top12.iterrows()):
            axes[1].text(max(0, r["mean_f1_drop"]) + r["std_f1_drop"] + 0.002, idx, r["direction"], va="center", fontsize=7.5)
        axes[1].axvline(0, color="#333", lw=0.9)
        axes[1].set_xlim(right=top12["mean_f1_drop"].max() + 0.04)
        axes[1].set_xlabel("Queda media no Macro-F1 (permutacao individual)")
        axes[1].set_title("Top 12 Features Engineered / Metadados + Direcao", fontsize=10, fontweight="bold")
    else:
        x_q = np.arange(len(classes))
        w_q = 0.25
        cols_b = ["#2b6cb0", "#dd6b20", "#27ae60", "#8e44ad"]
        for bi, b in enumerate(block_imp_df["group"].tolist()):
            vals_q = [block_per_class_drops[b][c] for c in classes]
            axes[1].bar(x_q + (bi - (len(rep_blocks) - 1) / 2) * w_q, vals_q, width=w_q, color=cols_b[bi % len(cols_b)], alpha=0.88, label=b)
        axes[1].axhline(0, color="#333", lw=0.9)
        axes[1].set_xticks(x_q)
        axes[1].set_xticklabels(classes, fontsize=10, fontweight="bold")
        axes[1].set_ylabel("Queda media no F1 da classe")
        axes[1].set_title("Impacto de Cada Modalidade por Quadrante Emocional", fontsize=10, fontweight="bold")
        axes[1].legend(fontsize=8.5)
    fig.suptitle("Seccao 15.1 — Importancia por Permutacao (Modelo-Agnostica, Conjunto Retido)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section15_permutation_importance.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 15.2 Explicacao local via k vizinhos mais proximos: 2 certas e 2 erradas
    Z_te_red = final_pipeline[:-1].transform(X_te_df)
    knn_est = final_pipeline.named_steps["knn"]
    y_pred_lbl = final_pipeline.predict(X_te_df)
    probs = final_pipeline.predict_proba(X_te_df)
    conf = probs.max(axis=1)
    correct_idx = np.flatnonzero(y_pred_lbl == y_te_lbl)
    wrong_idx = np.flatnonzero(y_pred_lbl != y_te_lbl)

    # Escolhe 2 corretas de classes distintas (ex: 1 Q1/Q2 + 1 Q3/Q4) e 2 erradas (confiantes/par principal)
    chosen_cases = []
    for q_pref in ("Q2", "Q3", "Q1", "Q4"):
        cands = [i for i in correct_idx if y_te_lbl[i] == q_pref]
        if cands:
            chosen_cases.append(("correta", max(cands, key=lambda i: conf[i])))
        if len(chosen_cases) == 2:
            break
    for q_pref in ("Q4", "Q3", "Q2", "Q1"):
        cands = [i for i in wrong_idx if y_te_lbl[i] == q_pref]
        if cands:
            chosen_cases.append(("incorreta", max(cands, key=lambda i: conf[i])))
        if len(chosen_cases) == 4:
            break

    meta_te = dados["meta"].iloc[dados["test_idx"]].reset_index(drop=True)
    meta_tr = dados["meta"].iloc[dados["train_idx"]].reset_index(drop=True)
    k_show = min(5, knn_est.n_neighbors)
    dists_all, nbr_idx_all = knn_est.kneighbors(Z_te_red, n_neighbors=knn_est.n_neighbors)

    expl_rows = []
    for tipo, ti in chosen_cases:
        r_song = meta_te.iloc[ti]
        vote_dist = Counter(knn_est.classes_[knn_est.y_fit_idx_[nbr_idx_all[ti]]])
        for rank in range(k_show):
            ni = int(nbr_idx_all[ti, rank])
            if ni < len(meta_tr):
                rn = meta_tr.iloc[ni]
                n_id, n_art, n_tit, n_q = rn["Audio_Song"], rn["Artist"], rn["Title"], rn["Quadrant"]
            else:
                n_id, n_art, n_tit, n_q = f"SMOTE_{ni}", "Sintetica", "Interpolacao SMOTE", str(knn_est.classes_[knn_est.y_fit_idx_[ni]])
            expl_rows.append({
                "caso": tipo, "test_song": r_song["Audio_Song"], "test_artist": r_song["Artist"], "test_title": r_song["Title"],
                "true_Q": str(y_te_lbl[ti]), "pred_Q": str(y_pred_lbl[ti]), "confianca": round(float(conf[ti]), 3),
                "votos_k_vizinhos": dict(vote_dist),
                "vizinho_rank": rank + 1, "vizinho_id": n_id, "vizinho_artist": n_art, "vizinho_title": n_tit,
                "vizinho_Q": n_q, "distancia": round(float(dists_all[ti, rank]), 4),
            })
    expl_df = pd.DataFrame(expl_rows)
    expl_df.to_csv(os.path.join(OUT_DIR, "section15_knn_explanations.csv"), index=False)

    # 15.3 Auditoria de leakage face a Seccao 3
    fnames_final = list(final_pipeline.named_steps["prep"].feature_names_out_)
    proibidas = ("Moods", "MoodsAll", "Relevance", "Themes", "Quadrant", "Valence", "Arousal", "Artist", "SampleURL")
    leak_found = [f for f in fnames_final if any(p.lower() in f.lower() for p in proibidas)]

    res15 = {
        "base_test_macro_f1": round(base_f1, 4),
        "block_importance": block_imp_df.to_dict(orient="records"),
        "reduced_axes_va_direction": axis_dir_rows,
        "top10_individual_features": ind_imp_df.head(10).to_dict(orient="records"),
        "four_cases_summary": expl_rows,
        "leakage_audit_columns_found": leak_found,
        "leakage_free": len(leak_found) == 0,
    }
    _save_json(res15, os.path.join(OUT_DIR, "section15_interpretation.json"))

    print("\n15. INTERPRETACAO DO MODELO FINAL:")
    print(" - 15.1 Importancia por bloco (permutacao agrupada):\n", block_imp_df.to_string(index=False))
    print(" - 15.1 Direcao dos eixos reduzidos (Valence/Arousal no treino):\n", axis_dir_df.to_string(index=False))
    if len(ind_imp_df):
        print(" - 15.1 Top 8 features individuais:\n", ind_imp_df.head(8)[["feature", "mean_f1_drop", "direction"]].to_string(index=False))
    print(f" - 15.2 4 explicacoes locais gravadas em outputs/section15_knn_explanations.csv")
    print(f" - 15.3 Auditoria leakage (colunas proibidas presentes): {leak_found} (livre de leakage = {len(leak_found) == 0})")
    return res15


# ==============================================================================
# TAREFA 16: DEPLOYMENT E PARIDADE 100% COM base_app (10 MUSICAS DE TESTE)
# ==============================================================================
def tarefa_16_deployment(meta_all_df):
    """
    Tarefa 16:
    Treina base_app/model.joblib atraves de base_app/student_pipeline.train(),
    passa 10 musicas do conjunto de teste pela aplicacao (contract.predict) e verifica
    paridade exata (quadrante e probabilidades identicas) com a pipeline offline de leitura.py,
    alem de testar o comportamento com campos e ficheiros em falta (16.4 e 16.5).
    """
    import contract
    import student_pipeline

    print("\n16. DEPLOYMENT (base_app) E VERIFICACAO DE PARIDADE:")
    model_path = student_pipeline.train()
    print(f" - Modelo gravado em: {model_path}")

    pred_off = pd.read_csv(os.path.join(OUT_DIR, "section14_test_predictions.csv"))
    meta_raw_str = pd.read_csv(os.path.join(ECAC_DIR, "metadata.csv"), dtype=str, keep_default_na=False, encoding="utf-8")
    meta_raw_str = meta_raw_str.drop_duplicates(subset=["Audio_Song"]).set_index("Audio_Song")

    # Escolhe 10 musicas do teste cobrindo os 4 quadrantes (incluindo pelo menos 1 sem capa se houver)
    sample_ids = []
    for q in QUADRANTS:
        sub_q = pred_off[pred_off["true_quadrant"] == q]["Audio_Song"].tolist()
        sample_ids.extend(sub_q[:3 if q in ("Q1", "Q3") else 2])
    sample_ids = sample_ids[:10]

    parity_rows = []
    all_match = True
    max_prob_diff = 0.0
    for sid in sample_ids:
        rec = meta_raw_str.loc[sid].to_dict()
        rec.pop("Quadrant", None)
        ap = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "audio"), sid, ".mp3")
        lp = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "lyrics"), rec.get("Lyric_Song", sid), ".txt")
        cp = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "album_covers"), sid, ".jpg")
        app_res = contract.predict(rec, audio_path=Path(ap) if ap else None, lyrics_path=Path(lp) if lp else None, cover_path=Path(cp) if cp else None)

        off_row = pred_off[pred_off["Audio_Song"] == sid].iloc[0]
        off_q = str(off_row["pred_quadrant"])
        app_q = str(app_res["quadrant"])
        p_diffs = [abs(float(off_row[f"prob_{q}"]) - float(app_res["probabilities"][q])) for q in QUADRANTS]
        mdiff = max(p_diffs)
        max_prob_diff = max(max_prob_diff, mdiff)
        eq = (off_q == app_q) and (mdiff < 1e-6)
        if not eq:
            all_match = False
        parity_rows.append({
            "Audio_Song": sid, "Artist": rec.get("Artist", ""), "Title": rec.get("Title", ""),
            "true_Q": str(off_row["true_quadrant"]),
            "offline_pred": off_q, "app_pred": app_q,
            "offline_conf": round(max(float(off_row[f"prob_{q}"]) for q in QUADRANTS), 4),
            "app_conf": round(max(float(app_res["probabilities"][q]) for q in QUADRANTS), 4),
            "max_prob_diff": round(mdiff, 8), "identical": eq,
        })

    par_df = pd.DataFrame(parity_rows)
    par_df.to_csv(os.path.join(OUT_DIR, "section16_parity_10_songs.csv"), index=False)

    # 16.5 Teste de robustez com campos em falta (musica nova sem catalogo e sem capa/metadados)
    sid0 = sample_ids[0]
    ap0 = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "audio"), sid0, ".mp3")
    lp0 = _encontrar_ficheiro_media(os.path.join(DATASET_DIR, "lyrics"), meta_raw_str.loc[sid0, "Lyric_Song"], ".txt")
    missing_tests = {
        "only_audio_lyrics_no_metadata": contract.predict({}, audio_path=Path(ap0), lyrics_path=Path(lp0), cover_path=None),
        "only_duration_and_year": contract.predict({"Duration": "210", "ActualYear": "2026"}, audio_path=None, lyrics_path=None, cover_path=None),
        "completely_empty_input": contract.predict({}, audio_path=None, lyrics_path=None, cover_path=None),
    }

    res16 = {
        "all_10_identical": all_match,
        "max_prob_diff": max_prob_diff,
        "parity_table": parity_rows,
        "missing_field_tests": missing_tests,
    }
    _save_json(res16, os.path.join(OUT_DIR, "section16_deployment.json"))
    print(par_df[["Audio_Song", "true_Q", "offline_pred", "app_pred", "offline_conf", "app_conf", "max_prob_diff", "identical"]].to_string(index=False))
    print(f" - Paridade exata nas 10 musicas de teste: {all_match} (max |diff prob| = {max_prob_diff:.2e})")
    return res16


# ==============================================================================
# EXECUCAO PRINCIPAL DE TODAS AS TAREFAS (1 A 16)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Projeto ECAC 2026/2027 — MER (Seccoes 1 a 16)")
    parser.add_argument("--desde", type=int, default=1, help="Tarefa inicial (1..16)")
    parser.add_argument("--ate", type=int, default=16, help="Tarefa final (1..16)")
    args = parser.parse_args()

    meta_train, meta_test, meta_all = tarefa_1_separar_teste()
    dup_info, train_clean, test_clean = None, None, None
    res10, res12, res14, final_pipe, dados14 = None, None, None, None, None

    if args.desde <= 2 <= args.ate:
        tarefa_2_1_dicionario_e_leakage_a_priori()
        tarefa_2_2_verificar_fontes(metadata_df=meta_all)
    if args.desde <= 3 <= args.ate:
        tarefa_3_1_descrever_colunas(meta_train)
        tarefa_3_2_colunas_vazias_e_constantes(meta_train)
        tarefa_3_3_fuga_do_alvo(meta_train)
        tarefa_3_5_analise_artistas(meta_all, meta_test)
    if args.desde <= 4 <= args.ate:
        dup_info = tarefa_4_1_identificar_duplicados(meta_all, meta_test)
        tarefa_4_2_imputar_valores(meta_train)
        _, erros_tr = tarefa_4_3_detetar_e_corrigir_erros(meta_train.drop_duplicates())
        _, erros_te = tarefa_4_3_detetar_e_corrigir_erros(meta_test.drop_duplicates())
        pd.DataFrame([{"regra": k, "treino": erros_tr[k], "teste": erros_te[k], "total": erros_tr[k] + erros_te[k]} for k in erros_tr]).to_csv(
            os.path.join(OUT_DIR, "section04_error_rules.csv"), index=False
        )
        print("\n4.3 Regras de erro deterministicas (treino/teste):", erros_tr)
        tarefa_4_4_detetar_outliers(meta_train)
        tarefa_4_5_inspecionar_media(metadata_df=meta_all, test_songs_df=meta_test)
        train_clean, test_clean = tarefa_4_6_limpar_dataset_completo(meta_train, meta_test, dup_info=dup_info)
    if args.desde <= 5 <= args.ate:
        tarefa_5_distribuicao_classes(meta_all, train_clean=train_clean, test_clean=test_clean)
    if args.desde <= 6 <= args.ate:
        tarefa_6_avaliar_limpeza_truth(meta_all=meta_all, meta_train=meta_train)
    if args.desde <= 7 <= args.ate:
        tarefa_7_classificador_knn_baseline(meta_train)
    if args.desde <= 8 <= args.ate:
        tarefa_8_protocolo_validacao_experiencia(meta_train)
    if args.desde <= 9 <= args.ate:
        tarefa_9_efeito_preprocessamento(meta_train)
    if args.desde <= 10 <= args.ate:
        res10 = tarefa_10_representacoes(meta_train, meta_test, meta_all)
    if args.desde <= 11 <= args.ate:
        tarefa_11_selecao_transformacao(meta_all, resultado_10=res10)
    if args.desde <= 12 <= args.ate:
        res12 = tarefa_12_representacao_vs_tratamento(meta_all, resultado_10=res10)
    if args.desde <= 13 <= args.ate:
        tarefa_13_balanceamento(meta_all, resultado_10=res10, resultado_12=res12)
    if args.desde <= 14 <= args.ate:
        res14, final_pipe, dados14 = tarefa_14_modelo_final_e_teste(meta_all)
    if args.desde <= 15 <= args.ate:
        tarefa_15_interpretacao(meta_all, final_pipeline=final_pipe, dados=dados14)
    if args.desde <= 16 <= args.ate:
        tarefa_16_deployment(meta_all)


if __name__ == "__main__":
    main()
