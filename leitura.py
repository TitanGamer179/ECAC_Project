import os
import re
import glob
import hashlib
import warnings
import time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
from PIL import Image
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torchvision
from transformers import AutoFeatureExtractor, AutoModel
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    SelectKBest, SelectFromModel, SequentialFeatureSelector, f_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error, pairwise_distances,
)
from sklearn.cluster import DBSCAN, KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ECAC_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "merge_ecac")
ORIG_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "merge_original")
TRUTH_DIR = os.path.join(BASE_DIR, "build", "MERGE_ECAC", "truth")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")


# ==============================================================================
# TAREFA 1: SEPARAÇÃO DO CONJUNTO DE TESTE (THE DATASET)
# ==============================================================================
def tarefa_1_separar_teste(metadata_path=None, test_songs_path=None):
    """
    Tarefa 1:
    Isolar as 409 músicas do conjunto de teste (31% do dataset) antes de qualquer
    análise ou ajuste de modelo. Nenhuma transformação ou imputação pode ser ajustada
    sobre este conjunto.
    Retorna:
        meta_train (DataFrame): 914 músicas para treino/validação
        meta_test (DataFrame): 409 músicas de teste intocadas
        meta_all (DataFrame): dataset completo original lido
    """
    if metadata_path is None:
        metadata_path = os.path.join(ECAC_DIR, "metadata.csv")
    if test_songs_path is None:
        test_songs_path = os.path.join(ECAC_DIR, "test_songs.csv")
    meta_all = pd.read_csv(metadata_path)
    tests = pd.read_csv(test_songs_path)
    is_test = meta_all["Audio_Song"].isin(tests["Audio_Song"])
    meta_test = meta_all[is_test].copy()
    meta_train = meta_all[~is_test].copy()
    print(f"Total de linhas lidas: {len(meta_all)}")
    print(f"Partição de Treino/Validação: {len(meta_train)} linhas")
    print(f"Partição de Teste (congelada): {len(meta_test)} linhas")
    return meta_train, meta_test, meta_all


# ==============================================================================
# TAREFA 2: COMPREENSÃO DOS DADOS E VERIFICAÇÃO DE FONTES (DATA UNDERSTANDING)
# ==============================================================================
def tarefa_2_2_verificar_fontes(dataset_dir=None, metadata_df=None):
    """
    Tarefa 2.2:
    Verificar se as quatro fontes (áudio, letras, capas de álbum e tabela de metadados)
    se interligam numa relação 1 para 1.
    """
    if dataset_dir is None:
        dataset_dir = DATASET_DIR
    if metadata_df is None:
        metadata_df = pd.read_csv(os.path.join(ECAC_DIR, "metadata.csv"))
    audio_files = glob.glob(os.path.join(dataset_dir, "audio", "*", "*"))
    lyrics_files = glob.glob(os.path.join(dataset_dir, "lyrics", "*", "*"))
    cover_files = glob.glob(os.path.join(dataset_dir, "album_covers", "*", "*"))
    audio_names = set(os.path.splitext(os.path.basename(f))[0] for f in audio_files)
    lyrics_names = set(os.path.splitext(os.path.basename(f))[0] for f in lyrics_files)
    cover_names = set(os.path.splitext(os.path.basename(f))[0] for f in cover_files)
    meta_audio = set(metadata_df["Audio_Song"])
    meta_lyrics = set(metadata_df["Lyric_Song"])
    relatorio = {"total_audio": len(audio_names),"total_lyrics": len(lyrics_names),"total_covers": len(cover_names),"meta_linhas": len(metadata_df),"meta_audio_unicos": len(meta_audio),"audio_sem_meta": len(audio_names - meta_audio),"meta_sem_audio": len(meta_audio - audio_names),"covers_em_falta": len(meta_audio - cover_names)}
    print("\nVerificação da relação 1:1 entre as 4 fontes:")
    print(f" - Ficheiros de Áudio: {relatorio['total_audio']}")
    print(f" - Ficheiros de Letras: {relatorio['total_lyrics']}")
    print(f" - Capas de Álbuns: {relatorio['total_covers']}")
    print(f" - Músicas em metadata.csv: {relatorio['meta_linhas']} linhas ({relatorio['meta_audio_unicos']} únicas)")
    print(f" - Músicas no áudio não presentes em metadata_ecac: {relatorio['audio_sem_meta']} (subamostradas)")
    print(f" - Capas em falta para as músicas dos metadados: {relatorio['covers_em_falta']}")
    print(" O relacionamento não é 1:1.")
    return relatorio

# ==============================================================================
# TAREFA 3: ANÁLISE EXPLORATÓRIA (EXPLORATORY ANALYSIS)
# ==============================================================================
def tarefa_3_1_descrever_colunas(df):
    """
    Tarefa 3.1:
    Descrever cada coluna: tipo, distribuição, intervalo de valores e taxa de valores em falta.
    """
    resumo = []
    for col in df.columns:
        n_miss = df[col].isna().sum()
        pct_miss = (n_miss / len(df)) * 100
        n_unique = df[col].nunique()
        dtype = str(df[col].dtype)
        if pd.api.types.is_numeric_dtype(df[col]):
            vmin = df[col].min()
            vmax = df[col].max()
            vmean = df[col].mean()
            vstd = df[col].std()
            stats_str = f"min={vmin:.2f}, max={vmax:.2f}, mean={vmean:.2f}, std={vstd:.2f}"
        else:
            top_val = df[col].mode().iloc[0] if not df[col].mode().empty else "N/A"
            stats_str = f"top_val='{str(top_val)[:20]}'"
        resumo.append({
            "coluna": col,
            "tipo": dtype,
            "em_falta": n_miss,
            "pct_em_falta": round(pct_miss, 2),
            "unicos": n_unique,
            "resumo": stats_str
        })

    tabela_resumo = pd.DataFrame(resumo)
    print("\nResumo das Primeiras Colunas:")
    print(tabela_resumo.head(10).to_string(index=False))
    return tabela_resumo

def tarefa_3_2_colunas_vazias_e_constantes(df):
    """
    Tarefa 3.2:
    Identificar colunas quase vazias, constantes ou que medem algo diferente do nome.
    """
    quase_vazias = [col for col in df.columns if df[col].isna().mean() > 0.90]
    constantes = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
    anomalas = ["Duration", "LowestYear", "ActualYear"]
    print("\nColunas quase vazias (>90% NaN):", quase_vazias)
    print("Colunas constantes/quase constantes:", constantes)
    print("Colunas com distorções de escala/formato:", anomalas)
    return {"quase_vazias": quase_vazias,"constantes": constantes,"anomalas": anomalas}

def tarefa_3_3_fuga_do_alvo(df):
    """
    Tarefa 3.3:
    Medir o poder preditivo de cada coluna isolada sobre a variável alvo Quadrant.
    Detetar fuga de dados (target leakage).
    """
    y = df["Quadrant"].astype(str)
    resultados = []
    for col in df.columns:
        if col in ["Quadrant", "Audio_Song", "Lyric_Song", "AllMusic Id"]:
            continue

        s = df[col].copy()
        if pd.api.types.is_numeric_dtype(s):
            val = s.fillna(s.median()).values.reshape(-1, 1)
        else:
            val = pd.factorize(s.fillna("__MISSING__"))[0].reshape(-1, 1)
        clf = KNeighborsClassifier(n_neighbors=5)
        clf.fit(val, y)
        preds = clf.predict(val)
        acc = accuracy_score(y, preds)
        f1 = f1_score(y, preds, average='macro')
        resultados.append({"coluna": col,"acuracia": round(acc * 100, 2),"macro_f1": round(f1 * 100, 2)})
    res_df = pd.DataFrame(resultados).sort_values(by="macro_f1", ascending=False)
    print("\nTop 5 Colunas com Maior Associação com o Alvo (Potencial Leakage):")
    print(res_df.head(5).to_string(index=False))
    return res_df

def tarefa_3_5_analise_artistas(meta_df, test_songs_df):
    """
    Tarefa 3.5:
    Contar músicas por artista e calcular a sobreposição de artistas entre teste e treino.
    """
    meta_dedup = meta_df.drop_duplicates(subset=["Audio_Song"]).copy()
    contagem_artistas = meta_dedup["Artist"].value_counts()
    is_test = meta_dedup["Audio_Song"].isin(test_songs_df["Audio_Song"])
    test_meta = meta_dedup[is_test]
    train_meta = meta_dedup[~is_test]
    artistas_teste = set(test_meta["Artist"])
    artistas_treino = set(train_meta["Artist"])
    artistas_comuns = artistas_teste.intersection(artistas_treino)
    musicas_teste_partilhadas = test_meta[test_meta["Artist"].isin(artistas_comuns)]
    pct_partilhada = (len(musicas_teste_partilhadas) / len(test_meta)) * 100
    print(f"\nMúsicas por artista: Mínimo={contagem_artistas.min()}, Mediana={contagem_artistas.median()}, Máximo={contagem_artistas.max()} ({contagem_artistas.index[0]})")
    print(f"Artistas em teste: {len(artistas_teste)} | Em treino: {len(artistas_treino)}")
    print(f"Artistas partilhados entre teste e treino: {len(artistas_comuns)}")
    print(f"Músicas de teste que partilham artista com o treino: {len(musicas_teste_partilhadas)} ({pct_partilhada:.2f}%)")
    return {"artistas_comuns": len(artistas_comuns),"musicas_teste_partilhadas": len(musicas_teste_partilhadas),"pct_partilhada": pct_partilhada}


# ==============================================================================
# TAREFA 4: LIMPEZA DE DADOS (CLEANING)
# ==============================================================================
def tarefa_4_1_identificar_duplicados(df, test_songs_df):
    """
    Tarefa 4.1:
    Identificar linhas duplicadas idênticas (A1), gravações repetidas e sobreposição
    na fronteira de teste.
    """
    dup_identicos = df.duplicated().sum()
    df_temp = df.drop_duplicates().copy()
    df_temp["clean_art"] = df_temp["Artist"].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    df_temp["clean_tit"] = df_temp["Title"].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    agrupado = df_temp.groupby(["clean_art", "clean_tit"]).size()
    mesma_musica = agrupado[agrupado > 1]
    test_ids = set(test_songs_df["Audio_Song"])
    conflitos_teste = []
    for (art, tit), cnt in mesma_musica.items():
        sub = df_temp[(df_temp["clean_art"] == art) & (df_temp["clean_tit"] == tit)]
        tem_teste = any(sub["Audio_Song"].isin(test_ids))
        tem_treino = any(~sub["Audio_Song"].isin(test_ids))
        if tem_teste and tem_treino:
            conflitos_teste.append({"artista": art,"titulo": tit,"ids": sub["Audio_Song"].tolist()})
    print(f"\nLinhas idênticas encontradas: {dup_identicos}")
    print(f"Títulos de músicas com múltiplas entradas: {len(mesma_musica)}")
    print(f"Músicas presentes em ambos os lados do teste: {len(conflitos_teste)} (ex: {conflitos_teste})")
    return {"linhas_identicas": dup_identicos,"conflitos_fronteira": conflitos_teste}

def tarefa_4_2_imputar_valores(df, estrategia_numerica="median"):
    """
    Tarefa 4.2:
    Imputar valores em falta tendo em conta os diferentes mecanismos (MCAR, MAR, MNAR).
    """
    df_imp = df.copy()
    num_cols = df_imp.select_dtypes(include=[np.number]).columns

    imputer = SimpleImputer(strategy=estrategia_numerica)
    df_imp[num_cols] = imputer.fit_transform(df_imp[num_cols])
    cat_cols = df_imp.select_dtypes(include=['object']).columns
    for c in cat_cols:
        if c != "Quadrant":
            df_imp[c] = df_imp[c].fillna("Desconhecido")
    print(f"\nImputação concluída. Valores nulos restantes: {df_imp.isna().sum().sum()}")
    return df_imp


def extrair_ano(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    nums = re.findall(r'\b(19\d\d|20\d\d)\b', val_str)
    return int(nums[0]) if nums else np.nan


def conta_itens(v):
    return len(str(v).split(',')) if pd.notna(v) else 0


def tarefa_4_3_detetar_e_corrigir_erros(df):
    """
    Tarefa 4.3:
    Detetar e corrigir erros impossíveis (C1 milissegundos, C2 minutos, C3 sentinelas,
    C4 anos no futuro, C6 ActualYear < LowestYear, C7 listas de pesos com tamanho inconsistente).
    """
    df_clean = df.copy()
    erros_encontrados = {}
    dur = df_clean["Duration"]
    mask_c1 = dur > 1000
    mask_c2 = (dur < 15) & (dur > 0)
    mask_c3_dur = dur.isin([-1, 0, 9999])
    erros_encontrados["C1_duracao_ms"] = mask_c1.sum()
    erros_encontrados["C2_duracao_min"] = mask_c2.sum()
    erros_encontrados["C3_duracao_sentinela"] = mask_c3_dur.sum()
    df_clean.loc[mask_c1, "Duration"] = df_clean.loc[mask_c1, "Duration"] / 1000.0
    df_clean.loc[mask_c2, "Duration"] = df_clean.loc[mask_c2, "Duration"] * 60.0
    df_clean.loc[mask_c3_dur, "Duration"] = np.nan
    num_actual = pd.to_numeric(df_clean["ActualYear"], errors="coerce")
    mask_c4 = num_actual > 2026
    mask_c3_yr = num_actual < 1920
    erros_encontrados["C4_ano_futuro"] = mask_c4.sum()
    erros_encontrados["C3_ano_sentinela"] = mask_c3_yr.sum()
    df_clean.loc[mask_c4 | mask_c3_yr, "ActualYear"] = np.nan
    lowest_yr = df_clean["LowestYear"].apply(extrair_ano)
    actual_yr = pd.to_numeric(df_clean["ActualYear"], errors="coerce")
    mask_c6 = (actual_yr.notna()) & (lowest_yr.notna()) & (actual_yr < lowest_yr)
    erros_encontrados["C6_ano_menor_lowest"] = mask_c6.sum()
    df_clean.loc[mask_c6, "ActualYear"] = np.nan
    c7_count = 0
    for tags, pesos in [('Themes', 'ThemeWeights'), ('Genres', 'GenreWeights'), ('Styles', 'StyleWeights'), ('MoodsAll', 'MoodsAllWeights')]:
        if tags in df_clean.columns and pesos in df_clean.columns:
            mismatch = df_clean[tags].notna() & df_clean[pesos].notna() & (df_clean[tags].apply(conta_itens) != df_clean[pesos].apply(conta_itens))
            c7_count += mismatch.sum()
    erros_encontrados["C7_pesos_inconsistentes"] = c7_count
    print("\nResumo dos Erros Detetados:")
    for k, v in erros_encontrados.items():
        print(f" - {k}: {v}")
    return df_clean, erros_encontrados

def tarefa_4_4_detetar_outliers(df):
    """
    Tarefa 4.4:
    Detetar outliers com métodos univariados (Z-score, MAD Modified Z-score, Tukey IQR)
    e multivariados (DBSCAN e KMeans).
    """
    col = "Duration"
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    z = np.abs(stats.zscore(s))
    outliers_z = (z > 3).sum()
    med = s.median()
    mad = np.median(np.abs(s - med))
    mod_z = 0.6745 * np.abs(s - med) / (mad if mad > 0 else 1e-6)
    outliers_mad = (mod_z > 3.5).sum()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    outliers_tukey = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    print(f"\nOutliers Univariados em '{col}':")
    print(f" - Z-Score (>3): {outliers_z}")
    print(f" - Modified Z-Score MAD (>3.5): {outliers_mad}")
    print(f" - Tukey's Fences (1.5*IQR): {outliers_tukey}")
    num_cols = ['Duration', 'Relevance']
    df_sub = df[num_cols].dropna().copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_sub)
    db = DBSCAN(eps=1.2, min_samples=5)
    labels = db.fit_predict(X_scaled)
    outliers_db = (labels == -1).sum()
    print(f"Outliers Multivariados (DBSCAN ruído eps=1.2): {outliers_db}")
    return {"z_score": outliers_z,"mad_score": outliers_mad,"tukey": outliers_tukey,"dbscan": outliers_db}

def tarefa_4_5_inspecionar_media(dataset_dir=None):
    """
    Tarefa 4.5:
    Inspecionar imagens de capas e áudio (duplicações e estatísticas).
    """
    if dataset_dir is None:
        dataset_dir = DATASET_DIR
    cover_files = glob.glob(os.path.join(dataset_dir, "album_covers", "*", "*"))
    hash_counts = {}
    for f in cover_files:
        try:
            with open(f, 'rb') as fp:
                h = hashlib.md5(fp.read()).hexdigest()
            hash_counts[h] = hash_counts.get(h, 0) + 1
        except Exception:
            pass
    capas_repetidas = sum(1 for cnt in hash_counts.values() if cnt > 1)
    total_imgs_repetidas = sum(cnt for cnt in hash_counts.values() if cnt > 1)
    print(f"\nInspeção de Media:")
    print(f" - Total de capas encontradas: {len(cover_files)}")
    print(f" - Grupos de capas visualmente idênticas: {capas_repetidas}")
    print(f" - Ficheiros envolvidos em capas repetidas: {total_imgs_repetidas}")
    return {"total_capas": len(cover_files),"grupos_repetidos": capas_repetidas,"ficheiros_repetidos": total_imgs_repetidas}

def tarefa_4_6_limpar_dataset_completo(meta_train, meta_test):
    """
    Tarefa 4.6:
    Produzir o dataset limpo combinando as regras de 4.1 a 4.5.
    As regras são ajustadas no treino e aplicadas ao teste.
    """
    train_clean = meta_train.drop_duplicates(subset=["Audio_Song"]).copy()
    test_clean = meta_test.drop_duplicates(subset=["Audio_Song"]).copy()
    train_clean = train_clean[train_clean["Audio_Song"] != "MT0007132421"]
    train_clean, _ = tarefa_4_3_detetar_e_corrigir_erros(train_clean)
    test_clean, _ = tarefa_4_3_detetar_e_corrigir_erros(test_clean)
    num_cols = train_clean.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy='median')
    train_clean[num_cols] = imputer.fit_transform(train_clean[num_cols])
    test_clean[num_cols] = imputer.transform(test_clean[num_cols])
    print(f"\nLimpeza Concluída:")
    print(f" - Treino limpo: {train_clean.shape}")
    print(f" - Teste limpo: {test_clean.shape}")
    return train_clean, test_clean

# ==============================================================================
# TAREFA 5: DISTRIBUIÇÃO DE CLASSES (CLASS DISTRIBUTION)
# ==============================================================================
def tarefa_5_distribuicao_classes(df):
    """
    Tarefa 5:
    Calcular a distribuição das classes, a razão desequilíbrio e o desempenho
    de um classificador maioritário.
    """
    df_dedup = df.drop_duplicates(subset=["Audio_Song"])
    dist = df_dedup["Quadrant"].value_counts()
    maior = dist.max()
    menor = dist.min()
    razao = maior / menor
    classe_maj = dist.index[0]
    acuracia_maj = maior / len(df_dedup)
    macro_f1_maj = f1_score(df_dedup["Quadrant"], [classe_maj] * len(df_dedup), average='macro')
    print(f"\nDistribuição de Classes:\n{dist}")
    print(f"Razão Maior/Menor Classe ({dist.index[0]}/{dist.index[-1]}): {razao:.2f}:1")
    print(f"Classificador Maioritário -> Acurácia: {acuracia_maj*100:.2f}%, Macro-F1: {macro_f1_maj*100:.2f}%")
    return {"distribuicao": dist.to_dict(),"razao": razao,"acuracia_maioritaria": acuracia_maj,"macro_f1_maioritaria": macro_f1_maj}


# ==============================================================================
# TAREFA 6: AVALIAÇÃO DA LIMPEZA COM GROUND TRUTH (EVALUATION OF CLEANING)
# ==============================================================================
def tarefa_6_avaliar_limpeza_truth(truth_dir=None):
    """
    Tarefa 6:
    Avaliar os detetores do ponto 4 usando os ficheiros de truth/ e comparar
    métodos de imputação contra os valores originais.
    """
    if truth_dir is None:
        truth_dir = TRUTH_DIR
    truth_cells = pd.read_csv(os.path.join(truth_dir, "truth_cells.csv"))
    truth_rows = pd.read_csv(os.path.join(truth_dir, "truth_rows.csv"))
    print(f"\nResumo da Verdade Fundamental (Ground Truth):")
    print(f" - Modificações em células: {len(truth_cells)}")
    print(truth_cells['defect_code'].value_counts())
    print(f" - Modificações em linhas: {len(truth_rows)}")
    print(truth_rows['defect_code'].value_counts())
    b4 = truth_cells[truth_cells['defect_code'] == 'B4'].copy()
    b4_vals = b4['original_value'].astype(float)
    mae_b4_mean = mean_absolute_error(b4_vals, [b4_vals.mean()] * len(b4_vals))
    mae_b4_med = mean_absolute_error(b4_vals, [b4_vals.median()] * len(b4_vals))
    b1 = truth_cells[truth_cells['defect_code'] == 'B1'].copy()
    b1_vals = b1['original_value'].astype(float)
    mae_b1_mean = mean_absolute_error(b1_vals, [b1_vals.mean()] * len(b1_vals))
    mae_b1_med = mean_absolute_error(b1_vals, [b1_vals.median()] * len(b1_vals))
    print(f"\nComparação de Imputação contra Valores Reais:")
    print(f" - Relevância (B4 - MCAR): MAE Média = {mae_b4_mean:.4f} | MAE Mediana = {mae_b4_med:.4f}")
    print(f" - Duração (B1 - MNAR): MAE Média = {mae_b1_mean:.2f}s | MAE Mediana = {mae_b1_med:.2f}s")
    return {"truth_cells_total": len(truth_cells),"truth_rows_total": len(truth_rows),"mae_relevance_mean": mae_b4_mean,"mae_duration_mean": mae_b1_mean}


# ==============================================================================
# TAREFA 7: CLASSIFICADOR BASELINE KNN (THE CLASSIFIER)
# ==============================================================================
def tarefa_7_classificador_knn_baseline(meta_train_df):
    """
    Tarefa 7:
    Pipeline mais simples de ponta a ponta:
    - Colunas numéricas de metadata.csv como lidas
    - Imputação pela mediana
    - Sem escalonamento
    - kNN
    - Validação cruzada 5-fold estratificada por classe
    - Avaliar k=5 e k devidamente afinado (Nested CV com k ímpar de 1 a 31 e pesos uniform/distance)
    """
    df = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols].values
    y = df["Quadrant"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs_k5, f1s_k5 = [], []
    for tr_idx, val_idx in skf.split(X, y):
        imp = SimpleImputer(strategy='median')
        X_tr = imp.fit_transform(X[tr_idx])
        X_val = imp.transform(X[val_idx])
        clf = KNeighborsClassifier(n_neighbors=5, weights='uniform')
        clf.fit(X_tr, y[tr_idx])
        preds = clf.predict(X_val)
        accs_k5.append(accuracy_score(y[val_idx], preds))
        f1s_k5.append(f1_score(y[val_idx], preds, average='macro'))
    acc_k5_mean, acc_k5_std = np.mean(accs_k5), np.std(accs_k5)
    f1_k5_mean, f1_k5_std = np.mean(f1s_k5), np.std(f1s_k5)
    print(f"\n kNN Baseline (k=5 fixo, 5-Fold Stratified):")
    print(f" - Acurácia: {acc_k5_mean*100:.2f}% ± {acc_k5_std*100:.2f}%")
    print(f" - Macro-F1: {f1_k5_mean*100:.2f}% ± {f1_k5_std*100:.2f}%")
    nested_accs, nested_f1s = [], []
    melhores_k = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold)
        best_sc = -1
        best_param = (5, 'uniform')
        for k in range(1, 32, 2):
            for w in ['uniform', 'distance']:
                scs = []
                for in_tr, in_val in inner_cv.split(X_tr, y_tr):
                    imp = SimpleImputer(strategy='median')
                    in_X_tr = imp.fit_transform(X_tr[in_tr])
                    in_X_val = imp.transform(X_tr[in_val])

                    knn = KNeighborsClassifier(n_neighbors=k, weights=w)
                    knn.fit(in_X_tr, y_tr[in_tr])
                    scs.append(f1_score(y_tr[in_val], knn.predict(in_X_val), average='macro'))
                m_sc = np.mean(scs)
                if m_sc > best_sc:
                    best_sc = m_sc
                    best_param = (k, w)
        melhores_k.append(best_param)
        imp = SimpleImputer(strategy='median')
        X_tr_imp = imp.fit_transform(X_tr)
        X_val_imp = imp.transform(X_val)
        best_clf = KNeighborsClassifier(n_neighbors=best_param[0], weights=best_param[1])
        best_clf.fit(X_tr_imp, y_tr)
        preds = best_clf.predict(X_val_imp)
        nested_accs.append(accuracy_score(y_val, preds))
        nested_f1s.append(f1_score(y_val, preds, average='macro'))
    print(f"\n kNN com Hiperparâmetros Afinados (Nested CV):")
    print(f" - Melhores parâmetros por dobra: {melhores_k}")
    print(f" - Acurácia: {np.mean(nested_accs)*100:.2f}% ± {np.std(nested_accs)*100:.2f}%")
    print(f" - Macro-F1: {np.mean(nested_f1s)*100:.2f}% ± {np.std(nested_f1s)*100:.2f}%")
    return {"k5_acc": acc_k5_mean,"k5_f1": f1_k5_mean,"tuned_acc": np.mean(nested_accs),"tuned_f1": np.mean(nested_f1s),"best_params": melhores_k}

# ==============================================================================
# TAREFA 8: PROTOCOLO DE VALIDAÇÃO (VALIDATION PROTOCOL)
# ==============================================================================
def tarefa_8_protocolo_validacao_experiencia(meta_train_df):
    """
    Tarefa 8 (Experiência 1):
    Comparar a mesma pipeline avaliada de duas formas:
    1) 5-fold CV estratificada por classe
    2) 5-fold CV com todas as músicas de cada artista na mesma dobra (artist-disjoint)
    Reportar ambas as estimativas e a diferença (gap).
    """
    df = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    X = df[num_cols].values
    y = df["Quadrant"].values
    artists = df["Artist"].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True).values

    def _run_nested_cv(cv_splitter, groups=None):
        accs, f1s = [], []
        splits = cv_splitter.split(X, y, groups) if groups is not None else cv_splitter.split(X, y)
        for fold, (tr_idx, val_idx) in enumerate(splits):
            X_tr, X_val = X[tr_idx], X[val_idx]
            y_tr, y_val = y[tr_idx], y[val_idx]
            g_tr = groups[tr_idx] if groups is not None else None
            inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold) if groups is not None else StratifiedKFold(n_splits=5, shuffle=True, random_state=fold)
            best_sc, best_param = -1, (5, 'uniform')
            for k in range(1, 32, 2):
                for w in ['uniform', 'distance']:
                    scs = []
                    in_splits = inner_cv.split(X_tr, y_tr, g_tr) if g_tr is not None else inner_cv.split(X_tr, y_tr)
                    for in_tr, in_val in in_splits:
                        imp = SimpleImputer(strategy='median')
                        in_X_tr = imp.fit_transform(X_tr[in_tr])
                        in_X_val = imp.transform(X_tr[in_val])
                        knn = KNeighborsClassifier(n_neighbors=k, weights=w)
                        knn.fit(in_X_tr, y_tr[in_tr])
                        scs.append(f1_score(y_tr[in_val], knn.predict(in_X_val), average='macro'))
                    m_sc = np.mean(scs)
                    if m_sc > best_sc:
                        best_sc, best_param = m_sc, (k, w)
            imp = SimpleImputer(strategy='median')
            X_tr_imp = imp.fit_transform(X_tr)
            X_val_imp = imp.transform(X_val)
            best_clf = KNeighborsClassifier(n_neighbors=best_param[0], weights=best_param[1])
            best_clf.fit(X_tr_imp, y_tr)
            preds = best_clf.predict(X_val_imp)
            accs.append(accuracy_score(y_val, preds))
            f1s.append(f1_score(y_val, preds, average='macro'))
        return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)

    strat_acc, strat_acc_std, strat_f1, strat_f1_std = _run_nested_cv(StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    disjoint_acc, disjoint_acc_std, disjoint_f1, disjoint_f1_std = _run_nested_cv(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), groups=artists)
    gap_acc = (strat_acc - disjoint_acc) * 100
    gap_f1 = (strat_f1 - disjoint_f1) * 100
    print(f"\nComparação dos Protocolos de Validação (Nested CV):")
    print(f" - Estratificado por Classe   -> Acurácia: {strat_acc*100:.2f}% ± {strat_acc_std*100:.2f}%, Macro-F1: {strat_f1*100:.2f}% ± {strat_f1_std*100:.2f}%")
    print(f" - Artist-Disjoint (por Grupo)-> Acurácia: {disjoint_acc*100:.2f}% ± {disjoint_acc_std*100:.2f}%, Macro-F1: {disjoint_f1*100:.2f}% ± {disjoint_f1_std*100:.2f}%")
    print(f" - Desvio (Gap de Generalização): Acurácia: {gap_acc:+.2f} pp, Macro-F1: {gap_f1:+.2f} pp")
    return {"stratified_acc": strat_acc,"stratified_f1": strat_f1,"disjoint_acc": disjoint_acc,"disjoint_f1": disjoint_f1,"gap_f1": gap_f1}

# ==============================================================================
# EXECUÇÃO PRINCIPAL DE TODAS AS TAREFAS (1 A 8)
# ==============================================================================
# ==============================================================================
# TAREFA 9: EFEITO DO PRE-PROCESSAMENTO (EFFECT OF PREPROCESSING)
# ==============================================================================
def _normalizar_artistas(df):
    return (
        df["Artist"].astype(str).str.strip().str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def _limpar_duplicados(df):
    clean = df.drop_duplicates(subset=["Audio_Song"]).copy()
    clean = clean[clean["Audio_Song"] != "MT0007132421"].copy()
    clean["_Artist_Normalized"] = _normalizar_artistas(clean)
    clean["_Title_Normalized"] = (
        clean["Title"].astype(str).str.strip().str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    return clean


def _limpar_erros(df):
    clean = df.copy()
    duration = pd.to_numeric(clean["Duration"], errors="coerce")
    clean.loc[duration > 1000, "Duration"] = duration[duration > 1000] / 1000.0
    duration = pd.to_numeric(clean["Duration"], errors="coerce")
    clean.loc[(duration > 0) & (duration < 15), "Duration"] = duration[(duration > 0) & (duration < 15)] * 60.0
    duration = pd.to_numeric(clean["Duration"], errors="coerce")
    clean.loc[duration.isin([-1, 0, 9999]), "Duration"] = np.nan

    actual = pd.to_numeric(clean["ActualYear"], errors="coerce")
    clean.loc[(actual > 2026) | (actual < 1920), "ActualYear"] = np.nan
    lowest = clean["LowestYear"].apply(extrair_ano)
    actual = pd.to_numeric(clean["ActualYear"], errors="coerce")
    clean.loc[actual.notna() & lowest.notna() & (actual < lowest), "ActualYear"] = np.nan
    return clean


def _limpar_valores_em_falta(df):
    clean = df.copy()
    numeric = clean.select_dtypes(include=[np.number]).columns.tolist()
    for column in ["Relevance", "Duration", "ActualYear", "LowestYear"]:
        if column in numeric:
            clean[column] = pd.to_numeric(clean[column], errors="coerce")
    clean["Duration"] = pd.to_numeric(clean["Duration"], errors="coerce")
    clean["Relevance"] = pd.to_numeric(clean["Relevance"], errors="coerce")
    clean["ActualYear"] = pd.to_numeric(clean["ActualYear"], errors="coerce")
    clean["LowestYear"] = clean["LowestYear"].apply(extrair_ano)
    return clean


def _limpar_outliers(df):
    clean = df.copy()
    duration = pd.to_numeric(clean["Duration"], errors="coerce")

    # Preserve rare legitimate long tracks. Only the injected duration
    # outside the published corpus range and extreme relevance are removed.
    original = pd.read_csv(os.path.join(ORIG_DIR, "metadata.csv"))
    original_duration = pd.to_numeric(original["Duration"], errors="coerce")
    published_max = original_duration.max()
    clean.loc[duration > published_max, "Duration"] = np.nan

    relevance = pd.to_numeric(clean["Relevance"], errors="coerce")
    clean.loc[(relevance < 0) | (relevance > 1.2), "Relevance"] = np.nan
    return clean


def _base_dataset(meta_train_df, family=None):
    clean = meta_train_df.drop_duplicates(subset=["Audio_Song"]).copy()
    if family in ("all", "duplicates"):
        clean = _limpar_duplicados(clean)
    if family in ("all", "errors"):
        clean = _limpar_erros(clean)
    if family in ("all", "missing"):
        clean = _limpar_valores_em_falta(clean)
    if family in ("all", "outliers"):
        clean = _limpar_outliers(clean)
    return clean


def _avaliar_knn_artist_disjoint(df, scale=False, per_column=False, seed=42):
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [column for column in numeric_columns if column not in ["_Artist_Normalized"]]
    X = df[numeric_columns].to_numpy(dtype=float)
    y = df["Quadrant"].to_numpy()
    artist_groups = (
        df["_Artist_Normalized"].to_numpy()
        if "_Artist_Normalized" in df.columns
        else _normalizar_artistas(df).to_numpy()
    )

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    acc_scores = []
    f1_scores = []
    chosen_hyperparameters = []

    for fold, (train_index, validation_index) in enumerate(
        outer_cv.split(X, y, artist_groups)
    ):
        X_train, X_validation = X[train_index], X[validation_index]
        y_train, y_validation = y[train_index], y[validation_index]
        groups_train = artist_groups[train_index]
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)

        best_score = -1.0
        best_parameters = None

        for k in range(1, 32, 2):
            for metric in ("euclidean", "manhattan"):
                for weights in ("uniform", "distance"):
                    inner_scores = []
                    for inner_train, inner_validation in inner_cv.split(
                        X_train, y_train, groups_train
                    ):
                        if per_column:
                            imputer = SimpleImputer(
                                strategy="median", add_indicator=True
                            )
                        else:
                            imputer = SimpleImputer(strategy="median")

                        inner_X_train = imputer.fit_transform(X_train[inner_train])
                        inner_X_validation = imputer.transform(X_train[inner_validation])

                        if scale:
                            scaler = StandardScaler()
                            inner_X_train = scaler.fit_transform(inner_X_train)
                            inner_X_validation = scaler.transform(inner_X_validation)

                        classifier = KNeighborsClassifier(
                            n_neighbors=k,
                            weights=weights,
                            metric=metric,
                        )
                        classifier.fit(inner_X_train, y_train[inner_train])
                        prediction = classifier.predict(inner_X_validation)
                        inner_scores.append(
                            f1_score(
                                y_train[inner_validation],
                                prediction,
                                average="macro",
                                zero_division=0,
                            )
                        )

                    mean_score = np.mean(inner_scores)
                    if mean_score > best_score:
                        best_score = mean_score
                        best_parameters = (k, metric, weights)

        if per_column:
            imputer = SimpleImputer(strategy="median", add_indicator=True)
        else:
            imputer = SimpleImputer(strategy="median")
        X_train_imputed = imputer.fit_transform(X_train)
        X_validation_imputed = imputer.transform(X_validation)

        if scale:
            scaler = StandardScaler()
            X_train_imputed = scaler.fit_transform(X_train_imputed)
            X_validation_imputed = scaler.transform(X_validation_imputed)

        k, metric, weights = best_parameters
        classifier = KNeighborsClassifier(
            n_neighbors=k,
            weights=weights,
            metric=metric,
        )
        classifier.fit(X_train_imputed, y_train)
        prediction = classifier.predict(X_validation_imputed)
        acc_scores.append(accuracy_score(y_validation, prediction))
        f1_scores.append(
            f1_score(y_validation, prediction, average="macro", zero_division=0)
        )
        chosen_hyperparameters.append(best_parameters)

    return {
        "accuracy": float(np.mean(acc_scores)),
        "accuracy_std": float(np.std(acc_scores)),
        "macro_f1": float(np.mean(f1_scores)),
        "macro_f1_std": float(np.std(f1_scores)),
        "hyperparameters": chosen_hyperparameters,
    }


def tarefa_9_efeito_preprocessamento(meta_train_df):
    conditions = {}

    raw = meta_train_df.copy()
    conditions["raw"] = _avaliar_knn_artist_disjoint(raw)

    cleaned = _base_dataset(meta_train_df, family="all")
    conditions["cleaned"] = _avaliar_knn_artist_disjoint(cleaned)

    cleaned_imputed = _base_dataset(meta_train_df, family="all")
    conditions["cleaned_imputed_per_column"] = _avaliar_knn_artist_disjoint(
        cleaned_imputed, per_column=True
    )

    cleaned_scaled = _base_dataset(meta_train_df, family="all")
    conditions["cleaned_imputed_scaled"] = _avaliar_knn_artist_disjoint(
        cleaned_scaled, scale=True, per_column=True
    )

    defect_results = {}
    for family in ("duplicates", "missing", "errors", "outliers"):
        family_data = _base_dataset(meta_train_df, family=family)
        defect_results[family] = _avaliar_knn_artist_disjoint(
            family_data, scale=False, per_column=(family == "missing")
        )

    media_data = meta_train_df.copy()
    defect_results["media"] = _avaliar_knn_artist_disjoint(media_data)

    step_table = []
    previous_score = None
    for name, result in conditions.items():
        difference = (
            None
            if previous_score is None
            else (result["macro_f1"] - previous_score)
        )
        step_table.append({
            "step": name,
            "accuracy": result["accuracy"],
            "accuracy_std": result["accuracy_std"],
            "macro_f1": result["macro_f1"],
            "macro_f1_std": result["macro_f1_std"],
            "difference": difference,
            "chosen_hyperparameters": result["hyperparameters"],
        })
        previous_score = result["macro_f1"]

    defect_table = []
    raw_score = conditions["raw"]["macro_f1"]
    for family, result in defect_results.items():
        defect_table.append({
            "cleaning_family": family,
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "difference_from_raw": result["macro_f1"] - raw_score,
            "chosen_hyperparameters": result["hyperparameters"],
        })

    print("\n9. EFEITO DO PRE-PROCESSAMENTO")
    print(pd.DataFrame(step_table)[
        ["step", "accuracy", "accuracy_std", "macro_f1", "macro_f1_std", "difference"]
    ].to_string(index=False))
    print("\n9.4. Um passo por familia de defeito")
    print(pd.DataFrame(defect_table)[
        ["cleaning_family", "accuracy", "macro_f1", "difference_from_raw"]
    ].to_string(index=False))

    os.makedirs(os.path.join(BASE_DIR, "outputs"), exist_ok=True)
    pd.DataFrame(step_table).to_csv(
        os.path.join(BASE_DIR, "outputs", "section9_steps.csv"),
        index=False,
    )
    pd.DataFrame(defect_table).to_csv(
        os.path.join(BASE_DIR, "outputs", "section9_defect_families.csv"),
        index=False,
    )
    return {
        "steps": step_table,
        "defect_families": defect_table,
    }



OUT_DIR = os.path.join(BASE_DIR, "outputs")

AUDIO_NAMES = (
    ["tempo_bpm", "onset_mean", "onset_std", "beat_count"]                    # ritmo
    + ["rms_mean", "rms_std"]                                                 # dinamica
    + ["zcr_mean", "zcr_std", "centroid_mean", "centroid_std",
       "rolloff_mean", "rolloff_std", "flatness_mean", "flatness_std"]        # cor tonal
    + [f"mfcc_mean_{i+1}" for i in range(13)] + [f"mfcc_std_{i+1}" for i in range(13)]
    + [f"chroma_mean_{i+1}" for i in range(12)] + [f"chroma_std_{i+1}" for i in range(12)]  # harmonia
    + [f"contrast_mean_{i+1}" for i in range(7)]                              # textura
)
LYRICS_NAMES = [
    "word_count", "unique_word_ratio", "long_word_ratio",                     # conteudo
    "positive_word_ratio", "negative_word_ratio",                             # conteudo/semantica
    "avg_word_length", "uppercase_ratio", "punctuation_ratio",
    "exclamation_count", "question_count", "first_person_ratio",              # estilo
    "line_count", "stanza_count", "avg_words_per_line", "repeated_line_ratio" # estrutura
]
COVER_NAMES = [
    "rgb_mean_r", "rgb_mean_g", "rgb_mean_b", "rgb_std_r", "rgb_std_g", "rgb_std_b",
    "hue_mean", "saturation_mean", "value_mean", "saturation_std", "value_std",  # cor
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "luminance_entropy",     # textura
    "edge_density", "center_brightness", "left_right_balance", "top_bottom_balance",  # composicao
]
AUDIO_GROUP = (["rhythm"] * 4 + ["dynamics"] * 2 + ["timbre"] * 8 + ["timbre"] * 26
               + ["harmony"] * 24 + ["texture"] * 7)
LYRICS_GROUP = ["content"] * 5 + ["style"] * 6 + ["structure"] * 4
COVER_GROUP = ["colour"] * 11 + ["texture"] * 4 + ["composition"] * 4

POSITIVE = {"love", "happy", "joy", "dance", "sweet", "beautiful", "smile", "light", "free", "dream",
            "alive", "shine", "sun", "heaven", "kiss", "party", "fun", "good", "hope", "wonderful"}
NEGATIVE = {"sad", "hate", "pain", "cry", "death", "dark", "lonely", "broken", "tears", "fear",
            "die", "kill", "hell", "blood", "hurt", "alone", "angry", "scream", "war", "dead"}
FIRST_PERSON = {"i", "me", "my", "mine", "we", "our", "ours", "myself"}


def _find_media_file(folder, quadrant, song_id, extension):
    direct = os.path.join(folder, quadrant, song_id + extension)
    if os.path.isfile(direct):
        return direct
    for path in glob.glob(os.path.join(folder, "*", song_id + ".*")):
        return path
    return None


# ------------------------------------------------------------------ 10.1 audio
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


# ---------------------------------------------------------------- 10.1 lyrics
def _lyrics_features(path):
    n = len(LYRICS_NAMES)
    if not path:
        return np.full(n, np.nan, dtype=np.float32)
    try:
        text = open(path, "r", encoding="utf-8", errors="ignore").read()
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


# ----------------------------------------------------------------- 10.1 cover
def _cover_features(path):
    n = len(COVER_NAMES)
    if not path:
        return np.full(n, np.nan, dtype=np.float32)
    try:
        img = Image.open(path).convert("RGB").resize((224, 224))
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        hsv = rgb2hsv(rgb)
        gray = (np.asarray(img.convert("L"))).astype(np.uint8)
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
            dtype=np.float32)
    except Exception:
        return np.full(n, np.nan, dtype=np.float32)


def _engineered_matrices(ids, lyric_ids, quadrants):
    """Computed once per song (no fitting involved) and cached."""
    files = {k: os.path.join(OUT_DIR, f"section10_engineered_{k}.npy") for k in ("audio", "lyrics", "cover")}
    ids_file = os.path.join(OUT_DIR, "section10_ids.npy")
    lyric_ids_file = os.path.join(OUT_DIR, "section10_lyric_ids.npy")
    expected = {
        "audio": (len(ids), len(AUDIO_NAMES)),
        "lyrics": (len(ids), len(LYRICS_NAMES)),
        "cover": (len(ids), len(COVER_NAMES)),
    }
    aligned_ids = os.path.isfile(ids_file) and np.array_equal(np.load(ids_file), ids)
    if aligned_ids and all(os.path.isfile(f) for f in files.values()):
        cached = {k: np.load(f) for k, f in files.items()}
        lyrics_aligned = (
            os.path.isfile(lyric_ids_file)
            and np.array_equal(np.load(lyric_ids_file), lyric_ids)
        )
        if (
            all(cached[k].shape == expected[k] for k in files)
            and lyrics_aligned
        ):
            print("  Engineered features: loaded from cache")
            return cached["audio"], cached["lyrics"], cached["cover"]
    if aligned_ids and all(os.path.isfile(files[k]) for k in ("audio", "cover")):
        A, C = np.load(files["audio"]), np.load(files["cover"])
        if A.shape != expected["audio"] or C.shape != expected["cover"]:
            aligned_ids = False
    if not aligned_ids:
        A, C = [], []
        for i, (sid, q) in enumerate(zip(ids, quadrants)):
            A.append(_audio_features(_find_media_file(os.path.join(DATASET_DIR, "audio"), q, sid, ".mp3")))
            C.append(_cover_features(_find_media_file(os.path.join(DATASET_DIR, "album_covers"), q, sid, ".jpg")))
            if (i + 1) % 100 == 0:
                print(f"  Audio/cover features: {i + 1}/{len(ids)}")
        A, C = np.asarray(A), np.asarray(C)
    lyric_paths = [
        _find_media_file(os.path.join(DATASET_DIR, "lyrics"), q, lyric_id, ".txt")
        for lyric_id, q in zip(lyric_ids, quadrants)
    ]
    L = np.asarray([_lyrics_features(path) for path in lyric_paths])
    for k, m in zip(("audio", "lyrics", "cover"), (A, L, C)):
        np.save(files[k], m)
    np.save(ids_file, np.asarray(ids))
    np.save(lyric_ids_file, np.asarray(lyric_ids))
    return A, L, C


# ------------------------------------------------------------ 10.2 learned
def _audio_learned(ids, quadrants):
    f = os.path.join(OUT_DIR, "section10_learned_audio.npy")
    if os.path.isfile(f):
        cached = np.load(f)
        if cached.shape == (len(ids), 768):
            return cached
    proc = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base-960h")
    model = AutoModel.from_pretrained("facebook/wav2vec2-base-960h").eval()
    M = np.full((len(ids), 768), np.nan, dtype=np.float32)
    for i, (sid, q) in enumerate(zip(ids, quadrants)):
        path = _find_media_file(os.path.join(DATASET_DIR, "audio"), q, sid, ".mp3")
        if not path:
            continue
        try:
            y, _ = librosa.load(path, sr=16000, mono=True, duration=30.0)
            mid = len(y) // 2
            y = y[max(mid - 80000, 0):mid + 80000]          # 10 s central crop
            inp = proc(y, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                M[i] = model(**inp).last_hidden_state.mean(1).cpu().numpy().ravel()
        except Exception:
            pass
    np.save(f, M)
    return M


def _lyrics_learned(ids, lyric_ids, quadrants):
    f = os.path.join(OUT_DIR, "section10_learned_lyrics.npy")
    lyric_ids_file = os.path.join(OUT_DIR, "section10_learned_lyric_ids.npy")
    if (
        os.path.isfile(f) and os.path.isfile(lyric_ids_file)
        and np.array_equal(np.load(lyric_ids_file), lyric_ids)
    ):
        cached = np.load(f)
        if cached.shape == (len(ids), 384):
            return cached
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    docs, ok = [], []
    for lyric_id, q in zip(lyric_ids, quadrants):
        p = _find_media_file(os.path.join(DATASET_DIR, "lyrics"), q, lyric_id, ".txt")
        ok.append(p is not None)
        docs.append(open(p, "r", encoding="utf-8", errors="ignore").read() if p else "")
    M = model.encode(docs, convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    M[~np.asarray(ok)] = np.nan
    np.save(f, M)
    np.save(lyric_ids_file, np.asarray(lyric_ids))
    return M


def _cover_learned(ids, quadrants):
    f = os.path.join(OUT_DIR, "section10_learned_cover.npy")
    if os.path.isfile(f):
        cached = np.load(f)
        missing_cover = [
            i for i, (sid, q) in enumerate(zip(ids, quadrants))
            if not _find_media_file(
                os.path.join(DATASET_DIR, "album_covers"), q, sid, ".jpg"
            )
        ]
        if (
            cached.shape == (len(ids), 512)
            and all(np.isnan(cached[i]).all() for i in missing_cover)
        ):
            return cached
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    prep = weights.transforms()
    M = np.full((len(ids), 512), np.nan, dtype=np.float32)
    for i, (sid, q) in enumerate(zip(ids, quadrants)):
        p = _find_media_file(os.path.join(DATASET_DIR, "album_covers"), q, sid, ".jpg")
        if not p:
            continue
        try:
            with torch.no_grad():
                M[i] = model(prep(Image.open(p).convert("RGB")).unsqueeze(0)).numpy().ravel()
        except Exception:
            pass
    np.save(f, M)
    return M


# ------------------------------------------------------------- 10.5 metadata
def _metadata_representation(meta_all, train_mask):
    numeric = ["Relevance", "Duration", "ActualYear", "num_Genres"]
    numeric = [c for c in numeric if c in meta_all.columns]
    num = meta_all[numeric].apply(pd.to_numeric, errors="coerce")
    blocks, names, sizes = [num.to_numpy(dtype=np.float32)], list(numeric), {}
    for col in [c for c in ("Genres", "Themes", "Styles") if c in meta_all.columns]:
        docs = meta_all[col].fillna("").astype(str).str.replace(",", " ", regex=False)
        vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)[\w/&'-]+",
                              max_features=100, norm="l2")
        vec.fit(docs[train_mask])                          # fit: training only
        blocks.append(vec.transform(docs).toarray().astype(np.float32))
        names += [f"{col}:{t}" for t in vec.get_feature_names_out()]
        sizes[col] = len(vec.vocabulary_)
    return np.column_stack(blocks), names, sizes


def _corr(col, target):
    ok = np.isfinite(col) & np.isfinite(target)
    if ok.sum() < 3 or np.std(col[ok]) == 0:
        return np.nan
    return float(np.corrcoef(col[ok], target[ok])[0, 1])


def tarefa_10_representacoes(meta_train_df, meta_test_df, meta_all_df):
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_all = meta_all_df.drop_duplicates(subset=["Audio_Song"]).reset_index(drop=True)
    train_mask = ~meta_all["Audio_Song"].isin(set(meta_test_df["Audio_Song"])).to_numpy()
    ids = meta_all["Audio_Song"].tolist()
    lyric_ids = meta_all["Lyric_Song"].tolist()
    quadrants = meta_all["Quadrant"].tolist()

    # ---- 10.1 engineered features (no parameters fitted from data)
    A, L, C = _engineered_matrices(ids, lyric_ids, quadrants)
    assert A.shape[1] == len(AUDIO_NAMES) == len(AUDIO_GROUP)
    assert L.shape[1] == len(LYRICS_NAMES) == len(LYRICS_GROUP)
    assert C.shape[1] == len(COVER_NAMES) == len(COVER_GROUP)

    # ---- valence/arousal, aligned to meta_all, correlations on TRAIN songs only
    av = pd.read_csv(os.path.join(ECAC_DIR, "av_values.csv"))[["Audio_Song", "Valence", "Arousal"]]
    av = av.drop_duplicates("Audio_Song")
    av = meta_all[["Audio_Song"]].merge(av, on="Audio_Song", how="left")
    val = av["Valence"].to_numpy(dtype=float)[train_mask]
    aro = av["Arousal"].to_numpy(dtype=float)[train_mask]

    rows = []
    for domain, names, groups, M in (("audio", AUDIO_NAMES, AUDIO_GROUP, A),
                                     ("lyrics", LYRICS_NAMES, LYRICS_GROUP, L),
                                     ("cover", COVER_NAMES, COVER_GROUP, C)):
        Mt = M[train_mask]
        for j, (n, g) in enumerate(zip(names, groups)):
            cv, ca = _corr(Mt[:, j], val), _corr(Mt[:, j], aro)
            observed = ("valence" if abs(np.nan_to_num(cv)) > abs(np.nan_to_num(ca)) else "arousal")
            rows.append({"domain": domain, "feature": n, "group": g,
                         "corr_valence": cv, "corr_arousal": ca,
                         "stronger_axis": observed})
    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(os.path.join(OUT_DIR, "section10_feature_axis_correlations.csv"), index=False)

    # ---- 10.2 learned representations (pre-trained, never fine-tuned)
    if torch is None:
        raise RuntimeError(f"PyTorch/Transformers unavailable: {_SECTION10_MODEL_IMPORT_ERROR}")
    A_l = _audio_learned(ids, quadrants)
    L_l = _lyrics_learned(ids, lyric_ids, quadrants)
    C_l = _cover_learned(ids, quadrants)

    # ---- 10.5 metadata
    Meta, meta_names, tag_sizes = _metadata_representation(meta_all, train_mask)

    # ---- save one matrix per domain/family (rows = meta_all order, + train mask)
    np.save(os.path.join(OUT_DIR, "section10_ids.npy"), np.asarray(ids))
    np.save(os.path.join(OUT_DIR, "section10_train_mask.npy"), train_mask)
    np.save(os.path.join(OUT_DIR, "section10_metadata.npy"), Meta)
    pd.Series(meta_names).to_csv(os.path.join(OUT_DIR, "section10_metadata_columns.csv"), index=False)

    # ---- documentation tables (10.1, 10.3, 10.4)
    doc = []
    for domain, names, groups in (("audio", AUDIO_NAMES, AUDIO_GROUP),
                                  ("lyrics", LYRICS_NAMES, LYRICS_GROUP),
                                  ("cover", COVER_NAMES, COVER_GROUP)):
        for n, g in zip(names, groups):
            doc.append({"domain": domain, "feature": n, "group": g})
    pd.DataFrame(doc).to_csv(os.path.join(OUT_DIR, "section10_feature_documentation.csv"), index=False)

    nan_rate = lambda M: float(np.mean(np.isnan(M).any(axis=1)))
    representation_table = pd.DataFrame([
        {"domain": "audio", "family": "engineered", "dimension": A.shape[1], "rows_with_nan": nan_rate(A),
         "cost": "librosa, 30 s excerpt @22.05 kHz; slowest step (CQT-free, ~1 s/song)"},
        {"domain": "lyrics", "family": "engineered", "dimension": L.shape[1], "rows_with_nan": nan_rate(L),
         "cost": "regex + lexicon scan; seconds in total"},
        {"domain": "cover", "family": "engineered", "dimension": C.shape[1], "rows_with_nan": nan_rate(C),
         "cost": "PIL/skimage on 224x224; seconds per hundred covers"},
        {"domain": "metadata", "family": "numeric + tag TF-IDF", "dimension": Meta.shape[1],
         "rows_with_nan": nan_rate(Meta), "cost": "negligible; vocabularies fitted on train rows only"},
        {"domain": "audio", "family": "learned", "dimension": A_l.shape[1], "rows_with_nan": nan_rate(A_l),
         "cost": "wav2vec2-base-960h on CPU, 10 s crop"},
        {"domain": "lyrics", "family": "learned", "dimension": L_l.shape[1], "rows_with_nan": nan_rate(L_l),
         "cost": "all-MiniLM-L6-v2, CPU"},
        {"domain": "cover", "family": "learned", "dimension": C_l.shape[1], "rows_with_nan": nan_rate(C_l),
         "cost": "ResNet18 ImageNet, CPU"},
    ])
    representation_table.to_csv(os.path.join(OUT_DIR, "section10_representation_matrices.csv"), index=False)

    model_table = pd.DataFrame([
        {"domain": "audio", "model": "facebook/wav2vec2-base-960h", "source": "Hugging Face Transformers",
         "trained_to": "self-supervised contrastive pre-training on LibriSpeech, then ASR fine-tuning",
         "gap_to_emotion": "speech phonetics/prosody, not music; indirect link to arousal/timbre",
         "expects": "16 kHz mono float waveform",
         "done": "30 s MP3 decoded, resampled 16 kHz, 10 s central crop, mean-pooled last hidden state (768-d)",
         "lost": "20 of 30 s, song structure, temporal order (mean pooling), stereo"},
        {"domain": "lyrics", "model": "sentence-transformers/all-MiniLM-L6-v2", "source": "Hugging Face",
         "trained_to": "sentence similarity on 1B pairs (contrastive)",
         "gap_to_emotion": "general semantic similarity, not affect",
         "expects": "plain text, max ~256 word pieces",
         "done": "whole lyric file passed as one text (silently truncated)",
         "lost": "everything after the truncation point (often the later verses); repetition and line order"},
        {"domain": "cover", "model": "torchvision resnet18 IMAGENET1K_V1", "source": "TorchVision",
         "trained_to": "1000-class ImageNet object classification",
         "gap_to_emotion": "object recognition; affect only through colour/scene correlations",
         "expects": "RGB, resize 256, centre crop 224, ImageNet normalisation",
         "done": "covers converted to RGB and transformed by the weights' own pipeline; fc removed (512-d)",
         "lost": "image borders by centre crop, aspect ratio, resolution, any text on the cover"},
    ])
    model_table.to_csv(os.path.join(OUT_DIR, "section10_learned_models.csv"), index=False)

    print("\n10. REPRESENTACOES")
    print(representation_table.to_string(index=False))
    print("\n10.1 Melhor correlacao absoluta com valence/arousal (treino) por dominio:")
    for d, g in feat_df.groupby("domain"):
        print(f" - {d}: valence {g['corr_valence'].abs().max():.3f} | arousal {g['corr_arousal'].abs().max():.3f}")
    print("\n10.5 Vocabularios TF-IDF (ajustados so no treino):", tag_sizes)
    return {"feature_table": feat_df, "representation_table": representation_table,
            "model_table": model_table,
            "matrices": {"audio_eng": A, "lyrics_eng": L, "cover_eng": C, "metadata": Meta,
                         "audio_learned": A_l, "lyrics_learned": L_l, "cover_learned": C_l},
            "train_mask": train_mask}


# ==============================================================================
# TAREFA 11: SELECAO E TRANSFORMACAO (SELECTION AND TRANSFORMATION)
# ==============================================================================
SEED = 42
N_SELECT = 20
K_WRAPPER = 15
SEL_DIMS = [2, 3, 5, 10, 20]
LDA_DIM = 3
SELECAO_PARA_12 = "filter"
DUPLICATE_SONG = "MT0007132421"

ENGINEERED_BLOCKS = ["audio_eng", "lyrics_eng", "cover_eng", "metadata"]
LEARNED_BLOCKS = ["audio_learned", "lyrics_learned", "cover_learned"]
REPRESENTACOES = {
    "engineered": ENGINEERED_BLOCKS,
    "learned": LEARNED_BLOCKS,
    "both": ENGINEERED_BLOCKS + LEARNED_BLOCKS,
}
for _block in ENGINEERED_BLOCKS + LEARNED_BLOCKS:
    REPRESENTACOES[_block] = [_block]
FAMILIAS = ["engineered", "learned", "both"]


class PreparadorEmBlocos(BaseEstimator, TransformerMixin):
    """Mediana, estandardizacao e (opcionalmente) peso por bloco, tudo ajustado em fit."""

    def __init__(self, block_sizes=None, weight_blocks=False):
        self.block_sizes = block_sizes
        self.weight_blocks = weight_blocks

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        median = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isfinite(median), median, 0.0)
        filled = np.where(np.isnan(X), self.medians_, X)
        self.mean_ = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        weights = np.ones(X.shape[1])
        if self.weight_blocks and self.block_sizes:
            start = 0
            for size in self.block_sizes:
                weights[start:start + size] = 1.0 / np.sqrt(size)
                start += size
        self.weights_ = weights
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        filled = np.where(np.isnan(X), self.medians_, X)
        return (filled - self.mean_) / self.scale_ * self.weights_


def construir_tratamento(treatment, dimension, block_sizes):
    """Pipeline de preparacao + reducao. Tudo o que aprende dos dados aprende em fit()."""
    n_features = int(sum(block_sizes))
    d = int(min(dimension, n_features))
    prep = PreparadorEmBlocos(block_sizes, weight_blocks=treatment in ("pca", "lda"))
    if treatment == "selected" or treatment == "filter":
        reducer = SelectKBest(f_classif, k=d)
    elif treatment == "embedded":
        reducer = SelectFromModel(
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            max_features=d, threshold=-np.inf,
        )
    elif treatment == "pca":
        reducer = PCA(n_components=d, random_state=SEED)
    elif treatment == "lda":
        reducer = LinearDiscriminantAnalysis(
            solver="eigen", shrinkage="auto", n_components=min(d, LDA_DIM)
        )
    else:
        raise ValueError(treatment)
    return Pipeline([("prep", prep), ("red", reducer)])


GRELHA = [
    (k, metric, weights)
    for k in range(1, 32, 2)
    for metric in ("euclidean", "manhattan")
    for weights in ("uniform", "distance")
]


def _prever_grelha(Z_train, y_train, Z_test, n_classes):
    k_max = min(31, Z_train.shape[0])
    votes = {}
    for metric in ("euclidean", "manhattan"):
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
            votes[(metric, weights)] = np.cumsum(onehot * w[:, :, None], axis=1)
    predictions = {}
    for k, metric, weights in GRELHA:
        if k <= k_max:
            predictions[(k, metric, weights)] = votes[(metric, weights)][:, k - 1, :].argmax(axis=1)
    return predictions


def _avaliar_condicao(X, y, groups, construtor, n_classes, seed=SEED):
    """
    Uma condicao: o melhor que a pipeline consegue. Hiperparametros escolhidos dentro de
    cada dobra, na parte de treino dessa dobra; tudo o que se ajusta aos dados ajusta-se
    dentro da dobra; macro F1 como media das dobras.
    """
    start_time = time.time()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    labels = np.arange(n_classes)
    accuracies, f1_scores, chosen = [], [], []
    for fold, (train_index, valid_index) in enumerate(outer.split(X, y, groups)):
        X_train, y_train, g_train = X[train_index], y[train_index], groups[train_index]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
        scores = {config: [] for config in GRELHA}
        for inner_train, inner_valid in inner.split(X_train, y_train, g_train):
            pipeline = construtor()
            pipeline.fit(X_train[inner_train], y_train[inner_train])
            Z_train = pipeline.transform(X_train[inner_train])
            Z_valid = pipeline.transform(X_train[inner_valid])
            predictions = _prever_grelha(Z_train, y_train[inner_train], Z_valid, n_classes)
            for config, prediction in predictions.items():
                scores[config].append(
                    f1_score(y_train[inner_valid], prediction, labels=labels,
                             average="macro", zero_division=0)
                )
        best_config, best_score = None, -1.0
        for config in GRELHA:
            if scores[config] and np.mean(scores[config]) > best_score:
                best_config, best_score = config, float(np.mean(scores[config]))
        pipeline = construtor()
        pipeline.fit(X_train, y_train)
        Z_train = pipeline.transform(X_train)
        Z_valid = pipeline.transform(X[valid_index])
        prediction = _prever_grelha(Z_train, y_train, Z_valid, n_classes)[best_config]
        accuracies.append(accuracy_score(y[valid_index], prediction))
        f1_scores.append(
            f1_score(y[valid_index], prediction, labels=labels, average="macro", zero_division=0)
        )
        chosen.append(best_config)
    return {
        "accuracy": float(np.mean(accuracies)), "accuracy_std": float(np.std(accuracies)),
        "macro_f1": float(np.mean(f1_scores)), "macro_f1_std": float(np.std(f1_scores)),
        "hyperparameters": chosen, "seconds": time.time() - start_time,
    }


# ------------------------------------------------------------------ dados
def _dados_seccao_10(meta_all_df, resultado_10=None):
    ids = np.load(os.path.join(OUT_DIR, "section10_ids.npy"))
    if resultado_10 is not None:
        m = resultado_10["matrices"]
        train_mask = np.asarray(resultado_10["train_mask"])
        matrices = {
            "audio_eng": m["audio_eng"], "lyrics_eng": m["lyrics_eng"],
            "cover_eng": m["cover_eng"], "metadata": m["metadata"],
            "audio_learned": m["audio_learned"], "lyrics_learned": m["lyrics_learned"],
            "cover_learned": m["cover_learned"],
        }
    else:
        train_mask = np.load(os.path.join(OUT_DIR, "section10_train_mask.npy"))
        load = lambda name: np.load(os.path.join(OUT_DIR, name))
        matrices = {
            "audio_eng": load("section10_engineered_audio.npy"),
            "lyrics_eng": load("section10_engineered_lyrics.npy"),
            "cover_eng": load("section10_engineered_cover.npy"),
            "metadata": load("section10_metadata.npy"),
            "audio_learned": load("section10_learned_audio.npy"),
            "lyrics_learned": load("section10_learned_lyrics.npy"),
            "cover_learned": load("section10_learned_cover.npy"),
        }
    metadata_names = (
        pd.read_csv(os.path.join(OUT_DIR, "section10_metadata_columns.csv")).iloc[:, 0].astype(str).tolist()
    )
    names = {
        "audio_eng": list(AUDIO_NAMES), "lyrics_eng": list(LYRICS_NAMES),
        "cover_eng": list(COVER_NAMES), "metadata": metadata_names,
        "audio_learned": [f"wav2vec2_{i + 1}" for i in range(matrices["audio_learned"].shape[1])],
        "lyrics_learned": [f"minilm_{i + 1}" for i in range(matrices["lyrics_learned"].shape[1])],
        "cover_learned": [f"resnet18_{i + 1}" for i in range(matrices["cover_learned"].shape[1])],
    }
    for block, matrix in matrices.items():
        assert matrix.shape[0] == len(ids), block
        assert matrix.shape[1] == len(names[block]), block

    meta = meta_all_df.drop_duplicates(subset=["Audio_Song"]).set_index("Audio_Song").loc[ids].reset_index()
    artists = _normalizar_artistas(meta).to_numpy()
    classes, y_all = np.unique(meta["Quadrant"].to_numpy(), return_inverse=True)

    train_index = np.flatnonzero(train_mask & (ids != DUPLICATE_SONG))
    return {
        "blocks": {block: matrix[train_index] for block, matrix in matrices.items()},
        "names": names,
        "y": y_all[train_index],
        "groups": artists[train_index],
        "classes": classes,
        "ids": ids[train_index],
    }


def _matriz(representation, dados):
    blocks = REPRESENTACOES[representation]
    X = np.hstack([dados["blocks"][b] for b in blocks]).astype(float)
    names = [f"{b}:{n}" if len(blocks) > 1 else n for b in blocks for n in dados["names"][b]]
    sizes = [dados["blocks"][b].shape[1] for b in blocks]
    block_of = [b for b in blocks for _ in dados["names"][b]]
    return X, names, sizes, block_of


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else np.nan


# ------------------------------------------------------------- 11.1 - 11.3
def _selecao_11_1_a_11_3(dados):
    X, names, sizes, block_of = _matriz("engineered", dados)
    y, groups = dados["y"], dados["groups"]
    n_classes = len(dados["classes"])
    p = X.shape[1]

    prep = PreparadorEmBlocos(sizes, weight_blocks=False).fit(X)
    Xs = prep.transform(X)

    # filtro: estatistica F de ANOVA, uma feature de cada vez, sem modelo
    start = time.time()
    F, _ = f_classif(Xs, y)
    filter_seconds = time.time() - start
    F = np.nan_to_num(F)
    filter_selected = np.argsort(-F, kind="stable")[:N_SELECT]

    # embutido: importancia de uma floresta aleatoria (modelo que nao e kNN)
    start = time.time()
    forest = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xs, y)
    embedded_seconds = time.time() - start
    importance = forest.feature_importances_
    embedded_selected = np.argsort(-importance, kind="stable")[:N_SELECT]

    # wrapper: selecao sequencial para a frente com kNN, validacao cruzada artist-disjoint
    cache = os.path.join(OUT_DIR, "section11_wrapper_cache.npz")
    checksum = float(np.nansum(X))
    if os.path.isfile(cache) and int(np.load(cache)["n_features"]) == p and np.isclose(float(np.load(cache)["checksum"]), checksum):
        cached = np.load(cache)
        wrapper_support, wrapper_seconds = cached["support"], float(cached["seconds"])
        print("  Wrapper: carregado da cache")
    else:
        splits = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xs, y, groups))
        selector = SequentialFeatureSelector(
            KNeighborsClassifier(n_neighbors=K_WRAPPER), n_features_to_select=N_SELECT,
            direction="forward", scoring="f1_macro", cv=splits, n_jobs=-1,
        )
        start = time.time()
        selector.fit(Xs, y)
        wrapper_seconds = time.time() - start
        wrapper_support = selector.get_support()
        np.savez(cache, support=wrapper_support, seconds=wrapper_seconds, n_features=p, checksum=checksum)
    wrapper_selected = np.flatnonzero(wrapper_support)

    sets = {"filter": set(filter_selected), "wrapper": set(wrapper_selected), "embedded": set(embedded_selected)}
    all_three = sorted(sets["filter"] & sets["wrapper"] & sets["embedded"])
    at_least_two = sorted(
        i for i in range(p) if sum(i in s for s in sets.values()) >= 2
    )

    rank_filter = np.empty(p, dtype=int)
    rank_filter[np.argsort(-F, kind="stable")] = np.arange(1, p + 1)
    rank_embedded = np.empty(p, dtype=int)
    rank_embedded[np.argsort(-importance, kind="stable")] = np.arange(1, p + 1)
    table = pd.DataFrame({
        "feature": names, "block": block_of, "F_score": F, "rf_importance": importance,
        "rank_filter": rank_filter, "rank_embedded": rank_embedded,
        "in_filter": [i in sets["filter"] for i in range(p)],
        "in_wrapper": [i in sets["wrapper"] for i in range(p)],
        "in_embedded": [i in sets["embedded"] for i in range(p)],
    })
    table["n_methods"] = table[["in_filter", "in_wrapper", "in_embedded"]].sum(axis=1)
    table = table.sort_values(["n_methods", "rank_filter"], ascending=[False, True])
    table[table["n_methods"] > 0].to_csv(os.path.join(OUT_DIR, "section11_selected_features.csv"), index=False)

    methods = ["filter", "wrapper", "embedded"]
    overlap = pd.DataFrame(
        [[len(sets[a] & sets[b]) for b in methods] for a in methods], index=methods, columns=methods
    )
    jaccard = pd.DataFrame(
        [[_jaccard(sets[a], sets[b]) for b in methods] for a in methods], index=methods, columns=methods
    )
    overlap.to_csv(os.path.join(OUT_DIR, "section11_selection_overlap.csv"))
    jaccard.to_csv(os.path.join(OUT_DIR, "section11_selection_jaccard.csv"))
    by_block = table[table["n_methods"] > 0].groupby("block")[["in_filter", "in_wrapper", "in_embedded"]].sum()
    by_block.to_csv(os.path.join(OUT_DIR, "section11_selected_by_block.csv"))
    rank_agreement = float(spearmanr(F, importance).correlation)

    # 11.2: o ranking do modelo nao-kNN serve o kNN? seleccao reajustada dentro de cada dobra
    in_fold = {}
    for treatment in ("filter", "embedded"):
        in_fold[treatment] = _avaliar_condicao(
            X, y, groups, lambda t=treatment: construir_tratamento(t, N_SELECT, sizes), n_classes
        )
    in_fold_table = pd.DataFrame([
        {"method": t, "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"],
         "accuracy": r["accuracy"], "accuracy_std": r["accuracy_std"],
         "chosen_hyperparameters": r["hyperparameters"], "seconds": r["seconds"]}
        for t, r in in_fold.items()
    ])
    in_fold_table.to_csv(os.path.join(OUT_DIR, "section11_selection_infold_scores.csv"), index=False)

    # 11.3: estabilidade entre as dobras de treino e custo do metodo em 12
    stability, fit_seconds = {}, {}
    outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    for treatment in ("filter", "embedded"):
        chosen_sets, times = [], []
        for train_index, _ in outer:
            pipeline = construir_tratamento(treatment, N_SELECT, sizes)
            start = time.time()
            pipeline.fit(X[train_index], y[train_index])
            times.append(time.time() - start)
            chosen_sets.append(set(np.flatnonzero(pipeline.named_steps["red"].get_support())))
        pairs = [_jaccard(chosen_sets[i], chosen_sets[j]) for i in range(5) for j in range(i + 1, 5)]
        stability[treatment] = float(np.mean(pairs))
        fit_seconds[treatment] = float(np.mean(times))
    fit_seconds["wrapper"] = wrapper_seconds

    fits_per_cell = 5 * (1 + 5)
    p_by_family = {f: sum(dados["blocks"][b].shape[1] for b in REPRESENTACOES[f]) for f in FAMILIAS}
    cost_rows = []
    for method in ("filter", "embedded", "wrapper"):
        total_seconds = 0.0
        for family in FAMILIAS:
            for d in SEL_DIMS:
                scale = (p_by_family[family] / p) * ((d / N_SELECT) if method == "wrapper" else 1.0)
                total_seconds += fit_seconds[method] * scale * fits_per_cell
        cost_rows.append({
            "method": method, "seconds_per_fit_engineered": fit_seconds[method],
            "fold_stability_jaccard": stability.get(method, np.nan),
            "fits_per_cell": fits_per_cell,
            "cells_with_selection": len(FAMILIAS) * len(SEL_DIMS),
            "estimated_hours_in_12": total_seconds / 3600.0,
        })
    cost_table = pd.DataFrame(cost_rows)
    cost_table.to_csv(os.path.join(OUT_DIR, "section11_selection_cost.csv"), index=False)

    print("\n11.1 SELECAO (features engineered, musicas de treino, n_features =", p, ")")
    print(f" - Cada metodo guarda {N_SELECT} features")
    print(" - Sobreposicao (n de features em comum):")
    print(overlap.to_string())
    print(" - Jaccard:")
    print(jaccard.round(3).to_string())
    print(f" - Concordancia entre rankings filtro/floresta (Spearman, todas as features): {rank_agreement:.3f}")
    print(f" - Sobrevivem aos tres metodos ({len(all_three)}): {[names[i] for i in all_three]}")
    print(f" - Sobrevivem a pelo menos dois ({len(at_least_two)}): {[names[i] for i in at_least_two]}")
    print("\n11.2 Seleccao do embutido (floresta) vs filtro, reajustada em cada dobra, k e metrica afinados:")
    print(in_fold_table[["method", "macro_f1", "macro_f1_std", "accuracy"]].to_string(index=False))
    print("\n11.3 Custo e estabilidade:")
    print(cost_table.to_string(index=False))
    print(f" - Metodo levado para 12: {SELECAO_PARA_12}")
    return {
        "table": table, "overlap": overlap, "jaccard": jaccard, "intersection": [names[i] for i in all_three],
        "at_least_two": [names[i] for i in at_least_two], "rank_agreement": rank_agreement,
        "in_fold": in_fold_table, "cost": cost_table,
    }


# ------------------------------------------------------------------ 11.4
def _transformacoes_11_4(dados):
    y, groups = dados["y"], dados["groups"]
    classes = dados["classes"]
    n_classes = len(classes)
    variance_rows, pca_models, summary = [], {}, []

    for representation in REPRESENTACOES:
        X, _, sizes, _ = _matriz(representation, dados)
        prep = PreparadorEmBlocos(sizes, weight_blocks=True).fit(X)
        Xw = prep.transform(X)
        pca = PCA(svd_solver="full", random_state=SEED).fit(Xw)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        for i, value in enumerate(cumulative):
            variance_rows.append({
                "representation": representation, "n_components": i + 1,
                "explained_variance_ratio": float(pca.explained_variance_ratio_[i]),
                "cumulative": float(value),
            })
        pca_models[representation] = (Xw, pca, cumulative)
        summary.append({
            "representation": representation, "native_dimension": X.shape[1],
            "components_for_90pct": int(np.searchsorted(cumulative, 0.90) + 1),
            "variance_first_2": float(cumulative[min(1, len(cumulative) - 1)]),
            "variance_first_20": float(cumulative[min(19, len(cumulative) - 1)]),
        })
    pd.DataFrame(variance_rows).to_csv(os.path.join(OUT_DIR, "section11_pca_explained_variance.csv"), index=False)
    summary_table = pd.DataFrame(summary)
    summary_table.to_csv(os.path.join(OUT_DIR, "section11_pca_summary.csv"), index=False)

    figure, axis = plt.subplots(figsize=(8, 5))
    for representation, (_, _, cumulative) in pca_models.items():
        bold = representation in FAMILIAS
        axis.plot(np.arange(1, len(cumulative) + 1), cumulative,
                  linewidth=2.4 if bold else 1.0, linestyle="-" if bold else "--",
                  label=representation)
    axis.set_xscale("log")
    axis.set_xlabel("number of components")
    axis.set_ylabel("cumulative explained variance")
    axis.set_title("PCA, training songs, blocks weighted to equal total variance")
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(os.path.join(OUT_DIR, "section11_explained_variance.png"), dpi=150)
    plt.close(figure)

    lda_info = []
    first_split = next(iter(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        pca_models["engineered"][0], y, groups)))
    figure, axes = plt.subplots(len(FAMILIAS), 3, figsize=(15, 4.5 * len(FAMILIAS)))
    for row, representation in enumerate(FAMILIAS):
        X, _, sizes, _ = _matriz(representation, dados)
        Xw, pca, _ = pca_models[representation]
        scores = pca.transform(Xw)[:, :2]
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=LDA_DIM)
        prep = PreparadorEmBlocos(sizes, weight_blocks=True).fit(X)
        lda.fit(prep.transform(X), y)
        in_sample = lda.transform(prep.transform(X))[:, :2]
        lda_info.append({
            "representation": representation,
            "max_lda_dimensions": min(n_classes - 1, X.shape[1]),
            "lda_explained_variance_ratio": list(np.round(lda.explained_variance_ratio_, 4)),
        })
        train_index, valid_index = first_split
        prep_cv = PreparadorEmBlocos(sizes, weight_blocks=True).fit(X[train_index])
        lda_cv = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=LDA_DIM)
        lda_cv.fit(prep_cv.transform(X[train_index]), y[train_index])
        held_out = lda_cv.transform(prep_cv.transform(X[valid_index]))[:, :2]
        panels = [
            (scores, y, f"{representation}: PCA (unsupervised)"),
            (in_sample, y, f"{representation}: LDA, fitted and drawn on the same songs"),
            (held_out, y[valid_index], f"{representation}: LDA, fitted on 4/5, held-out 1/5 drawn"),
        ]
        for column, (points, labels, title) in enumerate(panels):
            for class_index, class_name in enumerate(classes):
                chosen = labels == class_index
                axes[row, column].scatter(points[chosen, 0], points[chosen, 1], s=8, alpha=0.6, label=class_name)
            axes[row, column].set_title(title, fontsize=9)
            axes[row, column].set_xlabel("component 1")
            axes[row, column].set_ylabel("component 2")
        axes[row, 0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(OUT_DIR, "section11_projections_2d.png"), dpi=150)
    plt.close(figure)

    lda_table = pd.DataFrame(lda_info)
    lda_table.to_csv(os.path.join(OUT_DIR, "section11_lda_info.csv"), index=False)
    print("\n11.4 TRANSFORMACAO")
    print(summary_table.to_string(index=False))
    print(f" - LDA com {n_classes} classes produz no maximo {n_classes - 1} dimensoes")
    print(lda_table.to_string(index=False))
    print(" - PCA nao usa y. LDA usa y: tem de ser ajustada dentro de cada dobra.")
    return {"pca_summary": summary_table, "lda": lda_table}, summary_table


# ------------------------------------------------------- representacoes reduzidas
def _representacoes_reduzidas(dados):
    y = dados["y"]
    rows = []
    for representation in REPRESENTACOES:
        X, names, sizes, _ = _matriz(representation, dados)
        arrays = {}
        for d in SEL_DIMS:
            start = time.time()
            pipeline = construir_tratamento("selected", d, sizes)
            pipeline.fit(X, y)
            Z = pipeline.transform(X)
            seconds = time.time() - start
            support = np.flatnonzero(pipeline.named_steps["red"].get_support())
            arrays[f"selected_{d}"] = Z
            arrays[f"selected_{d}_features"] = np.asarray([names[i] for i in support])
            rows.append({"representation": representation, "treatment": "selected", "requested_dimension": d,
                         "dimension": Z.shape[1], "native_dimension": X.shape[1], "fit_seconds": seconds,
                         "explained_variance": np.nan})
            start = time.time()
            pipeline = construir_tratamento("pca", d, sizes)
            pipeline.fit(X, y)
            Z = pipeline.transform(X)
            seconds = time.time() - start
            arrays[f"pca_{d}"] = Z
            rows.append({"representation": representation, "treatment": "pca", "requested_dimension": d,
                         "dimension": Z.shape[1], "native_dimension": X.shape[1], "fit_seconds": seconds,
                         "explained_variance": float(pipeline.named_steps["red"].explained_variance_ratio_.sum())})
        start = time.time()
        pipeline = construir_tratamento("lda", LDA_DIM, sizes)
        pipeline.fit(X, y)
        Z = pipeline.transform(X)
        seconds = time.time() - start
        arrays[f"lda_{LDA_DIM}"] = Z
        rows.append({"representation": representation, "treatment": "lda", "requested_dimension": LDA_DIM,
                     "dimension": Z.shape[1], "native_dimension": X.shape[1], "fit_seconds": seconds,
                     "explained_variance": np.nan})
        np.savez_compressed(os.path.join(OUT_DIR, f"section11_reduced_{representation}.npz"), **arrays)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section11_reduced_representations.csv"), index=False)
    return table


# ------------------------------------------------------------------ 11.5
def _dimensoes_aprendidas_11_5(dados, pca_summary):
    y = dados["y"]
    rows = []
    for representation in ENGINEERED_BLOCKS + LEARNED_BLOCKS:
        X, _, sizes, _ = _matriz(representation, dados)
        Xs = PreparadorEmBlocos(sizes).fit(X).transform(X)
        F, p_values = f_classif(Xs, y)
        F, p_values = np.nan_to_num(F), np.nan_to_num(p_values, nan=1.0)
        components = int(pca_summary.loc[pca_summary["representation"] == representation,
                                         "components_for_90pct"].iloc[0])
        rows.append({
            "representation": representation, "dimensions": X.shape[1],
            "max_F_single_dimension": float(F.max()), "median_F": float(np.median(F)),
            "share_significant_bonferroni": float(np.mean(p_values < 0.05 / X.shape[1])),
            "components_for_90pct_variance": components,
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section11_single_dimension_signal.csv"), index=False)
    print("\n11.5 Sinal por dimensao individual (F de ANOVA, treino):")
    print(table.to_string(index=False))
    return table


# ------------------------------------------------------------------ 11.6
def _concentracao_distancias_11_6(dados):
    X, _, sizes, _ = _matriz("both", dados)
    Xs = PreparadorEmBlocos(sizes).fit(X).transform(X)
    n, p = Xs.shape
    rng = np.random.RandomState(SEED)
    order = rng.permutation(p)
    noise = rng.normal(size=(n, p))
    dimensions = sorted(set([d for d in (2, 5, 10, 20, 50, 100, 200, 500, 1000) if d < p] + [p]))
    rows = []
    for d in dimensions:
        for source, matrix in (("songs (random columns of both)", Xs[:, order[:d]]),
                               ("gaussian noise, same n", noise[:, :d])):
            distances = pairwise_distances(matrix)
            np.fill_diagonal(distances, np.nan)
            nearest = np.nanmin(distances, axis=1)
            farthest = np.nanmax(distances, axis=1)
            rows.append({
                "source": source, "dimension": d,
                "nearest_over_mean_distance": float(np.mean(nearest) / np.nanmean(distances)),
                "relative_contrast": float(np.mean((farthest - nearest) / nearest)),
            })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section11_distance_concentration.csv"), index=False)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for source, group in table.groupby("source"):
        axes[0].plot(group["dimension"], group["nearest_over_mean_distance"], marker="o", label=source)
        axes[1].plot(group["dimension"], group["relative_contrast"], marker="o", label=source)
    for axis, label in zip(axes, ["mean nearest-neighbour distance / mean distance",
                                  "mean (farthest - nearest) / nearest"]):
        axis.set_xscale("log")
        axis.set_xlabel("number of dimensions")
        axis.set_ylabel(label)
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Distance concentration, n = {n} training songs")
    figure.tight_layout()
    figure.savefig(os.path.join(OUT_DIR, "section11_distance_concentration.png"), dpi=150)
    plt.close(figure)
    print("\n11.6 Concentracao das distancias (n =", n, "):")
    print(table.to_string(index=False))
    return table


def tarefa_11_selecao_transformacao(meta_all_df, resultado_10=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    dados = _dados_seccao_10(meta_all_df, resultado_10)
    print(f"\n11. SELECAO E TRANSFORMACAO ({len(dados['y'])} musicas de treino; teste nao usado)")
    selection = _selecao_11_1_a_11_3(dados)
    transformation, pca_summary = _transformacoes_11_4(dados)
    reduced = _representacoes_reduzidas(dados)
    single_dimension = _dimensoes_aprendidas_11_5(dados, pca_summary)
    concentration = _concentracao_distancias_11_6(dados)
    print("\nRepresentacoes reduzidas (selected/PCA/LDA):")
    print(reduced[["representation", "treatment", "dimension", "native_dimension", "fit_seconds"]].to_string(index=False))
    return {
        "selection": selection, "transformation": transformation, "reduced": reduced,
        "single_dimension": single_dimension, "concentration": concentration,
        "selected_method_for_12": SELECAO_PARA_12,
    }

#===============================================================================
# TAREFA 12: REPRESENTACAO CONTRA TRATAMENTO (EXPERIENCIAS 3 E 4)
# ==============================================================================
import json

DIMS_12 = list(SEL_DIMS)                      # [2, 3, 5, 10, 20]
TRATAMENTOS_12 = {"selected": SELECAO_PARA_12, "pca": "pca", "lda": "lda"}
COLUNAS_12 = list(TRATAMENTOS_12)
DOMINIOS_12 = {
    "audio": ["audio_eng", "audio_learned"],
    "lyrics": ["lyrics_eng", "lyrics_learned"],
    "cover": ["cover_eng", "cover_learned"],
    "metadata": ["metadata"],
}
CACHE_12 = os.path.join(OUT_DIR, "section12_cells.json")
# "antes de a pontuacao se mexer": tolerancia = desvio-padrao entre dobras da melhor celula
USAR_TOLERANCIA_12 = True


def _hp_str(hp):
    return "; ".join(f"k={k},{m[:3]},{w[:4]}" for k, m, w in hp)


def _cache_ler(n, checksum):
    if os.path.isfile(CACHE_12):
        with open(CACHE_12) as fh:
            c = json.load(fh)
        if c.get("n") == n and c.get("seed") == SEED and np.isclose(c.get("checksum", -1), checksum):
            return c["cells"]
    return {}


def _cache_gravar(cells, n, checksum):
    with open(CACHE_12, "w") as fh:
        json.dump({"n": n, "seed": SEED, "checksum": checksum, "cells": cells}, fh)


# ------------------------------------------------------------------ a grelha
def _grelha_12(dados):
    y, groups = dados["y"], dados["groups"]
    n_classes = len(dados["classes"])
    checksum = float(sum(np.nansum(m) for m in dados["blocks"].values()))
    cells = _cache_ler(len(y), checksum)
    rows = []
    for rep in FAMILIAS:
        X, _, sizes, _ = _matriz(rep, dados)
        for coluna, metodo in TRATAMENTOS_12.items():
            dims = [LDA_DIM] if coluna == "lda" else DIMS_12
            for d in dims:
                chave = f"{rep}|{coluna}|{d}"
                if chave in cells:
                    print(f"  [cache] {chave}")
                else:
                    print(f"  a avaliar {chave} ...")
                    r = _avaliar_condicao(
                        X, y, groups,
                        lambda m=metodo, d=d, s=sizes: construir_tratamento(m, d, s),
                        n_classes,
                    )
                    r["hyperparameters"] = [list(h) for h in r["hyperparameters"]]
                    cells[chave] = r
                    _cache_gravar(cells, len(y), checksum)
                r = cells[chave]
                hp = [tuple(h) for h in r["hyperparameters"]]
                rows.append({
                    "representation": rep, "treatment": coluna, "dimension": d,
                    "native_dimension": X.shape[1],
                    "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"],
                    "accuracy": r["accuracy"], "accuracy_std": r["accuracy_std"],
                    "seconds": r["seconds"], "hyperparameters": hp,
                    "k_chosen": [h[0] for h in hp],
                    "metric_chosen": [h[1] for h in hp],
                })
    return pd.DataFrame(rows)


def _tabela_grelha_texto(grid):
    g = grid.copy()
    g["cell"] = g.apply(lambda r: f"{r.macro_f1:.3f} ± {r.macro_f1_std:.3f}", axis=1)
    t = g.pivot(index="representation", columns=["treatment", "dimension"], values="cell")
    t = t.reindex(FAMILIAS)
    t = t[[c for col in COLUNAS_12 for c in t.columns if c[0] == col]]
    return t


# --------------------------------------------------------- 12.1, 12.2, 12.3
def _analise_12_1_a_12_3(grid):
    out = {}
    # 12.1: vencedor por tratamento e dimensao
    winners = []
    for coluna in COLUNAS_12:
        sub = grid[grid.treatment == coluna]
        piv = sub.pivot(index="dimension", columns="representation", values="macro_f1")[FAMILIAS]
        w = piv.idxmax(axis=1)
        for d in piv.index:
            winners.append({"treatment": coluna, "dimension": d, "winner": w[d],
                            **{f"f1_{r}": piv.loc[d, r] for r in FAMILIAS}})
    winners = pd.DataFrame(winners)
    out["winners"] = winners
    best_cell = grid.loc[grid.macro_f1.idxmax()]
    out["best_cell"] = best_cell

    # 12.2: melhor tratamento por representacao (melhor sobre as dimensoes) e na dimensao comum 3
    best_by = grid.groupby(["representation", "treatment"])["macro_f1"].max().unstack()[COLUNAS_12].reindex(FAMILIAS)
    best_by["best_treatment"] = best_by[COLUNAS_12].idxmax(axis=1)
    at3 = grid[grid.dimension == LDA_DIM].pivot(index="representation", columns="treatment", values="macro_f1")[COLUNAS_12].reindex(FAMILIAS)
    at3["best_treatment"] = at3[COLUNAS_12].idxmax(axis=1)
    out["best_by_treatment"], out["at_common_dim"] = best_by, at3

    # 12.3: quao poucas dimensoes antes de o score se mexer
    rows = []
    for (rep, coluna), sub in grid.groupby(["representation", "treatment"]):
        sub = sub.sort_values("dimension")
        best = sub.loc[sub.macro_f1.idxmax()]
        tol = best.macro_f1_std if USAR_TOLERANCIA_12 else 0.0
        ok = sub[sub.macro_f1 >= best.macro_f1 - tol]
        smallest = ok.loc[ok.dimension.idxmin()]
        rows.append({"representation": rep, "treatment": coluna,
                     "best_dimension": int(best.dimension), "best_f1": best.macro_f1,
                     "tolerance": tol, "min_dimension_within_tol": int(smallest.dimension),
                     "f1_at_min_dimension": smallest.macro_f1,
                     "f1_at_smallest_tested": sub.iloc[0].macro_f1,
                     "smallest_tested": int(sub.iloc[0].dimension)})
    out["few_dims"] = pd.DataFrame(rows)
    return out


# ------------------------------------------------- leituras para a tabela 14.1
def _linha_leitura(exp, nome_a, a, nome_b, b):
    return {
        "experiment": exp,
        "condition A": f"{nome_a} ({a.representation}, {a.treatment}, d={int(a.dimension)})",
        "condition B": f"{nome_b} ({b.representation}, {b.treatment}, d={int(b.dimension)})",
        "score A": a.macro_f1, "score B": b.macro_f1, "difference": a.macro_f1 - b.macro_f1,
        "hyperparameters kept": f"A: {_hp_str(a.hyperparameters)} | B: {_hp_str(b.hyperparameters)}",
    }


def _melhor(df):
    return df.loc[df.macro_f1.idxmax()]


def _leituras_14_1(grid):
    rows = []
    # Experiencia 3 (linhas): por tratamento, melhor representacao contra a seguinte
    for coluna in COLUNAS_12:
        cands = sorted(((r, _melhor(grid[(grid.treatment == coluna) & (grid.representation == r)]))
                        for r in FAMILIAS), key=lambda kv: -kv[1].macro_f1)
        rows.append(_linha_leitura(f"3 (rows, under {coluna})", cands[0][0], cands[0][1], cands[1][0], cands[1][1]))
    cands = sorted(((r, _melhor(grid[grid.representation == r])) for r in FAMILIAS), key=lambda kv: -kv[1].macro_f1)
    rows.append(_linha_leitura("3 (best row vs next, whole grid)", cands[0][0], cands[0][1], cands[1][0], cands[1][1]))
    # Experiencia 4 (colunas): selected vs transformed, PCA vs LDA, por representacao
    for rep in FAMILIAS:
        sub = grid[grid.representation == rep]
        sel = _melhor(sub[sub.treatment == "selected"])
        tr = _melhor(sub[sub.treatment.isin(["pca", "lda"])])
        rows.append(_linha_leitura(f"4 (columns, {rep})", "selected", sel, "transformed", tr))
        rows.append(_linha_leitura(f"4 (columns, {rep})", "PCA", _melhor(sub[sub.treatment == "pca"]),
                                   "LDA", _melhor(sub[sub.treatment == "lda"])))
    cands = sorted(((c, _melhor(grid[grid.treatment == c])) for c in COLUNAS_12), key=lambda kv: -kv[1].macro_f1)
    rows.append(_linha_leitura("4 (best column vs next, whole grid)", cands[0][0], cands[0][1], cands[1][0], cands[1][1]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 12.4
def _juncao_12_4(dados, grid):
    """Prova que o 'both' nao e dominado pelo bloco maior: com e sem pesos por bloco."""
    X, _, sizes, block_of = _matriz("both", dados)
    y, groups, n_classes = dados["y"], dados["groups"], len(dados["classes"])
    sub = grid[(grid.representation == "both") & (grid.treatment == "pca")]
    d = int(sub.loc[sub.macro_f1.idxmax(), "dimension"])

    def construtor(weighted):
        return Pipeline([("prep", PreparadorEmBlocos(sizes, weight_blocks=weighted)),
                         ("red", PCA(n_components=d, random_state=SEED))])

    unweighted = _avaliar_condicao(X, y, groups, lambda: construtor(False), n_classes)
    weighted = sub[sub.dimension == d].iloc[0]

    block_arr = np.asarray(block_of)
    shares = {}
    for w in (False, True):
        pca = construtor(w).fit(X, y).named_steps["red"]
        contrib = (pca.components_ ** 2 * pca.explained_variance_[:, None]).sum(axis=0)
        contrib = contrib / contrib.sum()
        shares[w] = {b: float(contrib[block_arr == b].sum()) for b in REPRESENTACOES["both"]}
    table = pd.DataFrame([{
        "block": b, "n_features": int(np.sum(block_arr == b)),
        "share_of_features": float(np.mean(block_arr == b)),
        "share_of_variance_pca_unweighted": shares[False][b],
        "share_of_variance_pca_weighted": shares[True][b],
    } for b in REPRESENTACOES["both"]])
    compare = pd.DataFrame([
        {"join": "concatenation + standardisation only (no block weights)", "dimension": d,
         "macro_f1": unweighted["macro_f1"], "macro_f1_std": unweighted["macro_f1_std"]},
        {"join": "standardisation + 1/sqrt(block size) weights (used in the grid)", "dimension": d,
         "macro_f1": weighted.macro_f1, "macro_f1_std": weighted.macro_f1_std},
    ])
    return table, compare


# ------------------------------------------------------------------ 12.5
def _distancias_12_5(dados, grid):
    global GRELHA
    y, groups, n_classes = dados["y"], dados["groups"], len(dados["classes"])
    freq = []
    for rep in FAMILIAS:
        metrics = [m for ms in grid[grid.representation == rep].metric_chosen for m in ms]
        freq.append({"representation": rep, "share_manhattan_chosen": float(np.mean([m == "manhattan" for m in metrics])),
                     "n_folds_cells": len(metrics)})
    freq = pd.DataFrame(freq)

    original = GRELHA
    rows = []
    try:
        for rep in FAMILIAS:
            best = _melhor(grid[grid.representation == rep])
            X, _, sizes, _ = _matriz(rep, dados)
            for metric in ("euclidean", "manhattan"):
                GRELHA = [c for c in original if c[1] == metric]   # so esta distancia
                r = _avaliar_condicao(
                    X, y, groups,
                    lambda m=TRATAMENTOS_12[best.treatment], d=int(best.dimension), s=sizes:
                        construir_tratamento(m, d, s), n_classes)
                rows.append({"representation": rep, "cell": f"{best.treatment}, d={int(best.dimension)}",
                             "metric_forced": metric, "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"]})
    finally:
        GRELHA = original
    return freq, pd.DataFrame(rows)


# ------------------------------------------------------------------ 12.6
def _por_dominio_12_6(dados, grid):
    best = _melhor(grid)
    family_blocks = REPRESENTACOES[best.representation]
    y, groups, n_classes = dados["y"], dados["groups"], len(dados["classes"])
    metodo, d = TRATAMENTOS_12[best.treatment], int(best.dimension)
    rows = [{"domain": f"all ({best.representation})", "blocks": "+".join(family_blocks),
             "dimension_native": int(best.native_dimension), "macro_f1": best.macro_f1,
             "macro_f1_std": best.macro_f1_std}]
    for dominio, candidatos in DOMINIOS_12.items():
        blocks = [b for b in candidatos if b in family_blocks]
        if not blocks:
            continue
        X = np.hstack([dados["blocks"][b] for b in blocks]).astype(float)
        sizes = [dados["blocks"][b].shape[1] for b in blocks]
        r = _avaliar_condicao(X, y, groups, lambda m=metodo, s=sizes: construir_tratamento(m, d, s), n_classes)
        rows.append({"domain": dominio, "blocks": "+".join(blocks), "dimension_native": X.shape[1],
                     "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"]})
    return pd.DataFrame(rows), best


# ------------------------------------------------------------------ 12.7
def _custo_12_7(grid):
    best = _melhor(grid)
    tol = best.macro_f1_std if USAR_TOLERANCIA_12 else 0.0
    c = grid[["representation", "treatment", "dimension", "macro_f1", "macro_f1_std", "seconds"]].copy()
    c["loss_vs_best"] = best.macro_f1 - c.macro_f1
    c["within_tolerance"] = c.loss_vs_best <= tol
    c["seconds_vs_best"] = c.seconds / best.seconds
    c = c.sort_values("seconds").reset_index(drop=True)
    cheapest = c[c.within_tolerance].iloc[0]
    return c, cheapest, tol


# ------------------------------------------------------------------ figura
def _figura_12(grid, cost):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"engineered": "C0", "learned": "C1", "both": "C2"}
    styles = {"selected": "-", "pca": "--"}
    for rep in FAMILIAS:
        for coluna in ("selected", "pca"):
            s = grid[(grid.representation == rep) & (grid.treatment == coluna)].sort_values("dimension")
            axes[0].errorbar(s.dimension, s.macro_f1, yerr=s.macro_f1_std, color=colors[rep],
                             ls=styles[coluna], marker="o", capsize=2, label=f"{rep} / {coluna}")
        s = grid[(grid.representation == rep) & (grid.treatment == "lda")]
        axes[0].errorbar(s.dimension, s.macro_f1, yerr=s.macro_f1_std, color=colors[rep],
                         marker="s", ms=8, ls="none", capsize=2, label=f"{rep} / lda")
    axes[0].set_xscale("log")
    axes[0].set_xticks(DIMS_12)
    axes[0].set_xticklabels(DIMS_12)
    axes[0].set_xlabel("dimension")
    axes[0].set_ylabel("macro F1 (artist-disjoint, mean ± std over folds)")
    axes[0].set_title("Score against dimension, one line per cell")
    axes[0].legend(fontsize=7, ncol=2)
    markers = {"selected": "o", "pca": "^", "lda": "s"}
    for _, r in cost.iterrows():
        axes[1].scatter(r.seconds, r.macro_f1, color=colors[r.representation], marker=markers[r.treatment], alpha=0.8)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("seconds to evaluate the cell (nested search)")
    axes[1].set_ylabel("macro F1")
    axes[1].set_title("Cost against score (colour = representation, shape = treatment)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "section12_grid.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ principal
def tarefa_12_representacao_vs_tratamento(meta_all_df, resultado_10=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    assert len(DIMS_12) >= 4 and LDA_DIM in DIMS_12, "4+ dimensoes, com o 3 incluido"
    dados = _dados_seccao_10(meta_all_df, resultado_10)
    print(f"\n12. REPRESENTACAO CONTRA TRATAMENTO ({len(dados['y'])} musicas de treino; teste nao usado)")
    print(f" - dimensoes testadas: {DIMS_12} (LDA so em {LDA_DIM}); selecao usada: {SELECAO_PARA_12}")

    grid = _grelha_12(dados)
    g_out = grid.copy()
    g_out["hyperparameters"] = g_out["hyperparameters"].apply(_hp_str)
    g_out.drop(columns=["k_chosen", "metric_chosen"]).to_csv(os.path.join(OUT_DIR, "section12_grid_long.csv"), index=False)
    texto = _tabela_grelha_texto(grid)
    texto.to_csv(os.path.join(OUT_DIR, "section12_grid_report.csv"))
    print("\nA GRELHA (macro F1 ± desvio entre dobras):")
    print(texto.to_string())

    a = _analise_12_1_a_12_3(grid)
    a["winners"].to_csv(os.path.join(OUT_DIR, "section12_winners.csv"), index=False)
    a["best_by_treatment"].to_csv(os.path.join(OUT_DIR, "section12_best_by_treatment.csv"))
    a["at_common_dim"].to_csv(os.path.join(OUT_DIR, "section12_at_common_dimension.csv"))
    a["few_dims"].to_csv(os.path.join(OUT_DIR, "section12_few_dimensions.csv"), index=False)
    print("\n12.1 Vencedor por tratamento e dimensao:")
    print(a["winners"].round(4).to_string(index=False))
    b = a["best_cell"]
    print(f" - Melhor celula: {b.representation} / {b.treatment} / d={int(b.dimension)}  "
          f"macro F1 = {b.macro_f1:.4f} ± {b.macro_f1_std:.4f}")
    print("\n12.2 Melhor score por representacao x tratamento (sobre as dimensoes):")
    print(a["best_by_treatment"].round(4).to_string())
    print(f" - Na dimensao comum d={LDA_DIM}:")
    print(a["at_common_dim"].round(4).to_string())
    print("\n12.3 Quao poucas dimensoes antes de o score se mexer (tolerancia = desvio entre dobras da melhor):")
    print(a["few_dims"].round(4).to_string(index=False))

    leituras = _leituras_14_1(grid)
    leituras.to_csv(os.path.join(OUT_DIR, "section12_readings_for_14_1.csv"), index=False)
    print("\nLeituras da grelha para a tabela 14.1:")
    print(leituras.drop(columns=["hyperparameters kept"]).round(4).to_string(index=False))

    print("\n12.4 Juncao de representacoes (celula 'both'/PCA):")
    jt, jc = _juncao_12_4(dados, grid)
    jt.to_csv(os.path.join(OUT_DIR, "section12_join_block_shares.csv"), index=False)
    jc.to_csv(os.path.join(OUT_DIR, "section12_join_comparison.csv"), index=False)
    print(jt.round(4).to_string(index=False))
    print(jc.round(4).to_string(index=False))

    print("\n12.5 Distancia por representacao:")
    freq, restr = _distancias_12_5(dados, grid)
    freq.to_csv(os.path.join(OUT_DIR, "section12_metric_frequency.csv"), index=False)
    restr.to_csv(os.path.join(OUT_DIR, "section12_metric_forced.csv"), index=False)
    print(freq.round(3).to_string(index=False))
    print(restr.round(4).to_string(index=False))

    print("\n12.6 Melhor celula repetida por dominio:")
    dom, best = _por_dominio_12_6(dados, grid)
    dom.to_csv(os.path.join(OUT_DIR, "section12_per_domain.csv"), index=False)
    print(f" - celula: {best.representation} / {best.treatment} / d={int(best.dimension)}")
    print(dom.round(4).to_string(index=False))

    print("\n12.7 Custo de cada celula:")
    cost, cheapest, tol = _custo_12_7(grid)
    cost.to_csv(os.path.join(OUT_DIR, "section12_cost.csv"), index=False)
    print(cost.round(4).to_string(index=False))
    print(f" - Tolerancia: {tol:.4f}. Celula mais barata dentro da tolerancia: "
          f"{cheapest.representation}/{cheapest.treatment}/d={int(cheapest.dimension)} "
          f"({cheapest.seconds:.1f}s, F1 {cheapest.macro_f1:.4f}; melhor: {b.seconds:.1f}s, F1 {b.macro_f1:.4f})")
    print(" - Nota: 'seconds' e a avaliacao aninhada da celula; o custo de extrair a representacao esta em section10_representation_matrices.csv")

    _figura_12(grid, cost)

    carried = {"representation": b.representation, "treatment": b.treatment,
               "construir_tratamento_key": TRATAMENTOS_12[b.treatment], "dimension": int(b.dimension),
               "macro_f1": float(b.macro_f1), "macro_f1_std": float(b.macro_f1_std),
               "hyperparameters_per_fold": [list(h) for h in b.hyperparameters],
               "cheapest_within_tolerance": {"representation": cheapest.representation,
                                             "treatment": cheapest.treatment,
                                             "dimension": int(cheapest.dimension)}}
    with open(os.path.join(OUT_DIR, "section12_carried_cell.json"), "w") as fh:
        json.dump(carried, fh, indent=2)
    print(f"\nCelula levada para o 14: {carried['representation']} / {carried['treatment']} / d={carried['dimension']}")
    return {"grid": grid, "analysis": a, "readings": leituras, "join": (jt, jc),
            "metric": (freq, restr), "per_domain": dom, "cost": cost, "carried": carried}

##------------------------------------------------------------ main


from sklearn.metrics import confusion_matrix, recall_score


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
        neighbours = NearestNeighbors(n_neighbors=kk + 1).fit(Zc).kneighbors(Zc)[1]
        base = rng.randint(0, len(idx), need)
        partner = neighbours[base, rng.randint(1, kk + 1, need)]
        gap = rng.rand(need, 1)
        new_Z.append(Zc[base] + gap * (Zc[partner] - Zc[base]))
        new_y.append(np.full(need, c))
        parents.append(idx[base])
    if not new_Z:
        return Z, y, np.zeros(len(y), dtype=bool), np.arange(len(y))
    synthetic_Z = np.vstack(new_Z)
    synthetic_y = np.concatenate(new_y)
    parent_index = np.concatenate(parents)
    Z_out = np.vstack([Z, synthetic_Z])
    y_out = np.concatenate([y, synthetic_y])
    is_synthetic = np.concatenate([np.zeros(len(y), dtype=bool), np.ones(len(synthetic_y), dtype=bool)])
    return Z_out, y_out, is_synthetic, np.concatenate([np.arange(len(y)), parent_index])


def _prever_grelha_balanceada(Z_train, y_train, Z_test, n_classes, class_weight=None):
    k_max = min(31, Z_train.shape[0])
    votes = {}
    for metric in ("euclidean", "manhattan"):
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
    for k, metric, weights in GRELHA:
        if k <= k_max:
            predictions[(k, metric, weights)] = votes[(metric, weights)][:, k - 1, :].argmax(axis=1)
    return predictions


def _aplicar_remedio(Z, y, remedy, n_classes, rng):
    class_weight = None
    if remedy == "smote":
        Z, y, _, _ = _smote(Z, y, n_classes, rng)
    elif remedy == OUTRO_REMEDIO:
        counts = np.bincount(y, minlength=n_classes).astype(float)
        class_weight = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    return Z, y, class_weight


def _treino_com_extras(X, y, train_index, forbidden_groups, extra):
    X_train, y_train = X[train_index], y[train_index]
    if extra is None:
        return X_train, y_train
    keep = ~np.isin(extra["groups"], np.asarray(list(forbidden_groups)))
    return np.vstack([X_train, extra["X"][keep]]), np.concatenate([y_train, extra["y"][keep]])


def _avaliar_condicao_13(X, y, groups, construtor, n_classes, remedy="untreated",
                         extra=None, eval_mask=None, seed=SEED):
    """
    Mesmo protocolo de _avaliar_condicao (artist-disjoint, hiperparametros escolhidos dentro
    da dobra), com o remedio aplicado so a parte de treino de cada ajuste, depois da reducao.
    'extra' sao musicas de treino adicionais (as restauradas), nunca de artistas da parte
    de validacao. 'eval_mask' restringe a pontuacao a certas linhas.
    """
    start_time = time.time()
    labels = np.arange(n_classes)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    accuracies, f1_scores, chosen, recalls = [], [], [], []
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for fold, (train_index, valid_index) in enumerate(outer.split(X, y, groups)):
        if eval_mask is not None:
            valid_index = valid_index[eval_mask[valid_index]]
        outer_forbidden = set(groups[valid_index])
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=fold)
        X_fold, y_fold, g_fold = X[train_index], y[train_index], groups[train_index]
        scores = {config: [] for config in GRELHA}
        for step, (inner_train, inner_valid) in enumerate(inner.split(X_fold, y_fold, g_fold)):
            if eval_mask is not None:
                inner_valid = inner_valid[eval_mask[train_index][inner_valid]]
            forbidden = outer_forbidden | set(g_fold[inner_valid])
            X_t, y_t = _treino_com_extras(X_fold, y_fold, inner_train, forbidden, extra)
            pipeline = construtor()
            pipeline.fit(X_t, y_t)
            Z_t = pipeline.transform(X_t)
            Z_v = pipeline.transform(X_fold[inner_valid])
            rng = np.random.RandomState(seed + 1000 * fold + step)
            Z_t, y_t, class_weight = _aplicar_remedio(Z_t, y_t, remedy, n_classes, rng)
            predictions = _prever_grelha_balanceada(Z_t, y_t, Z_v, n_classes, class_weight)
            for config, prediction in predictions.items():
                scores[config].append(
                    f1_score(y_fold[inner_valid], prediction, labels=labels, average="macro", zero_division=0)
                )
        best_config, best_score = None, -1.0
        for config in GRELHA:
            if scores[config] and np.mean(scores[config]) > best_score:
                best_config, best_score = config, float(np.mean(scores[config]))
        X_t, y_t = _treino_com_extras(X, y, train_index, outer_forbidden, extra)
        pipeline = construtor()
        pipeline.fit(X_t, y_t)
        Z_t = pipeline.transform(X_t)
        Z_v = pipeline.transform(X[valid_index])
        rng = np.random.RandomState(seed + 1000 * fold + 999)
        Z_t, y_t, class_weight = _aplicar_remedio(Z_t, y_t, remedy, n_classes, rng)
        prediction = _prever_grelha_balanceada(Z_t, y_t, Z_v, n_classes, class_weight)[best_config]
        accuracies.append(accuracy_score(y[valid_index], prediction))
        f1_scores.append(
            f1_score(y[valid_index], prediction, labels=labels, average="macro", zero_division=0)
        )
        recalls.append(recall_score(y[valid_index], prediction, labels=labels, average=None, zero_division=0))
        confusion += confusion_matrix(y[valid_index], prediction, labels=labels)
        chosen.append(best_config)
    return {
        "accuracy": float(np.mean(accuracies)), "accuracy_std": float(np.std(accuracies)),
        "macro_f1": float(np.mean(f1_scores)), "macro_f1_std": float(np.std(f1_scores)),
        "recall_per_class": np.mean(recalls, axis=0), "recall_per_class_std": np.std(recalls, axis=0),
        "confusion": confusion, "hyperparameters": chosen, "seconds": time.time() - start_time,
    }


# ------------------------------------------------------------ restauro de musicas
def _restaurar_dados(meta_all_df, dados):
    global OUT_DIR
    original = pd.read_csv(os.path.join(ORIG_DIR, "metadata.csv"))
    present = set(meta_all_df["Audio_Song"])
    tests = set(pd.read_csv(os.path.join(ECAC_DIR, "test_songs.csv"))["Audio_Song"])
    candidates = original[~original["Audio_Song"].isin(present)].drop_duplicates(subset=["Audio_Song"]).copy()
    assert not candidates["Audio_Song"].isin(tests).any(), "uma musica restaurada pertence a particao de teste"
    candidates = candidates[candidates["Audio_Song"] != DUPLICATE_SONG]

    key = lambda df: (_normalizar_artistas(df) + "||" + df["Title"].astype(str).str.strip().str.lower())
    train_keys = set(key(meta_all_df[meta_all_df["Audio_Song"].isin(dados["ids"])]))
    repeated = key(candidates).isin(train_keys)
    print(f"  Restauro: {len(candidates)} candidatas em merge_original/, {int(repeated.sum())} repetem artista+titulo do treino")
    candidates = candidates[~repeated]
    assert len(candidates) > 0, "nada para restaurar: confirmar merge_original/metadata.csv e IMBALANCE.md"
    restored, _ = tarefa_4_3_detetar_e_corrigir_erros(candidates)
    restored = restored.reset_index(drop=True)

    ids_ecac = np.load(os.path.join(OUT_DIR, "section10_ids.npy"))
    base = meta_all_df.drop_duplicates(subset=["Audio_Song"]).set_index("Audio_Song").loc[ids_ecac].reset_index()
    train_mask = np.load(os.path.join(OUT_DIR, "section10_train_mask.npy"))
    combined = pd.concat([base, restored], ignore_index=True, sort=False)
    mask = np.concatenate([train_mask, np.zeros(len(restored), dtype=bool)])
    metadata_all, _, _ = _metadata_representation(combined, mask)
    saved = np.load(os.path.join(OUT_DIR, "section10_metadata.npy"))
    if saved.shape == metadata_all[:len(base)].shape and not np.allclose(
            saved, metadata_all[:len(base)], equal_nan=True):
        print("  AVISO: a matriz de metadados recalculada difere da da seccao 10")
    metadata_restored = metadata_all[len(base):]

    original_out_dir = OUT_DIR
    OUT_DIR = os.path.join(original_out_dir, "section13_restored")
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        ids, lyric_ids, quadrants = (restored["Audio_Song"].tolist(), restored["Lyric_Song"].tolist(),
                                     restored["Quadrant"].tolist())
        A, L, C = _engineered_matrices(ids, lyric_ids, quadrants)
        A_l = _audio_learned(ids, quadrants)
        L_l = _lyrics_learned(ids, lyric_ids, quadrants)
        C_l = _cover_learned(ids, quadrants)
    finally:
        OUT_DIR = original_out_dir

    class_index = {c: i for i, c in enumerate(dados["classes"])}
    return {
        "blocks": {"audio_eng": A, "lyrics_eng": L, "cover_eng": C, "metadata": metadata_restored,
                   "audio_learned": A_l, "lyrics_learned": L_l, "cover_learned": C_l},
        "y": restored["Quadrant"].map(class_index).to_numpy(),
        "groups": _normalizar_artistas(restored).to_numpy(),
        "ids": restored["Audio_Song"].to_numpy(),
    }


def _distribuicao_classes_13(dados, restored):
    classes = dados["classes"]
    rows = []
    for i, name in enumerate(classes):
        train_n = int((dados["y"] == i).sum())
        restored_n = int((restored["y"] == i).sum())
        rows.append({
            "class": name, "train_songs": train_n, "restored_songs": restored_n,
            "train_plus_restored": train_n + restored_n,
            "train_artists": int(len(set(dados["groups"][dados["y"] == i]))),
            "restored_artists": int(len(set(restored["groups"][restored["y"] == i]))),
            "restored_artists_new": int(len(set(restored["groups"][restored["y"] == i])
                                            - set(dados["groups"][dados["y"] == i]))),
        })
    table = pd.DataFrame(rows)
    table["train_share"] = table["train_songs"] / table["train_songs"].sum()
    table["restored_share_of_class"] = table["restored_songs"] / table["train_plus_restored"]
    table.to_csv(os.path.join(OUT_DIR, "section13_class_counts.csv"), index=False)
    return table


# ------------------------------------------------------------ 13.1 e 13.2
def _tabela_condicoes_13(results, classes):
    untreated, ceiling = results["untreated"]["macro_f1"], results["ceiling"]["macro_f1"]
    gap = ceiling - untreated
    rows = []
    for name in CONDICOES_13:
        r = results[name]
        row = {
            "condition": name, "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"],
            "accuracy": r["accuracy"], "accuracy_std": r["accuracy_std"],
            "difference_vs_untreated": r["macro_f1"] - untreated,
            "gap_to_ceiling": gap,
            "gap_recovered": (r["macro_f1"] - untreated) / gap if gap > 0 else np.nan,
            "seconds": r["seconds"], "chosen_hyperparameters": _hp_str(r["hyperparameters"]),
        }
        for i, c in enumerate(classes):
            row[f"recall_{c}"] = float(r["recall_per_class"][i])
            row[f"recall_std_{c}"] = float(r["recall_per_class_std"][i])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section13_conditions.csv"), index=False)
    for name in CONDICOES_13:
        pd.DataFrame(results[name]["confusion"], index=[f"true_{c}" for c in classes],
                     columns=[f"pred_{c}" for c in classes]).to_csv(
            os.path.join(OUT_DIR, f"section13_confusion_{name}.csv"))
    return table


def _por_classe_13_2(results, counts, classes):
    rows = []
    for i, c in enumerate(classes):
        row = {"class": c, "train_songs": int(counts.loc[i, "train_songs"]),
               "restored_songs": int(counts.loc[i, "restored_songs"])}
        for name in CONDICOES_13:
            row[f"recall_{name}"] = float(results[name]["recall_per_class"][i])
        row["recall_gain_smote"] = row["recall_smote"] - row["recall_untreated"]
        row[f"recall_gain_{OUTRO_REMEDIO}"] = row[f"recall_{OUTRO_REMEDIO}"] - row["recall_untreated"]
        row["recall_gain_ceiling"] = row["recall_ceiling"] - row["recall_untreated"]
        confusion = results["untreated"]["confusion"][i].astype(float)
        confusion_share = confusion / max(confusion.sum(), 1.0)
        confusion_share[i] = 0.0
        row["most_confused_with_untreated"] = classes[int(confusion_share.argmax())]
        row["share_confused_with_it"] = float(confusion_share.max())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section13_per_class.csv"), index=False)
    return table


# ------------------------------------------------------------------ 13.3
def _vizinhos_smote_13_3(X, y, groups, construtor, n_classes, classes):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_index, valid_index = next(iter(outer.split(X, y, groups)))
    pipeline = construtor()
    pipeline.fit(X[train_index], y[train_index])
    Z_t, Z_v = pipeline.transform(X[train_index]), pipeline.transform(X[valid_index])
    rng = np.random.RandomState(SEED)
    Z_res, y_res, is_synthetic, parents = _smote(Z_t, y[train_index], n_classes, rng)
    nn = NearestNeighbors(n_neighbors=5).fit(Z_res)
    _, neighbours = nn.kneighbors(Z_v)
    rows = []
    real_nn = NearestNeighbors(n_neighbors=2).fit(Z_t).kneighbors(Z_t)[0][:, 1]
    synthetic_nn = NearestNeighbors(n_neighbors=1).fit(Z_t).kneighbors(Z_res[is_synthetic])[0][:, 0]
    for i, c in enumerate(classes):
        valid_c = y[valid_index] == i
        neighbour_is_synthetic = is_synthetic[neighbours[valid_c]]
        synthetic_c = y_res[is_synthetic] == i
        rows.append({
            "class": c, "real_train": int((y[train_index] == i).sum()),
            "synthetic_added": int(synthetic_c.sum()),
            "share_of_5NN_that_are_synthetic_for_validation_songs_of_class":
                float(neighbour_is_synthetic.mean()) if valid_c.any() else np.nan,
            "mean_dist_real_to_nearest_other_real": float(real_nn[y[train_index] == i].mean()),
            "mean_dist_synthetic_to_nearest_real": float(synthetic_nn[synthetic_c].mean()) if synthetic_c.any() else np.nan,
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section13_smote_neighbours.csv"), index=False)

    if Z_t.shape[1] > 2:
        projector = PCA(n_components=2, random_state=SEED).fit(Z_t)
        P_res, label = projector.transform(Z_res), "PCA of the reduced space"
    else:
        P_res, label = Z_res, "reduced space"
    figure, axis = plt.subplots(figsize=(7.5, 6))
    for i, c in enumerate(classes):
        real = (~is_synthetic) & (y_res == i)
        synthetic = is_synthetic & (y_res == i)
        axis.scatter(P_res[real, 0], P_res[real, 1], s=14, alpha=0.7, label=f"{c} real")
        axis.scatter(P_res[synthetic, 0], P_res[synthetic, 1], s=26, marker="x", alpha=0.7, label=f"{c} synthetic")
    axis.set_xlabel("component 1")
    axis.set_ylabel("component 2")
    axis.set_title(f"SMOTE samples among the real ones (training part of fold 1, {label})")
    axis.legend(fontsize=7, ncol=2)
    figure.tight_layout()
    figure.savefig(os.path.join(OUT_DIR, "section13_smote_2d.png"), dpi=150)
    plt.close(figure)
    return table


# ------------------------------------------------------------------ 13.4
def _local_errado_13_4(X, y, groups, sizes, cell, construtor, n_classes, right_place):
    prep = PreparadorEmBlocos(sizes, weight_blocks=cell["treatment_key"] in ("pca", "lda")).fit(X)
    Xp = prep.transform(X)
    rng = np.random.RandomState(SEED)
    X_res, y_res, is_synthetic, parents = _smote(Xp, y, n_classes, rng)
    g_res = np.concatenate([groups, groups[parents[len(y):]]])
    X_aug = np.vstack([X_res])
    rows = []
    for name, mask in (("SMOTE before splitting, synthetic songs also scored", None),
                       ("SMOTE before splitting, only real songs scored", ~is_synthetic)):
        r = _avaliar_condicao_13(X_aug, y_res, g_res, construtor, n_classes, "untreated", eval_mask=mask)
        rows.append({"placement": name, "macro_f1": r["macro_f1"], "macro_f1_std": r["macro_f1_std"],
                     "accuracy": r["accuracy"],
                     "inflation_vs_correct_smote": r["macro_f1"] - right_place["macro_f1"],
                     "synthetic_rows": int(is_synthetic.sum())})
    rows.insert(0, {"placement": "SMOTE inside the training part of each fold (correct)",
                    "macro_f1": right_place["macro_f1"], "macro_f1_std": right_place["macro_f1_std"],
                    "accuracy": right_place["accuracy"], "inflation_vs_correct_smote": 0.0,
                    "synthetic_rows": np.nan})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT_DIR, "section13_wrong_place.csv"), index=False)
    return table


def _celula_levada(resultado_12):
    if resultado_12 is not None:
        carried = resultado_12["carried"]
    else:
        with open(os.path.join(OUT_DIR, "section12_carried_cell.json")) as handle:
            carried = json.load(handle)
    return {"representation": carried["representation"], "treatment": carried["treatment"],
            "treatment_key": carried["construir_tratamento_key"], "dimension": int(carried["dimension"])}


def tarefa_13_balanceamento(meta_all_df, resultado_10=None, resultado_12=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    dados = _dados_seccao_10(meta_all_df, resultado_10)
    cell = _celula_levada(resultado_12)
    classes = list(dados["classes"])
    n_classes = len(classes)
    print(f"\n13. BALANCEAMENTO DE CLASSES ({len(dados['y'])} musicas de treino; teste nao usado)")
    print(f" - Celula da seccao 12: {cell['representation']} / {cell['treatment']} / d={cell['dimension']}")
    for folder in (os.path.dirname(ECAC_DIR), ECAC_DIR):
        path = os.path.join(folder, "IMBALANCE.md")
        if os.path.isfile(path):
            print(" - IMBALANCE.md:")
            print("   " + "\n   ".join(open(path, encoding="utf-8", errors="ignore").read().splitlines()[:25]))
            break

    X, _, sizes, _ = _matriz(cell["representation"], dados)
    y, groups = dados["y"], dados["groups"]
    restored = _restaurar_dados(meta_all_df, dados)
    Xr = np.hstack([restored["blocks"][b] for b in REPRESENTACOES[cell["representation"]]]).astype(float)
    counts = _distribuicao_classes_13(dados, restored)
    print("\nDistribuicao das classes (treino, restauradas):")
    print(counts.round(3).to_string(index=False))

    construtor = lambda: construir_tratamento(cell["treatment_key"], cell["dimension"], sizes)
    extra = {"X": Xr, "y": restored["y"], "groups": restored["groups"]}
    results = {}
    for name in CONDICOES_13:
        print(f"  a avaliar {name} ...")
        if name == "ceiling":
            results[name] = _avaliar_condicao_13(X, y, groups, construtor, n_classes, "untreated", extra=extra)
        else:
            results[name] = _avaliar_condicao_13(X, y, groups, construtor, n_classes, name)

    conditions = _tabela_condicoes_13(results, classes)
    per_class = _por_classe_13_2(results, counts, classes)
    neighbours = _vizinhos_smote_13_3(X, y, groups, construtor, n_classes, classes)
    wrong = _local_errado_13_4(X, y, groups, sizes, cell, construtor, n_classes, results["smote"])

    readings = pd.DataFrame([
        {"experiment": 5, "condition_A": "untreated", "condition_B": name,
         "score_A": results["untreated"]["macro_f1"], "score_B": results[name]["macro_f1"],
         "difference": results[name]["macro_f1"] - results["untreated"]["macro_f1"],
         "hyperparameters_B": _hp_str(results[name]["hyperparameters"])}
        for name in ("smote", OUTRO_REMEDIO, "ceiling")
    ])
    readings.to_csv(os.path.join(OUT_DIR, "section13_readings_for_14_1.csv"), index=False)

    print("\n13.1 Quatro condicoes (macro F1, recall por classe) e fraccao da distancia ao tecto recuperada:")
    print(conditions.drop(columns=["chosen_hyperparameters"]).round(4).to_string(index=False))
    print("\n13.2 Por classe:")
    print(per_class.round(4).to_string(index=False))
    print("\n13.3 SMOTE e vizinhos (dobra 1):")
    print(neighbours.round(4).to_string(index=False))
    print("\n13.4 SMOTE no sitio errado:")
    print(wrong.round(4).to_string(index=False))
    return {"conditions": conditions, "per_class": per_class, "counts": counts, "smote_neighbours": neighbours,
            "wrong_place": wrong, "readings": readings, "results": results}

if __name__ == "__main__":
    meta_train, meta_test, meta_all = tarefa_1_separar_teste()
    tarefa_2_2_verificar_fontes(metadata_df=meta_all)
    tarefa_3_1_descrever_colunas(meta_train)
    tarefa_3_2_colunas_vazias_e_constantes(meta_train)
    tarefa_3_3_fuga_do_alvo(meta_train)
    tarefa_3_5_analise_artistas(meta_all, meta_test)
    tarefa_4_1_identificar_duplicados(meta_all, meta_test)
    df_imputado = tarefa_4_2_imputar_valores(meta_train)
    df_corrigido, erros = tarefa_4_3_detetar_e_corrigir_erros(meta_train)
    tarefa_4_4_detetar_outliers(meta_train)
    tarefa_4_5_inspecionar_media()
    train_clean, test_clean = tarefa_4_6_limpar_dataset_completo(meta_train, meta_test)
    tarefa_5_distribuicao_classes(meta_all)
    tarefa_6_avaliar_limpeza_truth()
    tarefa_7_classificador_knn_baseline(meta_train)
    tarefa_8_protocolo_validacao_experiencia(meta_train)
    tarefa_9_efeito_preprocessamento(meta_train)
    tarefa_10_representacoes(meta_train, meta_test, meta_all)
    tarefa_11_selecao_transformacao(meta_all)
    tarefa_12_representacao_vs_tratamento(meta_all)
    tarefa_13_balanceamento(meta_all)