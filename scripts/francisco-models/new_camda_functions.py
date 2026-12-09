#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Funciones para el pipeline de predicción de fenotipo (resistente / susceptible):

    1. Carga de datos ............ get_data2
    2. Filtrado .................. sparse_fileter, make_label, available_combinations
    3. Representación ............ get_tfidf, get_factorization, transforms2, transforms_test2,
                                   cv_fold_representations, saved_representation_status,
                                   saved_representation_ok, save_sample_list
    4. Respuesta y partición ..... get_y_ordinal, split_stratified_into_train_val_test, make_cv_folds
    5. Entrenamiento ............. get_models_param_grid, cv_grid_search, train_and_save_binary_models,
                                   search_params_binary

Orden sin fuga de información (ver Model_maker.py):
    filtrar -> split train/test (sobre conteos) -> folds sobre train
    -> TF-IDF+SVD/NMF ajustados DENTRO de cada fold -> grid search CV
    -> TF-IDF+SVD/NMF con todo train -> reajuste final -> test solo con transform
    6. Evaluación ................ results_report_phenotype, evaluate_models
    Utilidades ................... save_pickle_model, load_from_pickle

Basado en camda_functions_2026.py (autor original: victor) y en las funciones
de modelos_fenotipo_space.ipynb, sin duplicados.
"""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

from sklearn import metrics
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, ParameterGrid
from sklearn.metrics import get_scorer
from sklearn.base import clone
from joblib import Parallel, delayed
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD, NMF


# Columna de metadata de la que se toma la etiqueta de fenotipo (resistant /
# susceptible / intermediate). Todas las funciones usan esta constante.
PHENOTYPE_COL = "adjusted_phenotype"


# ==========================================================================
# Utilidades: guardar / cargar objetos con pickle
# ==========================================================================

def save_pickle_model(model_obj, file_path, model_name):
    """
    Guarda cualquier objeto de Python (modelo, transformador, etc.) en un
    archivo pickle.

    Parameters
    ----------
    model_obj : objeto a guardar.
    file_path : str, carpeta destino.
    model_name : str, nombre del archivo (p. ej. 'svd_erythromycin.pkl').
    """
    pkl_name = os.path.join(file_path, model_name)
    with open(pkl_name, 'wb') as file:
        pickle.dump(model_obj, file)


def load_from_pickle(file_path, model_name):
    """
    Carga un objeto guardado previamente con save_pickle_model.

    Parameters
    ----------
    file_path : str, carpeta donde está el archivo.
    model_name : str, nombre del archivo .pkl.

    Returns
    -------
    El objeto guardado.
    """
    pkl_name = os.path.join(file_path, model_name)
    with open(pkl_name, 'rb') as file:
        fact_model = pickle.load(file)

    return fact_model


# ==========================================================================
# 1. Carga de datos
# ==========================================================================

def get_data2(data_path='/files2/camda2026/data/'):
    """
    Lee los datos del pangenoma CAMDA 2026 desde una carpeta local del servidor.

    Parameters
    ----------
    data_path : str
        Carpeta que contiene 'pangenome.npz' y 'pangenome.metadata.csv'.

    Returns
    -------
    metadata : pd.DataFrame
        Una fila por muestra (genoma + antibiótico), indexada por 'accession'.
        OJO: el índice tiene valores repetidos, porque el mismo genoma aparece
        una vez por cada antibiótico con el que se probó.
    counts : numpy NpzFile
        Componentes de la matriz sparse de conteos ('data', 'indices',
        'indptr', 'shape'). La fila i corresponde a la fila i de metadata.
        Los arreglos se leen del disco hasta que se usan.
    """
    data_file = os.path.join(data_path, 'pangenome.npz')
    meta_file = os.path.join(data_path, 'pangenome.metadata.csv')

    # metadata
    metadata = pd.read_csv(meta_file, low_memory=False, index_col=0)
    # counts
    counts = np.load(data_file)
    return metadata, counts


# ==========================================================================
# 2. Filtrado por antibiótico y género
# ==========================================================================

def available_combinations(metadata, intermediate='resistant', drop_test=True):
    """
    Muestra cuántas muestras hay por combinación antibiótico / género, con el
    mismo criterio que usa sparse_fileter. Sirve para elegir qué modelos
    tiene sentido entrenar. No modifica metadata.

    Parameters
    ----------
    metadata : pd.DataFrame (salida de get_data2).
    intermediate : 'resistant' o 'drop'
        'resistant' -> cuenta las 'intermediate' como resistentes.
        'drop'      -> no las cuenta.
    drop_test : bool, si True no cuenta las filas con 'test' en 'dataset'.

    Returns
    -------
    pd.DataFrame con columnas antibiotic, gtdb_genus, n, resistant, susceptible,
    ordenado de mayor a menor n.
    """
    # mismo criterio que sparse_fileter (no modifica metadata)
    if drop_test:
        metadata = metadata[~metadata["dataset"].str.contains("test", na=False)]

    # trabajar sobre una copia de la columna, nunca sobre la tabla original
    fenotipo = _recode_intermediate(metadata[PHENOTYPE_COL], intermediate)

    # tabla de conteos por fenotipo RECODIFICADO para cada antibiótico/género (los NaN se ignoran)
    tabla = (metadata[["antibiotic", "gtdb_genus"]].assign(fenotipo=fenotipo)
             .groupby(["antibiotic", "gtdb_genus", "fenotipo"]).size()
             .unstack(fill_value=0))
    tabla.columns.name = None
    tabla.insert(0, "n", tabla.sum(axis=1))
    return tabla.sort_values("n", ascending=False).reset_index()


def _recode_intermediate(phenotype, intermediate='resistant'):
    """
    Devuelve una COPIA de la columna de fenotipo (PHENOTYPE_COL) con las muestras
    'intermediate' recodificadas ('resistant') o marcadas como NaN para descartarlas ('drop').
    """
    if intermediate not in ("resistant", "drop"):
        raise ValueError("intermediate debe ser 'resistant' o 'drop'.")
    nuevo = "resistant" if intermediate == "resistant" else np.nan
    return phenotype.replace("intermediate", nuevo)


def make_label(antibiotic, genus=None):
    """
    Construye la etiqueta con la que se nombran los archivos de un modelo.

    Ejemplos: make_label('erythromycin', 'Streptococcus') -> 'erythromycin_Streptococcus'
              make_label('erythromycin')                  -> 'erythromycin'
    """
    return antibiotic if genus is None else f"{antibiotic}_{genus}"


def sparse_fileter(counts, metadata, antibiotic, genus=None, intermediate='resistant', drop_test=True):
    """
    Filtra metadata y matriz de conteos para quedarse con UN antibiótico y,
    opcionalmente, UN género.

    Uso:
        # solo antibiótico
        md, X = sparse_fileter(counts, metadata, antibiotic='erythromycin')
        # antibiótico + género
        md, X = sparse_fileter(counts, metadata, antibiotic='erythromycin',
                               genus='Streptococcus')

    Parameters
    ----------
    counts : NpzFile o dict con 'data', 'indices', 'indptr', 'shape'
        Matriz de conteos (salida de get_data2).
    metadata : pd.DataFrame
        Metadata alineada fila por fila con counts.
    antibiotic : str
        Valor de la columna 'antibiotic' a conservar.
    genus : str o None, default=None
        Valor de la columna 'gtdb_genus' a conservar. None = no filtrar por género.
    intermediate : 'resistant' (default) o 'drop'
        Qué hacer con las muestras 'intermediate' de la columna PHENOTYPE_COL
        ('adjusted_phenotype'):
        'resistant' -> se cuentan como resistentes (problema binario).
        'drop'      -> se eliminan.
        El cambio se hace sobre una copia; metadata NO se modifica.
        Las muestras sin fenotipo (NaN) se eliminan siempre.
    drop_test : bool, default=True
        Si True elimina las filas cuya columna 'dataset' contiene 'test'
        (p. ej. 'c25_test', 'c25_train c25_test'). False = conservarlas.

    Returns
    -------
    metadata_filtered : pd.DataFrame
        Copia filtrada. 'adjusted_phenotype' ya viene recodificada (solo
        resistant / susceptible) y 'adjusted_phenotype_original' conserva el
        valor original. La columna 'phenotype' no se toca.
    counts_filtered : csr_matrix
        Misma cantidad de filas y mismo orden que metadata_filtered.
    """
    # Máscara booleana POR POSICIÓN. No se usa el índice 'accession' porque
    # está repetido (un genoma aparece una vez por antibiótico) y filtrar por
    # nombre traería filas de otros antibióticos.
    mask = metadata["antibiotic"] == antibiotic
    if genus is not None:
        mask &= metadata["gtdb_genus"] == genus
    # RESTRICCIÓN TEST: excluye las filas con 'test' en la columna dataset
    # (incluye etiquetas combinadas como 'c25_train c25_test'). Para entrenar
    # con ellas, llama con drop_test=False o borra estas dos líneas.
    if drop_test:
        mask &= ~metadata["dataset"].str.contains("test", na=False)
    # fenotipo recodificado (copia; la tabla original no se toca)
    fenotipo = _recode_intermediate(metadata[PHENOTYPE_COL], intermediate)
    # muestras sin fenotipo (o 'intermediate' con 'drop') no sirven para entrenar ni evaluar
    mask &= fenotipo.notna()
    mask = mask.to_numpy()

    if not mask.any():
        generos = sorted(metadata.loc[metadata["antibiotic"] == antibiotic, "gtdb_genus"].dropna().unique())
        raise ValueError(f"No hay muestras para antibiotic='{antibiotic}', genus='{genus}'. "
                         f"Géneros disponibles para ese antibiótico: {generos}")

    # Reconstruir matriz sparse desde el npz
    counts_matrix = csr_matrix(
        (counts["data"], counts["indices"], counts["indptr"]),
        shape=tuple(counts["shape"])
    )
    if counts_matrix.shape[0] != len(metadata):
        raise ValueError(f"counts tiene {counts_matrix.shape[0]} filas y metadata {len(metadata)}; "
                         "no están alineados.")

    # Filtrar filas (mismas posiciones en metadata y en la matriz)
    rows_to_keep = np.where(mask)[0]
    metadata_filtered = metadata.iloc[rows_to_keep].copy()
    metadata_filtered[f"{PHENOTYPE_COL}_original"] = metadata_filtered[PHENOTYPE_COL]
    metadata_filtered[PHENOTYPE_COL] = fenotipo.iloc[rows_to_keep].to_numpy()
    counts_filtered = counts_matrix[rows_to_keep]

    # La etiqueta final solo debe tener resistant / susceptible (sin intermedios ni NaN)
    etiquetas = set(metadata_filtered[PHENOTYPE_COL].unique())
    if not etiquetas <= {"resistant", "susceptible"}:
        raise ValueError(f"Etiquetas inesperadas en {PHENOTYPE_COL}: {etiquetas}")

    # Con un solo antibiótico cada genoma debería aparecer una vez; si no,
    # el mismo genoma podría caer en train y en test a la vez.
    n_rep = metadata_filtered.index.duplicated().sum()
    if n_rep:
        warnings.warn(f"{n_rep} accessions repetidos tras el filtrado ({antibiotic}, {genus}).")

    return metadata_filtered, counts_filtered


# ==========================================================================
# 3. Representación: TF-IDF + factorización (SVD / NMF)
# ==========================================================================

def _row_index(amr_count, index=None):
    """
    Decide el índice de filas de las matrices reducidas (amr_lsa / amr_nmf).
    Prioridad: el `index` dado -> amr_count.index (DataFrame) -> None (0..n-1).
    Verifica que el índice tenga tantas filas como la matriz.
    """
    if index is None:
        return amr_count.index if hasattr(amr_count, "index") else None
    if len(index) != amr_count.shape[0]:
        raise ValueError(f"index tiene {len(index)} elementos y la matriz {amr_count.shape[0]} filas.")
    return index


def _nonzero_columns(X):
    """
    Posiciones de las columnas (genes) que tienen al menos un valor distinto
    de cero en X. Las demás no aportan nada a TF-IDF ni a SVD/NMF.
    """
    X = csr_matrix(X)
    return np.flatnonzero(np.bincount(X.indices, minlength=X.shape[1]) > 0)


def save_sample_list(index, fact_path, data_label, n_comp, models=("tfidf", "svd", "nmf"),
                     drop_empty_cols=True):
    """
    Guarda en <fact_path>/samples_<data_label>.txt con qué se ajustaron
    TF-IDF/SVD/NMF, para poder decidir después si se pueden reutilizar:

        n_comp=<n>
        models=tfidf,svd[,nmf]
        cols=nonzero | cols=all
        <accession 1>
        <accession 2>
        ...

    Son solo nombres de muestras (unos KB), no ocupa espacio relevante.
    """
    with open(os.path.join(fact_path, f"samples_{data_label}.txt"), "w") as f:
        f.write(f"n_comp={n_comp}\nmodels={','.join(models)}\n"
                f"cols={'nonzero' if drop_empty_cols else 'all'}\n"
                + "\n".join(map(str, index)) + "\n")


def saved_representation_status(fact_path, data_label, index, n_comp):
    """
    Qué modelos guardados (tfidf, svd, nmf) se pueden reutilizar.

    Devuelve el conjunto de modelos registrados en samples_<data_label>.txt
    cuyo .pkl existe, SOLO si el archivo registra el mismo n_comp y
    exactamente los mismos accessions (mismo orden) que `index` (los de TRAIN).
    Si no coinciden, o no hay registro, devuelve un conjunto vacío.

    Ejemplos: {"tfidf", "svd"} -> se reutilizan TF-IDF y SVD; si se pide NMF
    solo se ajusta NMF. {"tfidf", "svd", "nmf"} -> no hay que ajustar nada.
    (Acepta también registros antiguos sin la línea 'cols=': todas las columnas.)
    """
    archivo = os.path.join(fact_path, f"samples_{data_label}.txt")
    if not os.path.exists(archivo):
        return set()
    with open(archivo) as f:
        lineas = f.read().split()
    if len(lineas) < 2 or lineas[0] != f"n_comp={n_comp}" or not lineas[1].startswith("models="):
        return set()
    resto = lineas[2:]
    cols_mode = "all"
    if resto and resto[0].startswith("cols="):
        cols_mode = resto[0][len("cols="):]
        resto = resto[1:]
    if resto != [str(i) for i in index]:
        return set()
    if cols_mode == "nonzero" and not os.path.exists(os.path.join(fact_path, f"cols_{data_label}.npy")):
        return set()
    registrados = lineas[1][len("models="):].split(",")
    disponibles = {m for m in registrados if os.path.exists(os.path.join(fact_path, f"{m}_{data_label}.pkl"))}
    # TF-IDF y SVD van juntos: sin alguno de ellos no se reutiliza nada
    return disponibles if {"tfidf", "svd"} <= disponibles else set()


def saved_representation_ok(fact_path, data_label, index, n_comp, nmf=True):
    """
    True si se pueden reutilizar TODOS los modelos necesarios (TF-IDF, SVD y,
    si nmf=True, NMF). Ver saved_representation_status.
    """
    requeridos = {"tfidf", "svd"} | ({"nmf"} if nmf else set())
    return requeridos <= saved_representation_status(fact_path, data_label, index, n_comp)


def get_tfidf(data):
    """
    Ajusta y transforma una matriz de conteos usando TF-IDF.

    Parameters
    ----------
    data : csr_matrix o pd.DataFrame
        Matriz de conteos.

    Returns
    -------
    tfidf_transformer : TfidfTransformer
        Transformador TF-IDF ajustado.
    X_tfidf : csr_matrix
        Matriz TF-IDF en formato sparse.
    """
    tfidf_transformer = TfidfTransformer()

    # ajustar modelo
    tfidf_transformer.fit(data)

    # transformar
    X_tfidf = tfidf_transformer.transform(data)

    # IMPORTANTE:
    # NO usar .toarray()

    return tfidf_transformer, X_tfidf


def get_factorization(data, n_comp=100, nmf=True):
    """
    Ajusta un modelo de reducción de dimensión sobre la matriz (sparse o densa).

    Parameters
    ----------
    data : matriz de entrada (conteos o TF-IDF).
    n_comp : int, número de componentes.
    nmf : bool
        True  -> NMF (factorización no negativa; puede tardar mucho).
        False -> TruncatedSVD (LSA).

    Returns
    -------
    fact_model : modelo ajustado (usar fact_model.transform(X)).
    """
    # random_state fijo: mismos componentes en cada corrida (reproducible)
    if nmf == False:
        fact_model = TruncatedSVD(n_components=n_comp, random_state=42)
        fact_model.fit(data)
    else:
        fact_model = NMF(n_components=n_comp, init=None, max_iter=12000, random_state=42)
        fact_model.fit(data)

    return fact_model


def transforms2(amr_count,
                data_label,
                only_counts=False,
                exist_fact=False,
                exist_vect=False,
                fact_path=os.getcwd(),
                n_comp=100,
                index=None,
                nmf=True,
                exist_nmf=None,
                drop_empty_cols=True):
    """
    Realiza transformaciones TF-IDF + reducción dimensional (SVD y, si
    nmf=True, NMF) sobre una matriz de conteos AMR, y guarda los modelos
    ajustados en fact_path como tfidf_<label>.pkl, svd_<label>.pkl y
    nmf_<label>.pkl (o svd_count_/nmf_count_ si only_counts=True).

    IMPORTANTE: para evitar fuga de información, llamar SOLO con los datos de
    entrenamiento; el test se transforma después con transforms_test2.

    La función está optimizada para trabajar con matrices sparse
    (`csr_matrix`) sin densificarlas innecesariamente.

    Parameters
    ----------
    amr_count : csr_matrix o pd.DataFrame
        Matriz de conteos AMR.
    data_label : str
        Etiqueta usada para guardar/cargar modelos.
    only_counts : bool, default=False
        Si True, omite TF-IDF y trabaja directamente con los conteos.
    exist_fact : bool, default=False
        Si True, carga el SVD guardado en lugar de ajustarlo.
    exist_vect : bool, default=False
        Si True, carga el TF-IDF guardado (y la lista de columnas). Si es
        False se reajusta todo (TF-IDF, SVD y NMF), porque dependen de él.
    fact_path : str
        Ruta donde guardar/cargar modelos.
    n_comp : int, default=100
        Número de componentes para SVD y NMF.
    index : array-like o None
        Índice para las filas de amr_lsa / amr_nmf; normalmente los accessions
        de las muestras, para que X y Y queden con el mismo índice. Si es None
        se usa amr_count.index (si es DataFrame) o 0..n-1 (si es matriz sparse).
        Si se da, al ajustar algo se actualiza samples_<label>.txt.
    nmf : bool, default=True
        Si False no se ajusta ni se aplica NMF (mucho más rápido) y amr_nmf es None.
    exist_nmf : bool o None
        Si True, carga el NMF guardado; si False lo ajusta (aunque TF-IDF y
        SVD se carguen: así añadir NMF después no recalcula TF-IDF+SVD).
        None = igual que exist_fact.
    drop_empty_cols : bool, default=True
        Solo pipeline TF-IDF. Si True, al ajustar se descartan los genes que
        son cero en todas las muestras de amr_count; las columnas conservadas
        se guardan en cols_<label>.npy y se aplican igual al test. Reduce
        mucho el tamaño y el tiempo de SVD/NMF.

    Returns
    -------
    if only_counts=False:
        X_tfidf : sparse matrix (solo con las columnas conservadas)
        tfidf_vect : TfidfTransformer
        amr_lsa : pd.DataFrame  (muestras x n_comp, SVD)
        amr_nmf : pd.DataFrame  (muestras x n_comp, NMF) o None si nmf=False

    if only_counts=True:
        amr_count : original input
        amr_lsa : pd.DataFrame
        amr_nmf : pd.DataFrame o None si nmf=False
    """
    if not os.path.exists(fact_path):
        os.makedirs(fact_path)

    prefix = '' if not only_counts else 'count_'
    if not exist_vect:          # sin TF-IDF guardado, todo lo demás debe reajustarse
        exist_fact = False
        exist_nmf = False
    if exist_nmf is None:
        exist_nmf = exist_fact
    ajustado_algo = not (exist_vect and exist_fact and (exist_nmf or not nmf))

    # ------------------------------------------------------
    # Matriz de entrada a la factorización: TF-IDF o conteos
    # ------------------------------------------------------
    if not only_counts:
        cols_file = os.path.join(fact_path, f"cols_{data_label}.npy")
        if not exist_vect:
            # Columnas a conservar (solo se decide con estos datos, es decir, train)
            if drop_empty_cols:
                cols = _nonzero_columns(amr_count)
                np.save(cols_file, cols)
                print(f"columnas conservadas: {len(cols)} de {amr_count.shape[1]}")
            else:
                cols = None
                if os.path.exists(cols_file):
                    os.remove(cols_file)   # no dejar una lista vieja que se aplicaría al test
            X_in = amr_count[:, cols] if cols is not None else amr_count
            tfidf_vect, X_tfidf = get_tfidf(X_in)
            save_pickle_model(tfidf_vect, fact_path, f'tfidf_{data_label}.pkl')
            print("tfidf hecho")
        else:
            cols = np.load(cols_file) if os.path.exists(cols_file) else None
            X_in = amr_count[:, cols] if cols is not None else amr_count
            tfidf_vect = load_from_pickle(fact_path, f'tfidf_{data_label}.pkl')
            # IMPORTANTE:
            # NO usar .toarray()
            X_tfidf = tfidf_vect.transform(X_in)
        datos = X_tfidf
    else:
        datos = amr_count

    # ------------------------------------------------------
    # SVD: cargar o ajustar
    # ------------------------------------------------------
    if exist_fact:
        svd_fact = load_from_pickle(fact_path, f'svd_{prefix}{data_label}.pkl')
    else:
        print("inicia svd")
        svd_fact = get_factorization(data=datos, n_comp=n_comp, nmf=False)
        save_pickle_model(svd_fact, fact_path, f'svd_{prefix}{data_label}.pkl')
        print("terminó svd")

    # ------------------------------------------------------
    # NMF (opcional): cargar o ajustar, independiente del SVD
    # ------------------------------------------------------
    nmf_fact = None
    if nmf:
        if exist_nmf:
            nmf_fact = load_from_pickle(fact_path, f'nmf_{prefix}{data_label}.pkl')
        else:
            print("inicia nmf")
            nmf_fact = get_factorization(data=datos, n_comp=n_comp, nmf=True)
            save_pickle_model(nmf_fact, fact_path, f'nmf_{prefix}{data_label}.pkl')
            print("terminó nmf")

    # Se escribe AL FINAL: si el proceso se corta antes, no queda marcado como
    # completo. Solo se reescribe si se ajustó algo nuevo.
    if index is not None and not only_counts and ajustado_algo:
        modelos = ["tfidf", "svd"] + (["nmf"] if nmf else [])
        save_sample_list(index, fact_path, data_label, n_comp, models=modelos,
                         drop_empty_cols=cols is not None)

    # ------------------------------------------------------
    # Aplicar transformaciones (solo los resultados reducidos se vuelven DataFrame)
    # ------------------------------------------------------
    print("amr inicia")
    idx = _row_index(amr_count, index)
    amr_lsa = pd.DataFrame(svd_fact.transform(datos), index=idx)
    amr_nmf = pd.DataFrame(nmf_fact.transform(datos), index=idx) if nmf else None

    if not only_counts:
        return X_tfidf, tfidf_vect, amr_lsa, amr_nmf
    return amr_count, amr_lsa, amr_nmf


def transforms_test2(amr_count, data_label, only_counts=False, fact_path=os.getcwd(), index=None, nmf=True):
    """
    Aplica a datos nuevos (p. ej. el conjunto de prueba) los modelos
    TF-IDF / SVD / NMF guardados por transforms2. NO reajusta nada: solo
    transform, así el test no influye en la representación. Si en el ajuste
    se descartaron columnas vacías (cols_<label>.npy), se descartan las mismas.
    Trabaja con la matriz sparse sin densificarla.

    Parameters
    ----------
    amr_count : csr_matrix, conteos de las muestras nuevas (mismas columnas).
    data_label : str, la misma etiqueta usada en transforms2.
    only_counts : bool, True si los modelos se ajustaron sin TF-IDF.
    fact_path : str, carpeta donde están los .pkl.
    index : array-like o None, índice para las filas (ver transforms2).
    nmf : bool, si False no se carga ni se aplica NMF (amr_nmf = None).

    Returns
    -------
    the_data : matriz TF-IDF sparse (o los conteos si only_counts=True)
    amr_lsa  : pd.DataFrame
    amr_nmf  : pd.DataFrame o None
    """
    prefix = 'count_' if only_counts else ''

    svd_fact = load_from_pickle(fact_path, f'svd_{prefix}{data_label}.pkl')
    nmf_fact = load_from_pickle(fact_path, f'nmf_{prefix}{data_label}.pkl') if nmf else None

    if only_counts:
        the_data = amr_count
    else:
        cols_file = os.path.join(fact_path, f"cols_{data_label}.npy")
        X_in = amr_count[:, np.load(cols_file)] if os.path.exists(cols_file) else amr_count
        tfidf_vect = load_from_pickle(fact_path, f'tfidf_{data_label}.pkl')
        # IMPORTANTE:
        # NO usar .toarray()
        the_data = tfidf_vect.transform(X_in)

    idx = _row_index(amr_count, index)
    amr_lsa = pd.DataFrame(svd_fact.transform(the_data), index=idx)
    amr_nmf = pd.DataFrame(nmf_fact.transform(the_data), index=idx) if nmf else None

    return the_data, amr_lsa, amr_nmf


def cv_fold_representations(X_counts, folds, n_comp=100, nmf=True, index=None,
                            cache_dir=None, data_label=None, drop_empty_cols=True):
    """
    Representación TF-IDF + SVD (+ NMF) DENTRO de cada fold del cross validation.

    Para cada fold (train_k, val_k) ajusta TF-IDF y SVD/NMF SOLO con train_k y
    transforma train_k y val_k. Así la parte de validación nunca influye en la
    transformación con la que se evalúa (equivale a meter TF-IDF + SVD/NMF +
    clasificador en un Pipeline dentro de GridSearchCV, pero ajustando la
    transformación una sola vez por fold en lugar de una vez por combinación
    de hiperparámetros). Con drop_empty_cols=True se descartan, en cada fold,
    los genes que son cero en todo train_k.

    Los modelos de cada fold se descartan; solo se conservan las matrices
    reducidas (muestras x n_comp, pequeñas). Si se da cache_dir, cada fold se
    guarda en <cache_dir>/cvfold<k>_<data_label>.npz (unos cientos de KB) junto
    con los accessions y n_comp, y se reutiliza si coinciden exactamente. Si
    el fold guardado tiene SVD pero no NMF y se pide NMF, solo se ajusta el NMF
    (el TF-IDF del fold se recalcula, es rápido) y se añade al .npz.

    Parameters
    ----------
    X_counts : csr_matrix, conteos de TRAIN (sin el test).
    folds : lista de (idx_train_k, idx_val_k), posiciones dentro de X_counts
            (salida de make_cv_folds).
    n_comp : int, componentes de SVD y NMF.
    nmf : bool, si False solo se calcula SVD.
    index : array-like o None, accessions de las filas de X_counts.
    cache_dir, data_label : opcionales, para guardar / reutilizar cada fold.
    drop_empty_cols : bool, descartar genes vacíos en el train de cada fold.

    Returns
    -------
    lista (un elemento por fold) de dicts:
        {"train_idx": idx_train_k, "val_idx": idx_val_k,
         "lsa": (Z_train_k, Z_val_k), "nmf": (Z_train_k, Z_val_k) o ausente}
    """
    index = np.asarray(_row_index(X_counts, index) if index is not None else np.arange(X_counts.shape[0])).astype(str)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    def _tfidf_fold(tr, va, drop):
        """TF-IDF ajustado con train_k (y columnas no vacías de train_k si drop)."""
        Xtr, Xva = X_counts[tr], X_counts[va]
        if drop:
            cols = _nonzero_columns(Xtr)
            Xtr, Xva = Xtr[:, cols], Xva[:, cols]
        tfidf_k, T_tr = get_tfidf(Xtr)
        return T_tr, tfidf_k.transform(Xva)

    resultado = []
    for k, (tr, va) in enumerate(folds, start=1):
        fold = {"train_idx": tr, "val_idx": va}
        cache = os.path.join(cache_dir, f"cvfold{k}_{data_label}.npz") if cache_dir else None

        # ¿Hay un fold guardado con las mismas muestras y n_comp?
        guardado = None
        if cache and os.path.exists(cache):
            z = dict(np.load(cache, allow_pickle=False))
            if (int(z["n_comp"]) == n_comp and np.array_equal(z["acc_train"], index[tr])
                    and np.array_equal(z["acc_val"], index[va])):
                guardado = z

        if guardado is not None:
            # los folds antiguos no registran 'drop_cols': se ajustaron con todas las columnas
            drop_k = bool(guardado.get("drop_cols", False))
            fold["lsa"] = (guardado["lsa_train"], guardado["lsa_val"])
            if nmf and bool(guardado["has_nmf"]):
                fold["nmf"] = (guardado["nmf_train"], guardado["nmf_val"])
                print(f"fold {k}: SVD y NMF reutilizados de {cache}")
            elif nmf:
                print(f"fold {k}: SVD reutilizado; ajustando solo NMF")
                T_tr, T_va = _tfidf_fold(tr, va, drop_k)
                nmf_k = get_factorization(T_tr, n_comp=n_comp, nmf=True)
                fold["nmf"] = (nmf_k.transform(T_tr), nmf_k.transform(T_va))
                del nmf_k, T_tr, T_va
                guardado.update(has_nmf=True, nmf_train=fold["nmf"][0], nmf_val=fold["nmf"][1])
                np.savez(cache, **guardado)
            else:
                print(f"fold {k}: SVD reutilizado de {cache}")
            resultado.append(fold)
            continue

        # Ajustar SOLO con la parte de entrenamiento del fold
        print(f"fold {k}: ajustando TF-IDF + SVD{' + NMF' if nmf else ''} con {len(tr)} muestras")
        T_tr, T_va = _tfidf_fold(tr, va, drop_empty_cols)

        svd_k = get_factorization(T_tr, n_comp=n_comp, nmf=False)
        fold["lsa"] = (svd_k.transform(T_tr), svd_k.transform(T_va))
        del svd_k

        if nmf:
            nmf_k = get_factorization(T_tr, n_comp=n_comp, nmf=True)
            fold["nmf"] = (nmf_k.transform(T_tr), nmf_k.transform(T_va))
            del nmf_k
        del T_tr, T_va

        if cache:
            extra = {"nmf_train": fold["nmf"][0], "nmf_val": fold["nmf"][1]} if nmf else {}
            np.savez(cache, n_comp=n_comp, has_nmf=nmf, drop_cols=drop_empty_cols,
                     acc_train=index[tr], acc_val=index[va],
                     lsa_train=fold["lsa"][0], lsa_val=fold["lsa"][1], **extra)
        resultado.append(fold)

    return resultado


# ==========================================================================
# 4. Respuesta y partición de datos
# ==========================================================================

def get_y_ordinal(metadata, ordinal=True):
    """
    Extrae la variable respuesta de la metadata.

    Parameters
    ----------
    metadata : pd.DataFrame (ya filtrada).
    ordinal : bool
        False -> devuelve la columna PHENOTYPE_COL ('adjusted_phenotype'),
                 ya recodificada por sparse_fileter (resistant / susceptible).
        True  -> devuelve el MIC recategorizado ('adjusted_mic') codificado
                 como clases ordinales, junto con el LabelEncoder.

    Returns
    -------
    ordinal=False : Y (pd.Series)
    ordinal=True  : (Y, le) donde Y es un DataFrame con columnas
                    MIC, MIC_recat, MIC_str, MIC_cat y le el LabelEncoder.
    """
    if ordinal == True:
        # MIC recategorizado, es decir, se juntan algunos valores, sobre todo de concentraciones pequeñas
        str_mic = [str(val) for val in metadata['adjusted_mic']]

        # categorización de la respuesta
        le = LabelEncoder()
        le.fit(str_mic)
        y_cat = le.transform(str_mic)

        Y = pd.DataFrame({'MIC': metadata['mic'], 'MIC_recat': metadata['adjusted_mic'],
                          'MIC_str': str_mic, 'MIC_cat': y_cat})

        return Y, le
    else:
        Y = metadata[PHENOTYPE_COL]
    return Y


def split_stratified_into_train_val_test(X, y, frac_train=0.6, frac_val=0.15, frac_test=0.25, std=True,
                                         two_subsets=False, random_state=None):
    """
    Divide los datos en entrenamiento / validación / prueba, estratificando
    por y (cada subconjunto conserva la proporción de clases).

    Uso típico (solo train/test 80/20, sin estandarizar):
        X_train, y_train, _, _, X_test, y_test, class_w, _ = \
            split_stratified_into_train_val_test(X, Y, .80, 0, .20, std=False,
                                                 two_subsets=True, random_state=42)

    Parameters
    ----------
    X : DataFrame o array de covariables.
    y : Series o array de respuestas.
    frac_train, frac_val, frac_test : float
        Proporciones de cada subconjunto; deben sumar 1.0.
    std : bool
        Si True estandariza (StandardScaler ajustado en train+val).
    two_subsets : bool
        Si True no se separa validación (x_val, y_val = None).
    random_state : int o None, semilla para train_test_split.

    Returns
    -------
    x_train, y_train, x_val, y_val, x_test, y_test, class_w, scaler
        class_w son pesos 'balanced' por clase (para datos desbalanceados);
        scaler es None si std=False.
    """
    if round(frac_train + frac_val + frac_test, 10) != 1.0:
        raise ValueError('fractions %f, %f, %f do not add up to 1.0' %
                         (frac_train, frac_val, frac_test))

    # Separar prueba (test) del resto (temp = train + val)
    x_temp, x_test, y_temp, y_test = train_test_split(X, y, stratify=y, test_size=(1.0 - (frac_train + frac_val)),
                                                      random_state=random_state)
    scaler = None
    if std:
        # estandarizar con parámetros de train+val y aplicarlos a test
        scaler = StandardScaler()
        x_temp = scaler.fit_transform(x_temp)
        x_test = scaler.transform(x_test)

    # pesos por clase para desbalance
    # (https://scikit-learn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html)
    class_w = compute_class_weight('balanced', classes=np.unique(y_temp), y=y_temp)

    if two_subsets:
        x_train = x_temp
        y_train = y_temp
        x_val = None
        y_val = None
    else:
        # Separar validación del conjunto temp
        relative_frac_val = frac_val / (frac_train + frac_val)
        x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, stratify=y_temp,
                                                          test_size=relative_frac_val, random_state=random_state)

    return x_train, y_train, x_val, y_val, x_test, y_test, class_w, scaler


def make_cv_folds(y, n_splits=5, random_state=42):
    """
    Define de forma explícita los folds del cross validation.

    Usa StratifiedKFold con shuffle=True y semilla fija: cada fold conserva la
    proporción de resistentes / susceptibles, las muestras se mezclan antes de
    repartirse (no dependen del orden de las filas) y los folds son siempre
    los mismos para todos los clasificadores, para SVD y NMF, y entre corridas.

    Parameters
    ----------
    y : etiquetas de TRAIN.
    n_splits : int, número de folds.
    random_state : int, semilla.

    Returns
    -------
    lista de n_splits tuplas (idx_train_k, idx_val_k) con posiciones (0..n-1).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(np.zeros(len(y)), np.asarray(y)))


# ==========================================================================
# 5. Entrenamiento de modelos de fenotipo
# ==========================================================================

def get_models_param_grid():
    """
    Clasificadores a entrenar y su rejilla de hiperparámetros.

    Returns
    -------
    dict {nombre: (clasificador_sin_ajustar, param_grid)}
    """
    return {
        "RandomForest": (
            RandomForestClassifier(random_state=42),
            {"n_estimators": [50, 100, 200],
             "max_depth": [None, 10, 20],
             "min_samples_split": [2, 5, 10]}
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"n_neighbors": [3, 5, 7],
             "weights": ["uniform", "distance"]}
        ),
        "LogisticRegression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"C": [0.01, 0.1, 1, 10],
             "solver": ["liblinear", "lbfgs"]}
        ),
        "SVC": (
            SVC(probability=True, random_state=42),
            {"C": [0.1, 1, 10],
             "kernel": ["linear", "rbf"],
             "gamma": ["scale", "auto"]}
        ),
        "LASSO": (
            LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000, random_state=42),
            {"C": [0.01, 0.1, 1, 10, 100],   # fuerza de regularización
             "solver": ["liblinear", "saga"]  # solvers que soportan L1
             }
        ),
    }


def search_params_binary(clf, X, y, param_grid, cv=None, scoring='accuracy', n_jobs=-1):
    """
    Busca los mejores hiperparámetros con GridSearchCV sobre una matriz X YA
    transformada (la transformación no se repite por fold). Para el pipeline
    sin fuga de información usar cv_grid_search con cv_fold_representations.

    cv : None -> StratifiedKFold(5, shuffle=True, random_state=42); o un int,
         un objeto de sklearn o una lista de folds (make_cv_folds).

    Returns
    -------
    best_model : clasificador reajustado con los mejores parámetros en todo X.
    best_params : dict con los mejores parámetros.
    best_score : float, score promedio de CV de esos parámetros.
    """
    if cv is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=clf,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs
    )

    grid_search.fit(X, y)
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    return best_model, best_params, best_score


def _score_one(clf, params, Z_tr, y_tr, Z_va, y_va, scorer):
    """Ajusta una copia de clf con params en el train del fold y la evalúa en su validación."""
    modelo = clone(clf).set_params(**params)
    modelo.fit(Z_tr, y_tr)
    return scorer(modelo, Z_va, y_va)


def cv_grid_search(clf, param_grid, fold_features, rep, y_train, scoring='accuracy', n_jobs=-1):
    """
    Grid search con cross validation sobre representaciones calculadas DENTRO
    de cada fold (salida de cv_fold_representations).

    Para cada combinación de hiperparámetros entrena en Z_train_k y evalúa en
    Z_val_k para cada fold k, y promedia. Elige la combinación con mayor score
    promedio (mismo criterio que GridSearchCV).

    Parameters
    ----------
    clf : clasificador sin ajustar.
    param_grid : dict de listas de hiperparámetros.
    fold_features : salida de cv_fold_representations.
    rep : 'lsa' o 'nmf', qué representación usar.
    y_train : etiquetas de TRAIN (posiciones iguales a las de los folds).
    scoring : métrica de sklearn (p. ej. 'accuracy', 'balanced_accuracy', 'f1_macro').
    n_jobs : núcleos para evaluar combinaciones/folds en paralelo.

    Returns
    -------
    best_params : dict
    best_mean, best_std : score promedio y desviación entre folds de best_params
    tabla : pd.DataFrame con el score de cada combinación en cada fold
    """
    y_train = np.asarray(y_train)
    scorer = get_scorer(scoring)
    combos = list(ParameterGrid(param_grid))

    tareas = [(i, k) for i in range(len(combos)) for k in range(len(fold_features))]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_score_one)(clf, combos[i],
                            fold_features[k][rep][0], y_train[fold_features[k]["train_idx"]],
                            fold_features[k][rep][1], y_train[fold_features[k]["val_idx"]],
                            scorer)
        for i, k in tareas)

    # tabla combinación x fold
    matriz = np.full((len(combos), len(fold_features)), np.nan)
    for (i, k), s in zip(tareas, scores):
        matriz[i, k] = s
    tabla = pd.DataFrame(matriz, columns=[f"fold{k + 1}" for k in range(len(fold_features))])
    tabla.insert(0, "params", [str(c) for c in combos])
    tabla["mean"] = matriz.mean(axis=1)
    tabla["std"] = matriz.std(axis=1)

    mejor = int(np.argmax(tabla["mean"].to_numpy()))
    return combos[mejor], float(tabla["mean"].iloc[mejor]), float(tabla["std"].iloc[mejor]), tabla


def train_and_save_binary_models(X_train, y_train, label_file, fold_features, rep,
                                 output_dir="modelos_fenotipo", params_dir=None,
                                 scoring='accuracy', n_jobs=-1):
    """
    Entrena 5 clasificadores (ver get_models_param_grid) con grid search y
    cross validation sin fuga de información, y guarda el mejor de cada uno.

    1. Elige hiperparámetros con cv_grid_search sobre fold_features (la
       representación se ajustó dentro de cada fold).
    2. Reajusta el clasificador con esos hiperparámetros en TODO X_train
       (representación ajustada con todo train).

    Archivos generados:
        <output_dir>/<Modelo>_<label_file>.pkl              un pickle por modelo
        <params_dir>/parametros_optimos_<label_file>.txt     mejores parámetros y score CV
        <params_dir>/cv_resultados_<label_file>.csv          score de cada combinación en cada fold

    Parameters
    ----------
    X_train : matriz reducida de TODO train (DataFrame de transforms2, rep elegida).
    y_train : etiquetas de train (mismo orden que X_train y que los folds).
    label_file : str, etiqueta para nombrar los archivos.
    fold_features : salida de cv_fold_representations.
    rep : 'lsa' o 'nmf' (debe coincidir con X_train).
    output_dir : str, carpeta para los modelos .pkl.
    params_dir : str o None, carpeta para txt/csv de CV (None = output_dir).
    scoring : str, métrica para elegir hiperparámetros.
    n_jobs : int, núcleos para el grid search.

    Returns
    -------
    lista de dicts {"Modelo", "Mejores parámetros", "CV mean", "CV std"}.
    """
    os.makedirs(output_dir, exist_ok=True)
    params_dir = params_dir or output_dir
    os.makedirs(params_dir, exist_ok=True)

    resultados, tablas = [], []

    for nombre, (modelo, param_grid) in get_models_param_grid().items():
        print(f"Entrenando {nombre}...")
        best_params, cv_mean, cv_std, tabla = cv_grid_search(modelo, param_grid, fold_features, rep,
                                                             y_train, scoring=scoring, n_jobs=n_jobs)

        # Reajuste final con todo train
        best_model = clone(modelo).set_params(**best_params)
        best_model.fit(X_train, y_train)

        modelo_path = os.path.join(output_dir, f"{nombre}_{label_file}.pkl")
        with open(modelo_path, "wb") as f:
            pickle.dump(best_model, f)

        print(f"    {nombre}: score CV ({scoring}) = {cv_mean:.4f} ± {cv_std:.4f} | {best_params}")
        resultados.append({"Modelo": f"{nombre}_{label_file}", "Mejores parámetros": str(best_params),
                           "CV mean": cv_mean, "CV std": cv_std})
        tablas.append(tabla.assign(Modelo=nombre))

    # Parámetros óptimos (un archivo por etiqueta, para no sobrescribir otros modelos)
    with open(os.path.join(params_dir, f"parametros_optimos_{label_file}.txt"), "w") as f:
        for r in resultados:
            f.write(f"Modelo: {r['Modelo']}\n")
            f.write(f"Mejores parámetros: {r['Mejores parámetros']}\n")
            f.write(f"Mejor score (CV, {scoring}): {r['CV mean']:.4f} ± {r['CV std']:.4f}\n")
            f.write("-" * 40 + "\n")
    pd.concat(tablas, ignore_index=True).to_csv(
        os.path.join(params_dir, f"cv_resultados_{label_file}.csv"), index=False)

    return resultados


# ==========================================================================
# 6. Evaluación de modelos
# ==========================================================================

def results_report_phenotype(y_test, y_hat, title=None, save_path=None, show=True):
    """
    Imprime el reporte de clasificación (precision, recall, f1 por clase) y
    dibuja la matriz de confusión normalizada por fila (proporción de cada
    clase verdadera que se predijo como cada clase).

    Parameters
    ----------
    y_test : valores verdaderos.
    y_hat : valores predichos.
    title : str o None, título de la gráfica.
    save_path : str o None, si se da, guarda la figura ahí (p. ej. '.png').
    show : bool, si True muestra la figura (útil en notebook).

    Returns
    -------
    report : str, el reporte de clasificación en texto.
    """
    report = metrics.classification_report(y_test, y_hat, zero_division=0)
    print(report)

    # Matriz de confusión con las clases de y_test y y_hat, en el mismo orden en ejes
    labels = np.unique(np.concatenate([np.asarray(y_test), np.asarray(y_hat)]))
    cm = metrics.confusion_matrix(y_test, y_hat, labels=labels, normalize='true')

    fig = plt.figure(figsize=(5, 4))
    sns.set(font_scale=.8)
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='bwr', vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    if title:
        plt.title(title, fontsize=10)
    plt.xlabel('Predicted Phenotype', fontsize=10)
    plt.ylabel('True Phenotype', fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    return report


def evaluate_models(X_test, y_test, data_label, models_dir="modelos_fenotipo",
                    results_dir=None, show_plots=True):
    """
    Evalúa en el conjunto de prueba todos los modelos guardados como
    <models_dir>/<Modelo>_<data_label>.pkl.

    Para cada modelo calcula Accuracy, F1 (weighted y macro), Precision y
    Recall (weighted), imprime el reporte y la matriz de confusión.

    Archivos generados en results_dir (o models_dir si es None):
        scores_<data_label>.txt / .csv            tabla de métricas de todos los modelos
        reporte_<Modelo>_<data_label>.txt         classification report por modelo
        matriz_confusion_<Modelo>_<data_label>.png  (solo si results_dir no es None)

    Parameters
    ----------
    X_test, y_test : datos de prueba (misma representación usada al entrenar).
    data_label : str, etiqueta de los modelos a evaluar.
    models_dir : str, carpeta con los .pkl.
    results_dir : str o None, carpeta para métricas y gráficas.
    show_plots : bool, mostrar las gráficas (True en notebook, False en terminal).

    Returns
    -------
    df_resultados : pd.DataFrame con una fila por modelo.
    """
    out_dir = results_dir or models_dir
    os.makedirs(out_dir, exist_ok=True)

    resultados = []
    sufijo = f"_{data_label}.pkl"

    # Buscar los modelos de esta etiqueta
    for file in sorted(os.listdir(models_dir)):
        if not file.endswith(sufijo):
            continue
        modelo_path = os.path.join(models_dir, file)
        nombre_modelo = file[:-len(".pkl")]

        # Cargar modelo
        with open(modelo_path, "rb") as f:
            modelo = pickle.load(f)

        # Predecir
        y_pred = modelo.predict(X_test)

        # Calcular métricas (usando weighted y macro)
        fila = {
            "Modelo": nombre_modelo,
            "Accuracy": accuracy_score(y_test, y_pred),
            "F1 (weighted)": f1_score(y_test, y_pred, average="weighted"),
            "F1 (macro)": f1_score(y_test, y_pred, average="macro"),
            "Precision (weighted)": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(y_test, y_pred, average="weighted")
        }
        resultados.append(fila)

        # Reporte + matriz de confusión
        print(f"===== {nombre_modelo} =====")
        fig_path = os.path.join(results_dir, f"matriz_confusion_{nombre_modelo}.png") if results_dir else None
        report = results_report_phenotype(y_test, y_pred, title=nombre_modelo,
                                          save_path=fig_path, show=show_plots)
        with open(os.path.join(out_dir, f"reporte_{nombre_modelo}.txt"), "w") as f:
            f.write(report)

    if not resultados:
        raise FileNotFoundError(f"No se encontraron modelos '*{sufijo}' en '{models_dir}'.")

    # Tabla de métricas
    df_resultados = pd.DataFrame(resultados)

    resultados_path = os.path.join(out_dir, f"scores_{data_label}.txt")
    with open(resultados_path, "w") as f:
        f.write(df_resultados.to_string(index=False))
    df_resultados.to_csv(os.path.join(out_dir, f"scores_{data_label}.csv"), index=False)

    print(f"Scores guardados en '{resultados_path}'.")

    return df_resultados
