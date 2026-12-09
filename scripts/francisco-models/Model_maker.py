"""
Pipeline completo de predicción de fenotipo para UN antibiótico y (opcionalmente) UN género,
sin fuga de información del test ni de los folds de validación:

    carga -> filtrado -> split 80/20 (sobre conteos) -> 5 folds estratificados sobre train
          -> TF-IDF + SVD (+ NMF) ajustados DENTRO de cada fold -> grid search CV
          -> TF-IDF + SVD (+ NMF) con todo train -> reajuste final de cada clasificador
          -> test: solo transform -> métricas + gráficas

Uso:
    python -u Model_maker.py                                   # erythromycin + Streptococcus
    python -u Model_maker.py --antibiotico meropenem --genero Klebsiella
    python -u Model_maker.py --antibiotico meropenem --genero ninguno   # solo antibiótico
    python -u Model_maker.py --sin_nmf                        # solo SVD (mucho más rápido)
    python -u Model_maker.py --n_jobs 32 --folds 5 --scoring f1_macro

Etiqueta: columna 'adjusted_phenotype'; 'intermediate' -> 'resistant'; se excluyen
las filas con 'test' en 'dataset' (todo dentro de sparse_fileter).

Salidas:
    /files2/camda2026/francisco/representations/<etiqueta>/
        tfidf_, svd_, nmf_<etiqueta>.pkl  modelos ajustados con TRAIN (nmf_ solo si se pidió)
        cols_<etiqueta>.npy               genes conservados (no vacíos en train)
        samples_<etiqueta>.txt            n_comp, modelos ajustados y accessions de train
        cv_folds/cvfold<k>_<etiqueta>.npz representación reducida de cada fold (pequeños)
      Se reutilizan si coinciden accessions de train y n_comp. Si ya hay TF-IDF+SVD y se
      pide NMF, solo se ajusta NMF (en el modelo final y en cada fold).
    modelos_fenotipo/                     <Modelo>_<etiqueta>_<lsa|nmf>.pkl
    resultados_fenotipo/<etiqueta>/       log, accessions train/test, resultados de CV,
                                          métricas de test, reportes, gráficas
"""
import sys
import time
import logging
import argparse
import threading
import faulthandler
import traceback
import os

# Backend sin pantalla: las gráficas se guardan a archivo (necesario dentro de screen)
import matplotlib
matplotlib.use("Agg")

import pandas as pd

from new_camda_functions import (get_data2, sparse_fileter, make_label, get_y_ordinal,
                                 split_stratified_into_train_val_test, make_cv_folds,
                                 cv_fold_representations, saved_representation_status, transforms2,
                                 transforms_test2, train_and_save_binary_models, evaluate_models)

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Entrena modelos de fenotipo para un antibiótico/género.")
parser.add_argument("--antibiotico", default="erythromycin")
parser.add_argument("--genero", default="Streptococcus", help="'ninguno' para filtrar solo por antibiótico")
parser.add_argument("--n_comp", type=int, default=100, help="componentes de SVD y NMF")
parser.add_argument("--sin_nmf", action="store_true", help="no calcular NMF (solo SVD)")
parser.add_argument("--folds", type=int, default=5, help="folds del cross validation")
parser.add_argument("--scoring", default="f1_macro", help="métrica para elegir hiperparámetros")
parser.add_argument("--n_jobs", type=int, default=32, help="núcleos para el grid search (dejar margen)")
args = parser.parse_args()

ANTIBIOTICO = args.antibiotico
GENERO = None if args.genero.lower() in ("ninguno", "none", "") else args.genero
N_COMP = args.n_comp
USAR_NMF = not args.sin_nmf
N_FOLDS = args.folds
SCORING = args.scoring
N_JOBS = args.n_jobs
SEMILLA = 42
LABEL = make_label(ANTIBIOTICO, GENERO)        # p. ej. 'erythromycin_Streptococcus'

RUTA_FACT = os.path.join("/files2/camda2026/francisco/representations", LABEL)  # TF-IDF / SVD / NMF (fuera de /home)
RUTA_FOLDS = os.path.join(RUTA_FACT, "cv_folds")                      # representación reducida por fold
RUTA_MODELOS = "modelos_fenotipo/"                           # clasificadores entrenados
RUTA_RESULTADOS = os.path.join("resultados_fenotipo", LABEL)  # métricas, gráficas, log
for d in (RUTA_FACT, RUTA_FOLDS, RUTA_MODELOS, RUTA_RESULTADOS):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Monitoreo: log con hora, latido periódico y volcado de traceback si se cuelga
# ---------------------------------------------------------------------------
LOG_FILE = os.path.join(RUTA_RESULTADOS, "ejecucion.log")
HEARTBEAT_SEG = 60        # cada cuánto imprimir "sigo vivo"
TRACEBACK_SEG = 30 * 60   # cada cuánto volcar en qué línea va cada hilo

_log_fh = open(LOG_FILE, "a", buffering=1)


class Tee:
    """Duplica lo que se imprime (print, warnings, sklearn) a pantalla y al log."""
    def __init__(self, stream):
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        _log_fh.write(s)

    def flush(self):
        self.stream.flush()
        _log_fh.flush()


sys.stdout = Tee(sys.__stdout__)
sys.stderr = Tee(sys.__stderr__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [PID %(process)d] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("fenotipo")

T0 = time.time()
paso_actual = "inicio"


def memoria_mb():
    try:
        with open("/proc/self/status") as f:
            for linea in f:
                if linea.startswith("VmRSS:"):
                    return int(linea.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def transcurrido():
    s = int(time.time() - T0)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def latido():
    while True:
        time.sleep(HEARTBEAT_SEG)
        log.info(f"[latido] vivo | paso: {paso_actual} | transcurrido {transcurrido()} | RAM {memoria_mb():.0f} MB")


class Paso:
    """Registra inicio, fin, duración y memoria de cada etapa."""
    def __init__(self, nombre):
        self.nombre = nombre

    def __enter__(self):
        global paso_actual
        paso_actual = self.nombre
        self.t = time.time()
        log.info(f">>> INICIA: {self.nombre} | RAM {memoria_mb():.0f} MB")

    def __exit__(self, exc_type, exc, tb):
        dur = time.time() - self.t
        if exc_type is None:
            log.info(f"<<< TERMINA: {self.nombre} en {dur:.1f} s | RAM {memoria_mb():.0f} MB")
        else:
            log.error(f"!!! FALLÓ: {self.nombre} tras {dur:.1f} s: {exc_type.__name__}: {exc}")
        return False


# Traceback de todos los hilos si hay un crash fatal (segfault, etc.) y
# periódicamente, para ver en qué línea está si parece colgado.
faulthandler.enable(file=_log_fh)
faulthandler.dump_traceback_later(TRACEBACK_SEG, repeat=True, file=_log_fh)

threading.Thread(target=latido, daemon=True).start()
log.info(f"Script iniciado: antibiótico={ANTIBIOTICO} | género={GENERO} | n_comp={N_COMP} | NMF={USAR_NMF} | "
         f"folds={N_FOLDS} | scoring={SCORING} | n_jobs={N_JOBS} | etiqueta={LABEL}")
log.info(f"Log en {os.path.abspath(LOG_FILE)}")

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
try:
    with Paso("get_data2 (carga de datos)"):
        metadata, counts = get_data2()
        log.info(f"    metadata: {metadata.shape} | counts: {tuple(counts['shape'])}")

    with Paso(f"sparse_fileter ({LABEL})"):
        metadata_f, counts_f = sparse_fileter(counts, metadata, antibiotic=ANTIBIOTICO, genus=GENERO)
        del counts  # ya no se necesita la matriz completa
        log.info(f"    metadata filtrada: {metadata_f.shape} | counts filtrados: {counts_f.shape}")

    with Paso("get_y_ordinal"):
        Y = get_y_ordinal(metadata=metadata_f, ordinal=False)
        log.info(f"    Y: {Y.shape} | clases: {Y.value_counts().to_dict()}")

    # 1) Split ANTES de cualquier transformación: el test queda apartado
    with Paso("partición 80/20 sobre los conteos"):
        X_train_c, y_train, _, _, X_test_c, y_test, _, _ = \
            split_stratified_into_train_val_test(counts_f, Y, .80, 0, .20, std=False,
                                                 two_subsets=True, random_state=SEMILLA)
        del counts_f
        for nombre, yy in (("train", y_train), ("test", y_test)):
            with open(os.path.join(RUTA_RESULTADOS, f"muestras_{nombre}.txt"), "w") as f:
                f.write("\n".join(map(str, yy.index)) + "\n")
        log.info(f"    train: {X_train_c.shape} {y_train.value_counts().to_dict()} | "
                 f"test: {X_test_c.shape} {y_test.value_counts().to_dict()}")

    # 2) Folds del CV, definidos una vez y usados por todos los modelos y representaciones
    folds = make_cv_folds(y_train, n_splits=N_FOLDS, random_state=SEMILLA)
    log.info(f"    folds: {[len(va) for _, va in folds]} muestras de validación por fold")

    # n_comp no puede superar el número de muestras de entrenamiento de un fold: si lo hiciera,
    # SVD daría menos componentes en los folds que en el modelo final. Se usa el mismo en todo.
    n_comp = min(N_COMP, min(len(tr) for tr, _ in folds))
    if n_comp < N_COMP:
        log.info(f"    AVISO: n_comp reducido de {N_COMP} a {n_comp} (muestras mínimas en el train de un fold)")

    # 3) TF-IDF + SVD/NMF ajustados DENTRO de cada fold (solo con su parte de entrenamiento)
    with Paso(f"representación por fold ({N_FOLDS} folds, SVD{' + NMF' if USAR_NMF else ''}, n_comp={n_comp})"):
        fold_feats = cv_fold_representations(X_train_c, folds, n_comp=n_comp, nmf=USAR_NMF,
                                             index=y_train.index, cache_dir=RUTA_FOLDS, data_label=LABEL)

    # 4) TF-IDF + SVD/NMF con TODO train (para el reajuste final y para transformar el test)
    guardados = saved_representation_status(RUTA_FACT, LABEL, y_train.index, n_comp)
    hay_base = {"tfidf", "svd"} <= guardados
    hay_nmf = "nmf" in guardados
    plan = ("TF-IDF+SVD reutilizados" if hay_base else "TF-IDF+SVD nuevos") + \
           ((", NMF reutilizado" if hay_nmf else ", NMF nuevo") if USAR_NMF else "")
    with Paso(f"transforms2 con todo train ({plan})"):
        _, _, Z_train_lsa, Z_train_nmf = \
            transforms2(amr_count=X_train_c, data_label=LABEL, only_counts=False, exist_fact=hay_base,
                        exist_vect=hay_base, exist_nmf=hay_nmf, fact_path=RUTA_FACT, n_comp=n_comp,
                        index=y_train.index, nmf=USAR_NMF)
        del X_train_c

    # 5) Test: solo transform con los modelos ajustados en train
    with Paso("transforms_test2 (test, solo transform)"):
        _, Z_test_lsa, Z_test_nmf = transforms_test2(X_test_c, LABEL, fact_path=RUTA_FACT,
                                                     index=y_test.index, nmf=USAR_NMF)
        del X_test_c
        assert Z_train_lsa.index.equals(y_train.index) and Z_test_lsa.index.equals(y_test.index), \
            "X y Y desalineados"

    representaciones = [("lsa", Z_train_lsa, Z_test_lsa)]
    if USAR_NMF:
        representaciones.append(("nmf", Z_train_nmf, Z_test_nmf))

    todos = []
    for rep, Z_train, Z_test in representaciones:
        label_rep = f"{LABEL}_{rep}"

        # 6) Grid search con CV sobre la representación por fold + reajuste con todo train
        with Paso(f"entrenamiento ({rep})"):
            cv_res = train_and_save_binary_models(Z_train, y_train, label_rep, fold_feats, rep,
                                                  output_dir=RUTA_MODELOS, params_dir=RUTA_RESULTADOS,
                                                  scoring=SCORING, n_jobs=N_JOBS)

        # 7) Evaluación en test (se usa una sola vez; no sirve para elegir modelo)
        with Paso(f"evaluación en test ({rep})"):
            scores = evaluate_models(Z_test, y_test, data_label=label_rep, models_dir=RUTA_MODELOS,
                                     results_dir=RUTA_RESULTADOS, show_plots=False)
            scores = pd.DataFrame(cv_res).merge(scores, on="Modelo")
            scores.insert(1, "Representación", rep)
            log.info(f"    CV y test ({rep}):\n{scores.drop(columns='Mejores parámetros').to_string(index=False)}")
            todos.append(scores)

    # El resumen se ordena por el score de CV (criterio de selección); el test solo se reporta
    resumen = pd.concat(todos, ignore_index=True).sort_values("CV mean", ascending=False)
    resumen.to_csv(os.path.join(RUTA_RESULTADOS, f"resumen_{LABEL}.csv"), index=False)
    log.info(f"Resumen (ordenado por CV {SCORING}):\n{resumen.drop(columns='Mejores parámetros').to_string(index=False)}")
    log.info(f"Resultados en {os.path.abspath(RUTA_RESULTADOS)}")

    log.info(f"=== SCRIPT COMPLETADO OK en {transcurrido()} ===")
except BaseException:
    log.error(f"=== SCRIPT ABORTADO en paso '{paso_actual}' tras {transcurrido()} ===\n{traceback.format_exc()}")
    raise
finally:
    faulthandler.cancel_dump_traceback_later()
