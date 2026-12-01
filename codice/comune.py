# -*- coding: utf-8 -*-
"""ML4N Project 7 — elementi comuni a tutti gli script (percorsi, parametri, pipeline della Sezione 2).

Contiene SOLO definizioni (costanti, caricamento dei dati, trasformatori, pipeline e piccole funzioni di
servizio): nessun calcolo all'import. Tutti gli script lo importano, cosi' usano esattamente gli stessi
percorsi, lo stesso split, la stessa vettorizzazione e gli stessi parametri.

Regola seguita (7_ModelValidationSelection, "Never train on validation… pipeline concept"):
tutto cio' che impara qualcosa dai dati — vocabolario, soglie MIN_DF/MAX_DF, idf, modello — sta dentro
una Pipeline e viene addestrato SOLO sugli utenti di training (o sui fold di training della
cross-validation). Le matrici bow.npz / tfidf.npz della Sezione 1 NON si usano nella Sezione 2: sono state
costruite su tutti gli utenti e conterrebbero informazione del test set.
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------------------
# Percorsi (tutti relativi alla cartella codice/)
# ----------------------------------------------------------------------
CARTELLA = Path(__file__).resolve().parent
CARTELLA_DATI = CARTELLA                                    # i tre CSV del progetto stanno in codice/
FILE_SUPERVISED = CARTELLA_DATI / "data_supervised.csv"
FILE_UNSUPERVISED = CARTELLA_DATI / "data_unsupervised.csv"
FILE_TARGET = CARTELLA_DATI / "target_supervised.csv"

RISULTATI_S1 = CARTELLA / "risultati_sezione1"
DIR_ESPLORAZIONE = RISULTATI_S1 / "esplorazione"            # 1.1
DIR_PREPROC = RISULTATI_S1 / "preprocessing"                # 1.2
DIR_VETTORIZZAZIONE = RISULTATI_S1 / "vettorizzazione"      # 1.3-1.4
FILE_COMMENTI = DIR_PREPROC / "supervised_preproc.csv"      # da s1_2_preprocessing.py
FILE_UTENTI = DIR_VETTORIZZAZIONE / "utenti.csv"            # da s1_3_bow.py

RISULTATI = CARTELLA / "risultati_sezione2"
TAB, FIG = RISULTATI / "tables", RISULTATI / "figures"
FILE_SPLIT = RISULTATI / "split_utenti.csv"                 # da s2_1_dataset.py
FILE_MODELLO = RISULTATI / "pipeline_migliore.joblib"       # da s2_2c_tuning.py
FILE_BASELINE = TAB / "baseline_metriche.csv"               # da s2_1_dataset.py

# ----------------------------------------------------------------------
# Parametri (scelti e motivati nella Sezione 1)
# ----------------------------------------------------------------------
SEED = 42                 # riproducibilita' (random_state in tutti gli script)
SEED_PCA = 15             # stesso valore del lab_4
QUOTA_TEST = 0.20         # 80% training, 20% test
MIN_DF = 10               # parola presente in almeno 10 utenti (di training)
MAX_DF = 0.7              # parola presente al massimo nel 70% degli utenti (di training)
ETICHETTE = {0: "maschile", 1: "femminile"}
# Fasce di commenti per utente della traccia (2.2d): limiti superiori inclusi, come pd.cut
LIMITI_FASCE = [0, 5, 20, 100, np.inf]
FASCE = ["1-5", "6-20", "21-100", ">100"]

# Cross-validation e calcolo parallelo (7_ModelValidationSelection: k-fold stratificata)
N_FOLD = 5
N_JOBS = -1               # tutte le CPU disponibili
# max_iter dei modelli lineari usati nella Sezione 2: con i conteggi non standardizzati lbfgs e liblinear
# convergono lentamente (lab_5; 9_GradientLearning, criterio di arresto). Lo stesso valore in 2.2b, 2.2c e verifiche.
MAX_ITER_LOGREG = 3000
MAX_ITER_SVM = 5000

log = logging.getLogger("ML4N")


def crea_cv(seed: int = SEED) -> StratifiedKFold:
    """StratifiedKFold a N_FOLD fold, sempre con lo stesso seme: tutti gli script confrontano gli stessi fold."""
    return StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=seed)


# ----------------------------------------------------------------------
# Caricamento
# ----------------------------------------------------------------------
def carica_utenti() -> pd.DataFrame:
    """Un utente per riga: author, gender, n_commenti, n_token, fascia_commenti, doc.

    `author` serve solo come chiave (split, analisi per fascia): la traccia vieta di usarlo come feature.
    keep_default_na=False: i documenti vuoti restano stringhe vuote e un autore chiamato "NA" resta tale.
    """
    if not FILE_UTENTI.is_file():
        raise FileNotFoundError(f"Manca {FILE_UTENTI}: eseguire prima s1_3_bow.py")
    utenti = pd.read_csv(FILE_UTENTI, keep_default_na=False)
    utenti["gender"] = utenti["gender"].astype(int)
    utenti["fascia_commenti"] = pd.Categorical(utenti["fascia_commenti"], categories=FASCE, ordered=True)
    if utenti["fascia_commenti"].isna().any():
        # Una fascia non prevista diventerebbe NaN e l'utente sparirebbe dalle tabelle per fascia
        raise ValueError(f"utenti.csv contiene fasce diverse da {FASCE}: rieseguire s1_3_bow.py")
    return utenti


def carica_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restituisce (train, test) usando lo split salvato da s2_1_dataset.py.

    Controlla che lo split copra esattamente gli utenti di utenti.csv: uno split vecchio, rimasto da
    un'esecuzione precedente della Sezione 1, farebbe sparire utenti senza avvisi.
    """
    if not FILE_SPLIT.is_file():
        raise FileNotFoundError(f"Manca {FILE_SPLIT}: eseguire prima s2_1_dataset.py")
    utenti = carica_utenti()
    split = pd.read_csv(FILE_SPLIT, keep_default_na=False, usecols=["author", "insieme"])
    if not set(split["insieme"]) <= {"train", "test"}:
        raise ValueError(f"{FILE_SPLIT}: valori di 'insieme' inattesi {sorted(set(split['insieme']))}")
    if set(split["author"]) != set(utenti["author"]):
        raise ValueError(f"{FILE_SPLIT} e {FILE_UTENTI} non contengono gli stessi utenti: rieseguire s2_1_dataset.py")
    utenti = utenti.merge(split, on="author", how="inner", validate="one_to_one")
    train = utenti[utenti["insieme"] == "train"].reset_index(drop=True)
    test = utenti[utenti["insieme"] == "test"].reset_index(drop=True)
    return train, test


def baseline_macro_f1(y) -> float:
    """macro-F1 del classificatore che predice sempre la classe maggioritaria (8_Metrics)."""
    y = np.asarray(y)
    maggioritaria = np.bincount(y).argmax()
    return float(f1_score(y, np.full(len(y), maggioritaria), average="macro", zero_division=0))


# ----------------------------------------------------------------------
# TF-IDF con la formula della slide 84 (3_DataPreProcessing)
# ----------------------------------------------------------------------
class TfidfSlide(BaseEstimator, TransformerMixin):
    """tf-idf(t, d) = freq(t, d) * log(m / freq(t, D)), applicata a una matrice BoW.

    fit: calcola l'idf SOLO sui documenti ricevuti (gli utenti di training).
    transform: moltiplica ogni colonna della BoW per il suo idf. Nessuna normalizzazione delle righe,
    a differenza di TfidfVectorizer di sklearn (che usa anche un idf diverso).
    Usata sia nella Sezione 1 (s1_3_tfidf.py) sia nella Sezione 2, cosi' la formula e' una sola.
    """

    def fit(self, X, y=None):
        m = X.shape[0]
        df_t = np.asarray((X > 0).sum(axis=0)).ravel()
        if (df_t == 0).any():
            # Con CountVectorizer ogni parola del vocabolario compare almeno una volta nei documenti del fit
            raise ValueError(f"{int((df_t == 0).sum())} colonne senza documenti: l'idf non e' definito")
        self.idf_ = np.log(m / df_t)
        return self

    def transform(self, X):
        return sparse.csr_matrix(sparse.csr_matrix(X).multiply(self.idf_))


def crea_vettorizzatore(min_df=MIN_DF, max_df=MAX_DF) -> CountVectorizer:
    """BoW sui documenti gia' preprocessati (token separati da spazi)."""
    return CountVectorizer(analyzer=str.split, min_df=min_df, max_df=max_df)


def crea_pipeline(rappresentazione: str, modello) -> Pipeline:
    """Pipeline completa: BoW (+ TF-IDF della slide) + modello.

    Le colonne NON vengono standardizzate: con la formula della slide la TF-IDF e' la BoW con ogni colonna
    moltiplicata per una costante (l'idf), e la standardizzazione renderebbe le due rappresentazioni
    identiche (verificato nella Sezione 1.4, s1_4_pca.py §6.2).
    """
    if rappresentazione == "bow":
        passi = [("bow", crea_vettorizzatore())]
    elif rappresentazione == "tfidf":
        passi = [("bow", crea_vettorizzatore()), ("tfidf", TfidfSlide())]
    else:
        raise ValueError(f"Rappresentazione sconosciuta: {rappresentazione!r} (usare 'bow' o 'tfidf')")
    return Pipeline(passi + [("modello", modello)])


# ----------------------------------------------------------------------
# Addestramento con controllo della convergenza
# ----------------------------------------------------------------------
def addestra(pipe, X, y) -> tuple[float, bool]:
    """Addestra `pipe` e restituisce (secondi, converge).

    Registra i ConvergenceWarning invece di stamparli; gli altri warning emessi durante il fit vengono
    riemessi, cosi' non spariscono dal log.
    """
    with warnings.catch_warnings(record=True) as avvisi:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        pipe.fit(X, y)
        tempo = time.perf_counter() - t0
    converge = True
    for a in avvisi:
        if issubclass(a.category, ConvergenceWarning):
            converge = False
        else:
            warnings.warn_explicit(a.message, a.category, a.filename, a.lineno)
    return tempo, converge


def controlla_convergenza(modello, nome: str) -> str:
    """'si'' / 'NO' a partire da n_iter_ (LinearSVC, LogisticRegression); '—' per i modelli senza iterazioni.

    Un modello che non converge viene segnalato nel log come warning, non solo in una colonna del CSV.
    """
    n_iter = getattr(modello, "n_iter_", None)
    max_iter = getattr(modello, "max_iter", None)
    if n_iter is None or max_iter is None:
        return "—"
    if int(np.max(n_iter)) >= max_iter:
        log.warning("%s: l'ottimizzatore si e' fermato a max_iter = %d senza convergere", nome, max_iter)
        return "NO"
    return "si'"


# ----------------------------------------------------------------------
# Incertezza sul test
# ----------------------------------------------------------------------
def intervallo_bootstrap(y, pred, n: int = 1000, seed: int = SEED, livello: float = 0.95) -> tuple[float, float]:
    """Intervallo percentile bootstrap della macro-F1, ricampionando gli UTENTI di test con reinserimento.

    Da verificare con il materiale del corso: il corso usa la deviazione standard tra i fold; il bootstrap
    serve qui solo a dire quanto e' incerta una macro-F1 misurata su pochi utenti (fasce, test finale).
    """
    y, pred = np.asarray(y), np.asarray(pred)
    if len(y) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    punteggi = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        punteggi.append(f1_score(y[i], pred[i], average="macro", zero_division=0))
    a = (1 - livello) / 2
    lo, hi = np.quantile(punteggi, [a, 1 - a])
    return float(lo), float(hi)


# ----------------------------------------------------------------------
# Servizio: log e tabelle Markdown
# ----------------------------------------------------------------------
def configura_log(nome_script: str, cartella: Path = RISULTATI) -> logging.Logger:
    """Log su terminale e su file `esecuzione_<nome_script>.log` nella cartella dei risultati."""
    cartella.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(cartella / f"esecuzione_{nome_script}.log", encoding="utf-8")])
    logging.captureWarnings(True)          # i warning di Python finiscono anche nel file di log
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", None)
    return log


def _cella(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "nan":
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"            # 1e-05 invece di 9.999999999999999e-06
    return str(v)


def md(df: pd.DataFrame, index: bool = False) -> str:
    """Tabella Markdown senza dipendenze esterne (to_markdown richiederebbe il pacchetto tabulate)."""
    d = df.reset_index() if index else df
    righe = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    righe += ["| " + " | ".join(_cella(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(righe)


def esegui(main, descrizione: str) -> None:
    """Esegue main() e scrive l'eventuale errore anche nel file di log prima di rilanciarlo."""
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("%s interrotta da un errore", descrizione)
        raise
