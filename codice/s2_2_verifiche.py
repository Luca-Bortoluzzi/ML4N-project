#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.2 (verifiche sui punti 2.2a e 2.2c): convergenza e tempi misurati senza concorrenza.

Due verifiche che NON cambiano la pipeline scelta nel 2.2c:

A. Convergenza della Logistic Regression di default (punto 2.2a).
   Con i parametri di default lbfgs si ferma a max_iter = 100 senza convergere (ConvergenceWarning). Il
   risultato di default resta quello del punto 2.2a; qui si ripete la stessa configurazione con max_iter alto
   per vedere quante iterazioni servono e se le prestazioni (e la classifica BoW / TF-IDF) cambiano
   (9_GradientLearning: criterio di arresto; lab_5: dati non standardizzati e convergenza lenta).

B. Costo delle configurazioni candidate (punto 2.2c).
   Nel 2.2c i tempi vengono da GridSearchCV con n_jobs = -1: i fold girano in parallelo e si disturbano. Qui
   ogni configurazione entro una deviazione standard dalla migliore, piu' la migliore di ogni modello, viene
   riaddestrata DA SOLA sui 4.000 utenti di training, RIPETIZIONI volte, e si misurano separatamente:
     - la vettorizzazione (BoW + TF-IDF: uguale per configurazioni con le stesse soglie);
     - l'addestramento del solo modello;
     - la predizione sui 4.000 utenti di training (il test non serve e non viene toccato); per il kNN e' il
       costo vero (10_SupervisedTechniques, slide 64; lab_6, punto 2.2.8);
     - il numero di iterazioni dell'ottimizzatore e la convergenza.
   Il tempo non entra nella scelta del 2.2c: questa verifica dice se le differenze di costo tra le candidate
   superano la loro variabilita' di misura.

Le pipeline candidate sono quelle salvate da s2_2c_tuning.py (tuning_candidate.joblib): nessuna ricostruzione
a mano degli iperparametri.

Esecuzione, dalla cartella codice/ (dopo s2_2c_tuning.py):
    python3 s2_2_verifiche.py
Output in codice/risultati_sezione2/: tables/verifica_*.csv, report_s2_2_verifiche.md
"""

from __future__ import annotations

import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from comune import (RISULTATI, SEED, TAB, addestra, carica_split, configura_log, controlla_convergenza, crea_pipeline,
                    esegui, md)

FILE_CANDIDATE = RISULTATI / "tuning_candidate.joblib"       # da s2_2c_tuning.py
RIPETIZIONI = 5
MAX_ITER_ALTO = 10_000
log = logging.getLogger("ML4N")


def iterazioni(pipe) -> int | None:
    n = getattr(pipe.named_steps["modello"], "n_iter_", None)
    return None if n is None else int(np.max(n))


# ----------------------------------------------------------------------------------------------- A
def verifica_logreg_default(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    righe = []
    for rapp, nome_rapp in (("bow", "BoW"), ("tfidf", "TF-IDF")):
        for max_iter in (100, MAX_ITER_ALTO):          # 100 = default di scikit-learn
            pipe = crea_pipeline(rapp, LogisticRegression(max_iter=max_iter, random_state=SEED))
            t, converge = addestra(pipe, train["doc"], train["gender"])
            righe.append({
                "rappresentazione": nome_rapp, "max_iter": max_iter, "iterazioni usate": iterazioni(pipe),
                "converge": "si'" if converge else "no",
                "macro-F1 training": round(f1_score(train["gender"], pipe.predict(train["doc"]), average="macro"), 4),
                "macro-F1 test": round(f1_score(test["gender"], pipe.predict(test["doc"]), average="macro"), 4),
                "tempo training [s]": round(t, 2),
            })
            log.info("LogReg %s max_iter=%d: %s", nome_rapp, max_iter, righe[-1])
    return pd.DataFrame(righe)


def conclusione_a(logreg: pd.DataFrame) -> str:
    def ordine(max_iter: int) -> pd.Series:
        return logreg[logreg["max_iter"] == max_iter].set_index("rappresentazione")["macro-F1 test"]
    d, c = ordine(100), ordine(MAX_ITER_ALTO)
    migliore_d, migliore_c = d.idxmax(), c.idxmax()
    testo = (f"Con max_iter = 100 sul test: BoW {d['BoW']:.4f}, TF-IDF {d['TF-IDF']:.4f}; a convergenza: BoW "
             f"{c['BoW']:.4f}, TF-IDF {c['TF-IDF']:.4f}. ")
    if migliore_d != migliore_c:
        testo += (f"La classifica delle rappresentazioni si inverte ({migliore_d} prima, {migliore_c} dopo): il confronto "
                  "BoW / TF-IDF della Logistic Regression di default nel 2.2a dipende da dove si ferma l'ottimizzatore "
                  "e non va letto come un risultato sulle rappresentazioni.")
    else:
        testo += f"La rappresentazione migliore resta {migliore_c}."
    return testo


# ----------------------------------------------------------------------------------------------- B
def verifica_tempi(train: pd.DataFrame) -> pd.DataFrame:
    if not FILE_CANDIDATE.is_file():
        raise FileNotFoundError(f"Manca {FILE_CANDIDATE}: eseguire prima s2_2c_tuning.py")
    candidate = joblib.load(FILE_CANDIDATE)
    visti, righe = set(), []
    for i, c in enumerate(candidate):
        chiave = (c["modello"], int(c["riga"]["indice"]))
        if chiave in visti:          # la migliore di un modello puo' essere anche una candidata
            continue
        visti.add(chiave)
        t_vett, t_mod, t_pred = [], [], []
        for _ in range(RIPETIZIONI):
            pipe = clone(c["pipeline"])
            t0 = time.perf_counter()
            X = pipe[:-1].fit_transform(train["doc"], train["gender"])
            t_vett.append(time.perf_counter() - t0)
            t, _ = addestra(pipe[-1], X, train["gender"])
            t_mod.append(t)
            t0 = time.perf_counter()
            pipe.predict(train["doc"])
            t_pred.append(time.perf_counter() - t0)
        r = c["riga"]
        righe.append({
            "ruolo": c["ruolo"], "modello": c["modello"],
            **{k: r[k] for k in ["rappresentazione", "min_df", "max_df", "C", "class_weight", "n_neighbors", "metric",
                                 "weights"] if k in r.index},
            "macro-F1 validazione": r["macro-F1 validazione"], "dev. std validazione": r["dev. std validazione"],
            "vettorizzazione [s]": round(float(np.median(t_vett)), 3),
            "solo modello [s]": round(float(np.median(t_mod)), 3),
            "solo modello, dev. std [s]": round(float(np.std(t_mod)), 3),
            "predizione 4.000 utenti [s]": round(float(np.median(t_pred)), 3),
            "iterazioni": iterazioni(pipe) if iterazioni(pipe) is not None else "—",
            "converge": controlla_convergenza(pipe.named_steps["modello"], f"{c['modello']} (candidata {i})"),
        })
        log.info("%d/%d %s", i + 1, len(candidate), righe[-1])
    return pd.DataFrame(righe)


def conclusione_b(tempi: pd.DataFrame) -> str:
    cand = tempi[tempi["ruolo"] != "migliore del modello"]
    lin = cand[cand["modello"] != "kNN"]
    if lin.empty:
        return "Nessuna candidata lineare: niente da confrontare sul costo del modello."
    spread = lin["solo modello [s]"].max() - lin["solo modello [s]"].min()
    rumore = lin["solo modello, dev. std [s]"].max()
    testo = (f"Tra le candidate lineari il solo addestramento del modello va da {lin['solo modello [s]'].min():.3f} a "
             f"{lin['solo modello [s]'].max():.3f} s (dev. std tra le ripetizioni fino a {rumore:.3f} s), mentre la "
             f"vettorizzazione, comune a tutte, richiede {cand['vettorizzazione [s]'].median():.2f} s. ")
    if spread <= 2 * rumore or spread < 0.5:
        testo += ("Le differenze di costo sono piccole rispetto al totale e alla variabilità di misura: il tempo non "
                  "distingue le candidate, ed è giusto che non entri nella scelta del 2.2c.")
    else:
        testo += ("Alcune candidate costano sensibilmente di più da addestrare; la scelta del 2.2c non ne tiene conto "
                  "(usa la semplicità del modello), ma la differenza va citata se il costo conta.")
    knn = tempi[tempi["modello"] == "kNN"]
    if len(knn):
        testo += (f" Il kNN non addestra quasi nulla ({knn['solo modello [s]'].min():.3f} s) ma paga in predizione "
                  f"({knn['predizione 4.000 utenti [s]'].min():.2f} s per 4.000 utenti, contro "
                  f"{lin['predizione 4.000 utenti [s]'].median():.2f} s dei modelli lineari).")
    return testo


def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    configura_log("s2_2_verifiche")

    train, test = carica_split()
    logreg = verifica_logreg_default(train, test)
    logreg.to_csv(TAB / "verifica_convergenza_logreg_default.csv", index=False)
    tempi = verifica_tempi(train)
    tempi.to_csv(TAB / "verifica_tempi_candidate.csv", index=False)
    non_conv = tempi[tempi["converge"] == "NO"]

    testo = f"""# ML4N Project 7 — Sezione 2.2: verifiche di convergenza e tempi (punti 2.2a e 2.2c)

Queste verifiche non cambiano la pipeline scelta nel 2.2c.

## A. Logistic Regression di default: convergenza
Il risultato richiesto dal punto 2.2a resta quello con i default (max_iter = 100). Qui la stessa
configurazione con max_iter = {MAX_ITER_ALTO:,} [S9, p. 22: criterio di arresto].

{md(logreg)}

**Conclusione.** {conclusione_a(logreg)}

## B. Configurazioni candidate: costo misurato da sole e convergenza
Configurazioni entro una deviazione standard dalla migliore, più la migliore di ogni modello (pipeline salvate dal
2.2c). Ognuna è riaddestrata {RIPETIZIONI} volte da sola sui {len(train):,} utenti di training; tempi mediani,
vettorizzazione e modello misurati separatamente. La predizione è misurata sugli stessi utenti di training.

{md(tempi)}

**Conclusione.** {conclusione_b(tempi)}

Configurazioni che non convergono: {len(non_conv)}{'' if non_conv.empty else ' (vedi colonna "converge")'}.
"""
    (RISULTATI / "report_s2_2_verifiche.md").write_text(testo, encoding="utf-8")
    log.info("FINE. Report: %s", RISULTATI / "report_s2_2_verifiche.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.2 (verifiche)")
