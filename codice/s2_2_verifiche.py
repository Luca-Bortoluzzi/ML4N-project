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
   Misura (scelta tecnica, non dal corso: e' la prassi della documentazione di timeit di Python): sul cluster
   condiviso il primo run ha dato tempi della LogReg con dev. std fino a 3 s su una mediana di 3-6 s, mentre la
   stessa misura con min_df = 20 dava 0.25 s. Per ridurre il rumore esterno: un solo thread BLAS/OpenMP durante
   la misura (niente sovrascrittura tra librerie), RIPETIZIONI ripetizioni e, come valore di riferimento, il
   tempo MINIMO (il rumore puo' solo allungare una misura, mai accorciarla); mediana e dev. std restano nella
   tabella, e una misura con dev. std > SOGLIA_INSTABILE x mediana e' segnata come instabile.

C. Stabilita' della cross-validation rispetto alla partizione in fold (punto 2.2c).
   La regola "entro una deviazione standard" del 2.2c e i giudizi "entro il rumore" usano la dev. std tra i
   fold di UNA partizione (seme SEED). Nel 2.3b, togliendo appena 4 utenti su 4.000, la dev. std della stessa
   pipeline passa da 0.0087 a 0.0198: la dev. std dipende dalla partizione. Qui la configurazione scelta e la
   migliore di ogni modello vengono rivalutate con la stessa k-fold stratificata (7_ModelValidationSelection)
   su SEMI_PARTIZIONI partizioni diverse (la prima e' quella del 2.2c), solo sugli utenti di training. Ripetere
   la k-fold con partizioni diverse: da verificare con il materiale del corso. La verifica non cambia la
   scelta: dice quanto sono stabili la media, la dev. std e la distanza tra scelta e migliore.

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
from sklearn.model_selection import cross_validate
from threadpoolctl import threadpool_limits          # dipendenza di scikit-learn, gia' installata con esso

from comune import (N_JOBS, RISULTATI, SEED, TAB, addestra, carica_split, configura_log, controlla_convergenza,
                    crea_cv, crea_pipeline, esegui, md)

FILE_CANDIDATE = RISULTATI / "tuning_candidate.joblib"       # da s2_2c_tuning.py
RIPETIZIONI = 5
SOGLIA_INSTABILE = 0.25          # dev. std / mediana oltre cui la misura del tempo e' segnata come instabile
SEMI_PARTIZIONI = [SEED + k for k in range(5)]                # SEED = la partizione usata nel 2.2c
RUOLI_STABILITA = ("scelta nel 2.2c", "migliore del modello")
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
    visti, righe = {}, []            # chiave della configurazione -> posizione della sua riga in `righe`
    for i, c in enumerate(candidate):
        chiave = (c["modello"], int(c["riga"]["indice"]))
        if chiave in visti:
            # La migliore di un modello puo' essere anche una candidata: non si misura due volte, ma la riga gia'
            # misurata prende anche questo ruolo (cosi' la tabella dice quale candidata e' la migliore)
            gia = righe[visti[chiave]]
            if c["ruolo"] not in gia["ruolo"]:
                gia["ruolo"] = f"{gia['ruolo']} + {c['ruolo']}"
            log.info("%d/%d %s (%s): stessa configurazione della riga gia' misurata, non ripetuta; ruolo ora '%s'",
                     i + 1, len(candidate), c["modello"], c["ruolo"], gia["ruolo"])
            continue
        visti[chiave] = len(righe)
        t_vett, t_mod, t_pred = [], [], []
        with threadpool_limits(limits=1):          # un thread: niente concorrenza tra BLAS/OpenMP durante la misura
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
        mediana_mod, std_mod = float(np.median(t_mod)), float(np.std(t_mod))
        r = c["riga"]
        righe.append({
            "ruolo": c["ruolo"], "modello": c["modello"],
            **{k: r[k] for k in ["rappresentazione", "min_df", "max_df", "C", "class_weight", "n_neighbors", "metric",
                                 "weights"] if k in r.index},
            "macro-F1 validazione": r["macro-F1 validazione"], "dev. std validazione": r["dev. std validazione"],
            "vettorizzazione [s]": round(float(np.min(t_vett)), 3),
            "solo modello [s]": round(float(np.min(t_mod)), 3),
            "solo modello, mediana [s]": round(mediana_mod, 3),
            "solo modello, dev. std [s]": round(std_mod, 3),
            "misura stabile": "si'" if std_mod <= SOGLIA_INSTABILE * mediana_mod else "NO",
            "predizione 4.000 utenti [s]": round(float(np.min(t_pred)), 3),
            "iterazioni": iterazioni(pipe) if iterazioni(pipe) is not None else "—",
            "converge": controlla_convergenza(pipe.named_steps["modello"], f"{c['modello']} (candidata {i})"),
        })
        log.info("%d/%d %s", i + 1, len(candidate), righe[-1])
        if righe[-1]["misura stabile"] == "NO":
            log.warning("%s (candidata %d): tempo instabile, dev. std %.3f s su mediana %.3f s", c["modello"], i,
                        std_mod, mediana_mod)
    return pd.DataFrame(righe)


def conclusione_b(tempi: pd.DataFrame) -> str:
    cand = tempi[tempi["ruolo"] != "migliore del modello"]
    lin = cand[cand["modello"] != "kNN"]
    if lin.empty:
        return "Nessuna candidata lineare: niente da confrontare sul costo del modello."
    spread = lin["solo modello [s]"].max() - lin["solo modello [s]"].min()
    rumore = lin["solo modello, dev. std [s]"].max()
    testo = (f"Tra le candidate lineari il solo addestramento del modello (tempo minimo su {RIPETIZIONI} ripetizioni) va "
             f"da {lin['solo modello [s]'].min():.3f} a {lin['solo modello [s]'].max():.3f} s (dev. std tra le "
             f"ripetizioni fino a {rumore:.3f} s), mentre la vettorizzazione, comune a tutte, richiede "
             f"{cand['vettorizzazione [s]'].median():.2f} s. ")
    instabili = tempi[tempi["misura stabile"] == "NO"]
    if len(instabili):
        testo += (f"{len(instabili)} misure su {len(tempi)} restano instabili (dev. std > {SOGLIA_INSTABILE:.0%} della "
                  "mediana) anche con un solo thread: sul cluster condiviso altri processi disturbano la misura, e "
                  "per queste configurazioni il tempo è solo indicativo. ")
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


# ----------------------------------------------------------------------------------------------- C
def verifica_partizioni(train: pd.DataFrame) -> pd.DataFrame:
    """Stessa k-fold stratificata del 2.2c ripetuta con SEMI_PARTIZIONI partizioni diverse, sui soli utenti di training."""
    candidate = joblib.load(FILE_CANDIDATE)
    scelte, visti = [], set()
    for c in candidate:
        chiave = (c["modello"], int(c["riga"]["indice"]))
        if c["ruolo"] in RUOLI_STABILITA and chiave not in visti:
            visti.add(chiave)
            scelte.append(c)
    if not any(c["ruolo"] == "scelta nel 2.2c" for c in scelte):
        raise ValueError(f"Nessuna configurazione con ruolo 'scelta nel 2.2c' in {FILE_CANDIDATE}")
    righe = []
    for c in scelte:
        for seme in SEMI_PARTIZIONI:
            cv = cross_validate(clone(c["pipeline"]), train["doc"], train["gender"], scoring="f1_macro",
                                cv=crea_cv(seme), n_jobs=N_JOBS, error_score="raise")
            f1 = cv["test_score"]
            righe.append({"ruolo": c["ruolo"], "modello": c["modello"],
                          "rappresentazione": c["riga"]["rappresentazione"], "indice": int(c["riga"]["indice"]),
                          "seme partizione": seme,
                          # np.std come GridSearchCV (std_test_score): stessa definizione del 2.2c
                          "macro-F1 CV": round(float(np.mean(f1)), 4), "dev. std tra i fold": round(float(np.std(f1)), 4)})
            log.info("Partizione %d — %s (%s): %s", seme, c["modello"], c["ruolo"], righe[-1])
    return pd.DataFrame(righe)


def riassunto_partizioni(part: pd.DataFrame) -> pd.DataFrame:
    g = part.groupby(["ruolo", "modello", "rappresentazione", "indice"], sort=False)
    return g.agg(**{"macro-F1 CV media": ("macro-F1 CV", "mean"),
                    "dev. std della media tra le partizioni": ("macro-F1 CV", "std"),
                    "macro-F1 CV min": ("macro-F1 CV", "min"), "macro-F1 CV max": ("macro-F1 CV", "max"),
                    "dev. std tra i fold, min": ("dev. std tra i fold", "min"),
                    "dev. std tra i fold, max": ("dev. std tra i fold", "max")}).round(4).reset_index().drop(columns="indice")


def entro_soglia(part: pd.DataFrame) -> pd.DataFrame:
    """Per ogni partizione: la scelta del 2.2c e' ancora entro 1 dev. std dalla migliore assoluta del 2.2c?"""
    migliori = part[part["ruolo"] == "migliore del modello"]
    seme0 = migliori[migliori["seme partizione"] == SEED]
    chiave_migliore = seme0.sort_values("macro-F1 CV", ascending=False).iloc[0][["modello", "indice"]]
    righe = []
    for seme, d in part.groupby("seme partizione"):
        m = d[(d["modello"] == chiave_migliore["modello"]) & (d["indice"] == chiave_migliore["indice"])].iloc[0]
        s = d[d["ruolo"] == "scelta nel 2.2c"].iloc[0]
        soglia = m["macro-F1 CV"] - m["dev. std tra i fold"]
        righe.append({"seme partizione": seme, "migliore del 2.2c": m["macro-F1 CV"],
                      "dev. std della migliore": m["dev. std tra i fold"], "soglia (migliore - 1 dev. std)": round(soglia, 4),
                      "scelta del 2.2c": s["macro-F1 CV"], "scelta - migliore": round(s["macro-F1 CV"] - m["macro-F1 CV"], 4),
                      "scelta entro la soglia": "si'" if s["macro-F1 CV"] >= soglia else "NO"})
    return pd.DataFrame(righe)


def conclusione_c(riass: pd.DataFrame, soglie: pd.DataFrame) -> str:
    n = len(soglie)
    dentro = int((soglie["scelta entro la soglia"] == "si'").sum())
    std_min, std_max = riass["dev. std tra i fold, min"].min(), riass["dev. std tra i fold, max"].max()
    var_media = riass["dev. std della media tra le partizioni"].max()
    diff = soglie["scelta - migliore"]
    testo = (f"Cambiando solo la partizione in fold, la dev. std tra i fold delle stesse configurazioni va da "
             f"{std_min:.4f} a {std_max:.4f}, e la macro-F1 CV media di una configurazione si sposta fino a "
             f"{var_media:.4f} (dev. std tra le {n} partizioni). La soglia \"entro 1 dev. std\" del 2.2c e i giudizi "
             "\"entro il rumore\" dipendono quindi dalla partizione: differenze di qualche millesimo tra configurazioni "
             "non sono una classifica. ")
    testo += (f"Sulla stessa partizione la scelta del 2.2c dista dalla migliore {diff.mean():+.4f} in media "
              f"(da {diff.min():+.4f} a {diff.max():+.4f}) ed è entro la soglia in {dentro} partizioni su {n}. ")
    if dentro == n:
        testo += "La scelta della configurazione più semplice regge al cambio di partizione."
    elif dentro >= n / 2:
        testo += ("La scelta regge nella maggior parte delle partizioni, ma è al limite: nel report va presentata come "
                  "una delle configurazioni equivalenti, non come la migliore.")
    else:
        testo += ("Nella maggior parte delle partizioni la scelta esce dalla soglia: la regola di selezione del 2.2c "
                  "va rivista con il gruppo.")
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
    part = verifica_partizioni(train)
    part.to_csv(TAB / "verifica_partizioni_cv.csv", index=False)
    riass = riassunto_partizioni(part)
    riass.to_csv(TAB / "verifica_partizioni_riassunto.csv", index=False)
    soglie = entro_soglia(part)
    soglie.to_csv(TAB / "verifica_partizioni_soglia.csv", index=False)
    log.info("Stabilita' rispetto alla partizione:\n%s\n%s", riass.to_string(index=False), soglie.to_string(index=False))

    testo = f"""# ML4N Project 7 — Sezione 2.2: verifiche di convergenza e tempi (punti 2.2a e 2.2c)

Queste verifiche non cambiano la pipeline scelta nel 2.2c.

## A. Logistic Regression di default: convergenza
Il risultato richiesto dal punto 2.2a resta quello con i default (max_iter = 100). Qui la stessa
configurazione con max_iter = {MAX_ITER_ALTO:,} [S9, p. 22: criterio di arresto].

{md(logreg)}

**Conclusione.** {conclusione_a(logreg)}

## B. Configurazioni candidate: costo misurato da sole e convergenza
Configurazioni entro una deviazione standard dalla migliore, più la migliore di ogni modello (pipeline salvate dal
2.2c). Ognuna è riaddestrata {RIPETIZIONI} volte da sola sui {len(train):,} utenti di training, con un solo thread
BLAS/OpenMP; vettorizzazione e modello misurati separatamente. I tempi riportati sono il minimo sulle ripetizioni
(il rumore del cluster condiviso può solo allungare una misura); per il modello ci sono anche mediana e dev. std,
e "misura stabile" = NO se la dev. std supera il {SOGLIA_INSTABILE:.0%} della mediana. La predizione è misurata
sugli stessi utenti di training.

{md(tempi)}

**Conclusione.** {conclusione_b(tempi)}

Configurazioni che non convergono: {len(non_conv)}{'' if non_conv.empty else ' (vedi colonna "converge")'}.

## C. Stabilità della cross-validation rispetto alla partizione in fold
La configurazione scelta nel 2.2c e la migliore di ogni modello, rivalutate con la stessa 5-fold stratificata
(7_ModelValidationSelection) su {len(SEMI_PARTIZIONI)} partizioni diverse dei soli utenti di training (semi
{SEMI_PARTIZIONI[0]}–{SEMI_PARTIZIONI[-1]}; {SEED} è la partizione del 2.2c). Ripetere la k-fold con partizioni diverse:
da verificare con il materiale del corso.

{md(riass)}

Per ogni partizione, la scelta del 2.2c rispetto alla migliore assoluta del 2.2c (stessi fold):

{md(soglie)}

**Conclusione.** {conclusione_c(riass, soglie)}

Tabelle: `tables/verifica_partizioni_cv.csv` (ogni partizione), `tables/verifica_partizioni_riassunto.csv`,
`tables/verifica_partizioni_soglia.csv`.
"""
    (RISULTATI / "report_s2_2_verifiche.md").write_text(testo, encoding="utf-8")
    log.info("FINE. Report: %s", RISULTATI / "report_s2_2_verifiche.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.2 (verifiche)")
