#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.2c: tuning degli iperparametri con cross-validation.

Procedura (8_Metrics_Hyperparameter_tuning, 7_ModelValidationSelection):
  - GridSearchCV sull'INTERA pipeline (vettorizzazione + modello), con StratifiedKFold a 5 fold sui soli
    4.000 utenti di training: il test set non viene mai usato per scegliere;
  - si ottimizzano anche gli iperparametri del PREPROCESSING (slide 35): rappresentazione (BoW / TF-IDF),
    MIN_DF, MAX_DF; per i modelli: C e class_weight (LogReg, SVM), k, la distanza e il peso dei vicini (kNN);
  - griglie in scala logaritmica (slide 36);
  - metrica: macro-F1 (classi 73/27); si registrano anche accuracy, punteggio di training e tempo di training.

Scelta finale ("entro una deviazione standard, la piu' semplice"):
  1. si prende la configurazione con la macro-F1 media di validazione piu' alta e la sua deviazione standard
     tra i fold; tutte le configurazioni con media >= migliore - 1 dev. std sono candidate, perche' da quella
     migliore non si distinguono (7_ModelValidationSelection, slide 41: la dev. std tra i fold descrive la
     variabilita', non e' un intervallo di confidenza, quindi la regola resta un'euristica);
  2. per ogni modello si prende la candidata PIU' SEMPLICE: regolarizzazione piu' forte (C piu' piccolo per
     Logistic Regression e Linear SVM, k piu' grande per il kNN), poi vocabolario piu' piccolo (min_df piu' alto,
     max_df piu' basso). Tra configurazioni equivalenti il modello piu' semplice ha meno varianza [S7, pp. 31-32];
  3. tra le candidate piu' semplici dei diversi modelli si sceglie quella con la macro-F1 di validazione piu' alta
     (C della LogReg e C della SVM non sono confrontabili tra loro).
  Il tempo di training NON entra nella scelta: tra le candidate differisce di decimi di secondo ed e' dominato
  dalla vettorizzazione, uguale per tutte; e' solo riportato (e rimisurato da solo in s2_2_verifiche.py).

Il test si usa una volta per la pipeline scelta. Le migliori configurazioni degli altri modelli vengono valutate
sul test DOPO la scelta, solo a titolo informativo: non cambiano la scelta e il report lo dichiara.

Esecuzione, dalla cartella codice/ (dopo s2_1_dataset.py):
    python3 s2_2c_tuning.py                          # griglia completa (consigliato sul cluster)
    ML4N_GRIGLIA=ridotta python3 s2_2c_tuning.py     # prova veloce con pochi valori
"""

from __future__ import annotations

import logging
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from comune import (ETICHETTE, FIG, FILE_MODELLO, MAX_DF, MAX_ITER_LOGREG, MAX_ITER_SVM, MIN_DF, N_FOLD, N_JOBS,
                    RISULTATI, SEED, TAB, TfidfSlide, carica_split, configura_log, controlla_convergenza, crea_cv,
                    crea_pipeline, esegui, intervallo_bootstrap, md)

CV = crea_cv()
FILE_CANDIDATE = RISULTATI / "tuning_candidate.joblib"      # pipeline non addestrate, rilette da s2_2_verifiche.py
RIDOTTA = os.environ.get("ML4N_GRIGLIA", "").strip().lower() == "ridotta"
log = logging.getLogger("ML4N")

# Rappresentazione come iperparametro: con 'passthrough' il passo TF-IDF viene saltato e resta la BoW.
RAPPRESENTAZIONE = [TfidfSlide(), "passthrough"]
PREPROCESSING = {"bow__min_df": [5, 10, 20], "bow__max_df": [0.5, 0.7, 1.0], "tfidf": RAPPRESENTAZIONE}
if RIDOTTA:
    PREPROCESSING = {"bow__min_df": [MIN_DF], "bow__max_df": [MAX_DF], "tfidf": RAPPRESENTAZIONE}

GRIGLIE = {
    "Logistic Regression": {
        # max_iter alto: con i conteggi non standardizzati lbfgs converge lentamente (lab_5)
        "modello": LogisticRegression(max_iter=MAX_ITER_LOGREG, random_state=SEED),
        # griglia estesa verso C piccoli: una prima ricerca su [0.001, 1] aveva il migliore sul bordo (0.001);
        # C = 1 (il default) incluso per confrontare con il 2.2a sulla stessa griglia.
        # Estesa anche verso C grandi (10, 100): la validation curve del 2.2b (senza class_weight) risale a C = 100
        # (0.739 contro 0.7295 del migliore senza class_weight su [1e-5, 1]); la griglia deve coprire quel tratto
        "griglia": {**PREPROCESSING,
                    "modello__C": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100] if not RIDOTTA else [1e-4, 1e-2],
                    "modello__class_weight": [None, "balanced"]},
    },
    "Linear SVM": {
        "modello": LinearSVC(max_iter=MAX_ITER_SVM, random_state=SEED),
        # griglia estesa verso C piccoli: una prima ricerca su [0.0001, 1] aveva il migliore sul bordo (0.0001)
        "griglia": {**PREPROCESSING, "modello__C": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1] if not RIDOTTA else [1e-5, 1e-3],
                    "modello__class_weight": [None, "balanced"]},
    },
    "kNN": {
        "modello": KNeighborsClassifier(),
        # coseno: confronta la direzione dei vettori (cosa scrive l'utente), non la lunghezza (quanto scrive)
        "griglia": {**{k: v for k, v in PREPROCESSING.items() if k != "bow__max_df"}, "bow__max_df": [MAX_DF],
                    # estesa verso k grandi: una prima ricerca su [5, 51] aveva il migliore sul bordo (51)
                    "modello__n_neighbors": [11, 21, 51, 101, 201] if not RIDOTTA else [51],
                    "modello__metric": ["euclidean", "cosine"],
                    "modello__weights": ["uniform", "distance"] if not RIDOTTA else ["uniform"]},
    },
}
IPERPARAMETRI = ["rappresentazione", "min_df", "max_df", "C", "class_weight", "n_neighbors", "metric", "weights"]


def nome_rappresentazione(v) -> str:
    return "TF-IDF" if isinstance(v, TfidfSlide) else "BoW"


def esegui_ricerche(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    risultati, ricerche = [], {}
    for nome, g in GRIGLIE.items():
        n_comb = int(np.prod([len(v) for v in g["griglia"].values()]))
        log.info("%s: %d combinazioni x %d fold = %d addestramenti", nome, n_comb, N_FOLD, N_FOLD * n_comb)
        t0 = time.perf_counter()
        ricerca = GridSearchCV(crea_pipeline("tfidf", g["modello"]), g["griglia"], cv=CV,
                               scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"}, refit="macro_f1",
                               return_train_score=True, n_jobs=N_JOBS, error_score="raise")
        ricerca.fit(train["doc"], train["gender"])
        log.info("%s: %.0f s — migliore macro-F1 CV %.4f con %s", nome, time.perf_counter() - t0,
                 ricerca.best_score_, {k: (nome_rappresentazione(v) if k == "tfidf" else v)
                                       for k, v in ricerca.best_params_.items()})
        ricerche[nome] = ricerca
        controlla_bordi(nome, ricerca)

        cv = pd.DataFrame(ricerca.cv_results_)
        tab = pd.DataFrame({
            "modello": nome,
            "rappresentazione": cv["param_tfidf"].map(nome_rappresentazione),
            # None -> "nessuno": con astype(str) resterebbe un valore mancante, e "None" nei CSV viene riletto come NaN.
            # cv_results_ puo' gia' restituire None come NaN (nel run sul cluster la tabella di sensibilita' mostrava
            # "nan: 0.7295"): si controllano entrambi i casi
            **{c.replace("param_", "").replace("bow__", "").replace("modello__", ""):
               cv[c].map(lambda v: "nessuno" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
               for c in cv.columns if c.startswith("param_") and c != "param_tfidf"},
            "macro-F1 validazione": cv["mean_test_macro_f1"].round(4),
            "dev. std validazione": cv["std_test_macro_f1"].round(4),
            "macro-F1 training": cv["mean_train_macro_f1"].round(4),
            "accuracy validazione": cv["mean_test_accuracy"].round(4),
            "tempo training [s]": cv["mean_fit_time"].round(2),
            "indice": np.arange(len(cv)),
        }).sort_values("macro-F1 validazione", ascending=False)
        tab.to_csv(TAB / f"tuning_cv_{nome.lower().replace(' ', '_')}.csv", index=False)
        risultati.append(tab)
    return pd.concat(risultati, ignore_index=True), ricerche


def controlla_bordi(nome: str, ricerca: GridSearchCV) -> None:
    """Un iperparametro numerico migliore sul bordo della griglia suggerisce di allargarla."""
    for p, valori in ricerca.param_grid.items():
        numerici = [v for v in valori if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numerici) < 2 or len(numerici) != len(valori):
            continue
        v = ricerca.best_params_[p]
        if v in (min(numerici), max(numerici)):
            log.warning("%s: il migliore %s = %g e' sul bordo della griglia %s", nome, p, v, numerici)


def complessita(r: pd.Series) -> tuple:
    """Chiave di ordinamento: valori piu' piccoli = configurazione piu' semplice."""
    if r["modello"] == "kNN":
        reg = -float(r["n_neighbors"])          # piu' vicini = decisione piu' mediata = piu' semplice
    else:
        reg = float(r["C"])                     # C piccolo = regolarizzazione piu' forte
    return reg, -float(r["min_df"]), float(r["max_df"])


def scegli(tutti: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Entro 1 dev. std dalla migliore; per ogni modello la piu' semplice; tra queste la macro-F1 CV piu' alta."""
    migliore = tutti.sort_values("macro-F1 validazione", ascending=False).iloc[0]
    soglia = migliore["macro-F1 validazione"] - migliore["dev. std validazione"]
    candidate = tutti[tutti["macro-F1 validazione"] >= soglia].copy()
    candidate["chiave"] = candidate.apply(complessita, axis=1)
    candidate = candidate.sort_values(["modello", "chiave"])
    semplici = candidate.groupby("modello", sort=False).head(1)
    scelta = semplici.sort_values("macro-F1 validazione", ascending=False).iloc[0]
    candidate["ruolo"] = "candidata"
    candidate.loc[semplici.index, "ruolo"] = "piu' semplice del modello"
    candidate.loc[scelta.name, "ruolo"] = "scelta nel 2.2c"
    candidate = candidate.drop(columns="chiave")
    candidate.to_csv(TAB / "tuning_candidate_entro_1std.csv", index=False)
    log.info("Migliore assoluta: %s %s, macro-F1 %.4f ± %.4f; %d configurazioni entro 1 dev. std (soglia %.4f)",
             migliore["modello"], migliore["rappresentazione"], migliore["macro-F1 validazione"],
             migliore["dev. std validazione"], len(candidate), soglia)
    return scelta, candidate


def pipeline_da_riga(riga: pd.Series, ricerche: dict):
    ricerca = ricerche[riga["modello"]]
    params = ricerca.cv_results_["params"][int(riga["indice"])]
    pipe = clone(ricerca.estimator).set_params(**params)
    return pipe, params


def migliori_per_modello(tutti: pd.DataFrame) -> pd.DataFrame:
    righe = tutti.sort_values("macro-F1 validazione", ascending=False).groupby("modello", sort=False).head(1)
    righe.drop(columns="indice").to_csv(TAB / "tuning_migliori_per_modello.csv", index=False)
    return righe


def sensibilita(tutti: pd.DataFrame) -> pd.DataFrame:
    """Come varia la prestazione: per ogni iperparametro, la migliore macro-F1 CV ottenibile con ciascun valore.

    L'ampiezza (massimo - minimo di questi migliori) dice quanto conta l'iperparametro, a parita' di scelta
    ottimale degli altri; va confrontata con la dev. std tra i fold.
    """
    righe = []
    for modello, d in tutti.groupby("modello", sort=False):
        std = d.sort_values("macro-F1 validazione", ascending=False)["dev. std validazione"].iloc[0]
        for p in IPERPARAMETRI:
            if p not in d.columns or d[p].isna().all() or d[p].nunique() < 2:
                continue
            per_valore = d.groupby(p)["macro-F1 validazione"].max()
            try:
                per_valore = per_valore.sort_index(key=lambda i: i.astype(float))
            except ValueError:
                pass
            ampiezza = per_valore.max() - per_valore.min()
            righe.append({"modello": modello, "iperparametro": p,
                          "migliore macro-F1 CV per valore": ", ".join(f"{k}: {v:.4f}" for k, v in per_valore.items()),
                          "ampiezza": round(ampiezza, 4), "dev. std della migliore": std,
                          "conta?": "si'" if ampiezza > std else "entro il rumore"})
    tab = pd.DataFrame(righe)
    tab.to_csv(TAB / "tuning_sensibilita_iperparametri.csv", index=False)
    return tab


def heatmap(tutti: pd.DataFrame, modello: str, riga_x: str, col_y: str) -> None:
    """Macro-F1 di validazione per due iperparametri, con gli altri fissati al loro valore migliore."""
    d = tutti[tutti["modello"] == modello]
    migliore = d.iloc[0]
    fissi = [c for c in IPERPARAMETRI if c in d.columns and c not in (riga_x, col_y) and d[c].notna().all()]
    for c in fissi:
        d = d[d[c] == migliore[c]]
    piv = d.pivot_table(index=col_y, columns=riga_x, values="macro-F1 validazione")
    if piv.shape[0] < 2 or piv.shape[1] < 2:
        log.warning("Heatmap %s saltata: la griglia ha meno di 2 valori per %s o %s", modello, riga_x, col_y)
        return
    for asse in ("index", "columns"):
        try:        # gli assi numerici in ordine numerico; quelli testuali (metric) restano come sono
            ordine = sorted(getattr(piv, asse), key=float)
            piv = piv.reindex(ordine) if asse == "index" else piv.reindex(columns=ordine)
        except ValueError:
            pass
    fig, ax = plt.subplots(figsize=(1.3 * piv.shape[1] + 2.5, 0.8 * piv.shape[0] + 1.8))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iat[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if piv.iat[i, j] > piv.to_numpy().mean() else "black")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.set_xlabel(riga_x); ax.set_ylabel(col_y)
    ax.set_title(f"{modello}: macro-F1 di validazione (CV {N_FOLD} fold)\naltri iperparametri: "
                 + ", ".join(f"{c}={migliore[c]}" for c in fissi), fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(FIG / f"tuning_heatmap_{modello.lower().replace(' ', '_')}.png", dpi=150, bbox_inches="tight")
    plt.close()


def valuta_test(nome: str, pipe, train: pd.DataFrame, test: pd.DataFrame, addestrare: bool = True,
                tempo_refit: float | None = None) -> tuple[dict, str, np.ndarray]:
    """Valuta sul test; con addestrare=False la pipeline e' gia' addestrata sul training (best_estimator_).

    In quel caso il tempo di training e' `tempo_refit` (GridSearchCV.refit_time_: il riaddestramento della
    migliore sul training completo), cosi' la colonna non resta vuota.
    """
    t_fit = float("nan") if tempo_refit is None else float(tempo_refit)
    if addestrare:
        t0 = time.perf_counter()
        pipe.fit(train["doc"], train["gender"])
        t_fit = time.perf_counter() - t0
    pred_tr, pred_te = pipe.predict(train["doc"]), pipe.predict(test["doc"])
    lo, hi = intervallo_bootstrap(test["gender"], pred_te)
    m = {"pipeline": nome, "macro-F1 training": round(f1_score(train["gender"], pred_tr, average="macro"), 4),
         "macro-F1 test": round(f1_score(test["gender"], pred_te, average="macro"), 4),
         "macro-F1 test IC95": f"{lo:.3f}–{hi:.3f}",
         "accuracy test": round(accuracy_score(test["gender"], pred_te), 4),
         "F1 femminile test": round(f1_score(test["gender"], pred_te, pos_label=1), 4),
         "tempo training [s]": round(t_fit, 2),
         "converge": controlla_convergenza(pipe.named_steps["modello"], nome)}
    cr = classification_report(test["gender"], pred_te, labels=[0, 1], target_names=list(ETICHETTE.values()), digits=3)
    return m, cr, confusion_matrix(test["gender"], pred_te, labels=[0, 1])


def come_varia(tutti: pd.DataFrame, sens: pd.DataFrame) -> str:
    righe = []
    for modello, s in sens.groupby("modello", sort=False):
        contano = s[s["conta?"] == "si'"].sort_values("ampiezza", ascending=False)
        rumore = s[s["conta?"] != "si'"]
        righe.append(f"- **{modello}**: "
                     + ("contano " + ", ".join(f"{r['iperparametro']} (ampiezza {r['ampiezza']:.3f})" for _, r in contano.iterrows())
                        if len(contano) else "nessun iperparametro supera la variabilità tra i fold")
                     + ("; entro il rumore " + ", ".join(f"{r['iperparametro']} ({r['ampiezza']:.3f})" for _, r in rumore.iterrows())
                        if len(rumore) else "")
                     + f" (dev. std tra i fold della migliore: {s['dev. std della migliore'].iloc[0]:.3f}).")
    return "\n".join(righe)


def main() -> int:
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    configura_log("s2_2c")
    log.info("Griglia %s", "RIDOTTA (prova)" if RIDOTTA else "completa")

    train, test = carica_split()
    tutti, ricerche = esegui_ricerche(train)
    migliori = migliori_per_modello(tutti)
    log.info("Migliori configurazioni per modello (CV):\n%s", migliori.to_string(index=False))
    sens = sensibilita(tutti)
    log.info("Sensibilita' agli iperparametri:\n%s", sens.to_string(index=False))

    for modello, x, y in (("Logistic Regression", "C", "min_df"), ("Linear SVM", "C", "min_df"),
                          ("kNN", "n_neighbors", "metric")):
        heatmap(tutti, modello, x, y)

    scelta, candidate = scegli(tutti)
    # Pipeline non addestrate delle candidate, per s2_2_verifiche.py (niente ricostruzione a mano dai CSV)
    joblib.dump([{"ruolo": r["ruolo"], "modello": r["modello"], "riga": r.drop(labels=["ruolo"]),
                  "pipeline": pipeline_da_riga(r, ricerche)[0]}
                 for _, r in pd.concat([candidate, migliori.assign(ruolo="migliore del modello")]).iterrows()],
                FILE_CANDIDATE)

    pipe_scelta, params = pipeline_da_riga(scelta, ricerche)
    m_scelta, cr_scelta, cm_scelta = valuta_test(f"{scelta['modello']} ({scelta['rappresentazione']}) — SCELTA",
                                                 pipe_scelta, train, test)
    joblib.dump(pipe_scelta, FILE_MODELLO)
    log.info("Pipeline scelta: %s\nTest:\n%s\n%s", params, cr_scelta, cm_scelta)

    # Solo a titolo informativo, DOPO la scelta: test delle migliori configurazioni degli altri modelli.
    # best_estimator_ e' gia' riaddestrata sul training completo (refit), quindi non si riaddestra.
    informativi = []
    for _, riga in migliori.iterrows():
        if riga["modello"] == scelta["modello"]:
            continue
        ricerca = ricerche[riga["modello"]]
        m, _, _ = valuta_test(f"{riga['modello']} ({riga['rappresentazione']}) — informativo",
                              ricerca.best_estimator_, train, test, addestrare=False,
                              tempo_refit=getattr(ricerca, "refit_time_", None))
        informativi.append(m)
    finale = pd.DataFrame([m_scelta] + informativi)
    finale.to_csv(TAB / "tuning_test_finale.csv", index=False)

    # Confronto con i default (2.2a) e peso del bilanciamento delle classi, entrambi letti dalla CV
    confronto = ""
    f_default = TAB / "metriche_default.csv"
    if f_default.is_file():
        default = pd.read_csv(f_default)
        d = default[(default["modello"] == scelta["modello"]) & (default["rappresentazione"] == scelta["rappresentazione"])
                    & (default["insieme"] == "test")]
        if len(d):
            confronto = (f"Con i parametri di default la stessa combinazione aveva macro-F1 test "
                         f"{d['macro-F1'].iloc[0]:.3f} (punto 2.2a).")
    else:
        log.warning("Manca %s: il report non confronta la scelta con i default del 2.2a", f_default)
    pesi = (tutti[tutti["modello"] != "kNN"].groupby(["modello", "class_weight"])["macro-F1 validazione"].max()
            .unstack().round(4).reset_index())

    sc = scelta
    informativi_sopra = [m for m in informativi if m["macro-F1 test"] > m_scelta["macro-F1 test"]]
    nota_informativi = ""
    if informativi_sopra:
        lo_scelta = float(m_scelta["macro-F1 test IC95"].split("–")[0])
        hi_scelta = float(m_scelta["macro-F1 test IC95"].split("–")[1])
        nota_informativi = (
            "Sul test " + ", ".join(f"{m['pipeline'].split(' — ')[0]} ({m['macro-F1 test']:.3f})" for m in informativi_sopra)
            + f" supera la pipeline scelta ({m_scelta['macro-F1 test']:.3f}). Questi numeri sono stati guardati dopo la "
              "scelta e non la cambiano: scegliere guardando il test lo trasformerebbe in un insieme di validazione "
              "[S7, pp. 53–54]. "
            + ("Le differenze stanno dentro l'intervallo bootstrap della scelta "
               f"({lo_scelta:.3f}–{hi_scelta:.3f}): con 1.000 utenti di test non sono distinguibili."
               if all(m["macro-F1 test"] <= hi_scelta for m in informativi_sopra) else
               "Almeno una differenza supera l'intervallo bootstrap della scelta: va discussa come limite della "
               "regola di scelta, senza rifare la scelta sul test."))

    cm_df = pd.DataFrame(cm_scelta, index=["vero maschile", "vero femminile"], columns=["pred. maschile", "pred. femminile"])
    testo = f"""# ML4N Project 7 — Sezione 2.2c: tuning con cross-validation

Griglia: {"RIDOTTA (prova)" if RIDOTTA else "completa"}. CV stratificata a {N_FOLD} fold sui {len(train):,} utenti di training,
metrica macro-F1 [S8, pp. 35–38; S7, pp. 37–41]. Griglie complete: `tables/tuning_cv_*.csv`.

## Migliore configurazione di ogni modello (validazione)
{md(migliori.drop(columns="indice"))}

## Come varia la prestazione
Per ogni iperparametro, la migliore macro-F1 di CV ottenibile con ciascun suo valore (gli altri iperparametri al
loro valore migliore); "ampiezza" = differenza tra il valore migliore e il peggiore, confrontata con la dev. std
tra i fold.

{come_varia(tutti, sens)}

{md(sens)}

Peso delle classi (migliore macro-F1 CV con e senza `class_weight = balanced`):

{md(pesi)}

Heatmap: `figures/tuning_heatmap_logistic_regression.png`, `figures/tuning_heatmap_linear_svm.png`,
`figures/tuning_heatmap_knn.png` (macro-F1 per due iperparametri, gli altri fissati al valore migliore).

## Scelta
Regola: tra le configurazioni con macro-F1 di validazione entro una deviazione standard dalla migliore
(da questa non si distinguono [S7, p. 41]), per ogni modello la più semplice (C più piccolo, k più grande, poi
vocabolario più piccolo); tra queste, quella con la macro-F1 di validazione più alta. Il tempo di training non
entra nella scelta; il costo delle candidate, misurato a parte senza concorrenza, è in `report_s2_2_verifiche.md`
(sezione B). La dev. std tra i fold, e quindi la soglia, dipende dalla partizione in fold: la sezione C dello stesso
report ripete la CV con altre partizioni e dice se la scelta regge. Candidate:
`tables/tuning_candidate_entro_1std.csv` ({len(candidate)} configurazioni).

**Pipeline scelta: {sc['modello']} con {sc['rappresentazione']}** — macro-F1 CV {sc['macro-F1 validazione']:.4f} ± {sc['dev. std validazione']:.4f}.
Parametri: `{ {k: (nome_rappresentazione(v) if k == 'tfidf' else v) for k, v in params.items()} }`

## Valutazione finale sul test
{md(finale)}

IC95: intervallo bootstrap al 95% della macro-F1, ricampionando gli utenti di test (da verificare con il materiale
del corso). Le righe "informativo" sono state valutate dopo la scelta (modelli già riaddestrati dalla grid
search: il loro tempo di training è quello del riaddestramento finale della grid search, `refit_time_`).
{nota_informativi}

{confronto} Il guadagno rispetto ai default combina più fattori scelti insieme (C, peso delle classi, soglie del
vocabolario): la tabella "Come varia la prestazione" dice quali contano davvero.

Confusion matrix della pipeline scelta (test):

{md(cm_df.reset_index().rename(columns={"index": ""}))}

```
{cr_scelta}
```
"""
    (RISULTATI / "report_s2_2c.md").write_text(testo, encoding="utf-8")
    log.info("Test finale:\n%s", finale.to_string(index=False))
    log.info("FINE. Report: %s — pipeline salvata in %s", RISULTATI / "report_s2_2c.md", FILE_MODELLO)
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.2c")
