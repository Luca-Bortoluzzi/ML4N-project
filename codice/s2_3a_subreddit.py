#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.3a: shortcut analysis con le feature dei subreddit.

Domanda della traccia: alcuni subreddit sono molto legati a un genere (AskMen, AskWomen, MakeupAddiction):
bastano i subreddit in cui un utente scrive per indovinarne il genere? E aggiunti al testo migliorano il modello?

Feature: per ogni utente, un vettore con una colonna per subreddit; il valore e' la FRAZIONE dei suoi
commenti scritti in quel subreddit (numero di commenti nel subreddit / numero totale di commenti).

Confronto, con lo stesso split 80/20 e la stessa metrica (macro-F1) della Sezione 2:
  A.  solo testo:                la pipeline scelta nel punto 2.2c (pipeline_migliore.joblib, iperparametri invariati);
  A'. solo testo, standardizzato: la stessa parte di testo, poi StandardScaler e modello ritarato in CV con la
                                 stessa griglia di C. E' il CONTROLLO di C: differisce da C solo per le feature dei
                                 subreddit, quindi C - A' misura l'effetto dei subreddit, al netto di scala e tuning;
  B.  solo subreddit:            lo stesso tipo di modello del 2.2c sulle frazioni dei subreddit;
  C.  testo + subreddit:         le due matrici affiancate, standardizzate, poi lo stesso tipo di modello.

Riferimenti alla teoria (S = pacco di slide, pagina del PDF; Note = note del corso):
  - Pipeline: tutto cio' che impara dai dati (elenco dei subreddit, vocabolario, idf, scala, modello) e'
    addestrato solo sul training, e dentro la CV solo sui fold di training [S7 p. 34, 44];
  - soglia min_utenti sui subreddit = selezione delle feature irrilevanti, come min_df per le parole [S3 p. 47];
  - iperparametri del modello E del preprocessing (min_utenti, scala) scelti insieme con grid search, scala
    logaritmica per C [S8 p. 35, 38], CV a 5 fold stratificata [S7 p. 37-41, 47; Note p. 54], metrica
    macro-F1 per le classi sbilanciate [S8 p. 20; Note p. 55];
  - scelta: configurazione con la macro-F1 di validazione piu' alta [S7 p. 50, 54]; poi riaddestramento sul
    training completo e una sola valutazione sul test [S7 p. 53-54; Note p. 146];
  - scala: per un modello lineare regolarizzato le feature vanno standardizzate, altrimenti la penalita' sui
    pesi dipende dalle unita' di misura [S10 p. 12]; serve quando le scale sono diverse [S3 p. 25, 59], come in
    "testo + subreddit" (TF-IDF fino a centinaia, frazioni in [0, 1]). Si usa lo StandardScaler dei lab
    [Note p. 26] senza sottrarre la media (with_mean=False): sottrarla renderebbe densa la matrice sparsa, e per
    un modello lineare con intercetta lo spostamento finisce nell'intercetta, perche'
    w.(x - mu)/sigma + b = w.x/sigma + (b - w.mu/sigma) [Note p. 47] (liblinear regolarizza anche l'intercetta,
    quindi l'equivalenza e' quasi esatta, non esatta). La normalizzazione min-max (MaxAbsScaler) e' scartata perche'
    sensibile agli outlier [S3 p. 56]: qui il massimo di molte parole viene da un solo utente con 19.534 commenti;
  - per "solo subreddit" le frazioni hanno gia' la stessa unita' di misura: standardizzare o no e' un
    iperparametro del preprocessing, scelto in CV [S8 p. 35];
  - il peso delle classi (class_weight) e' quello della pipeline del 2.2c [S8 p. 20].

Esecuzione, dalla cartella codice/ (dopo s2_2c_tuning.py):
    python3 s2_3a_subreddit.py
"""

from __future__ import annotations

import logging
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from comune import (FASCE, FIG, FILE_COMMENTI, FILE_MODELLO, N_JOBS, RISULTATI, SEED, TAB, carica_split,
                    configura_log, controlla_convergenza, crea_cv, esegui, md)

CV = crea_cv()
# Scala logaritmica [S8 p. 38]. Le frazioni non standardizzate rendono meglio con C ~ 1, quelle standardizzate
# con C molto piccoli: la griglia copre entrambe e il migliore non deve cadere sul bordo.
# Estesa a 1e-8 e 1e-7: nel primo run sul cluster il migliore era 1e-6, sul bordo inferiore.
GRIGLIA_C_SUBREDDIT = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
GRIGLIA_C_ENTRAMBI = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
GRIGLIA_K = [11, 21, 51, 101, 201]                  # se il 2.2c avesse scelto il kNN
# min_utenti = 1 tiene ogni subreddit del training; 20 il doppio di MIN_DF: la griglia non deve finire sul bordo
GRIGLIA_MIN_UTENTI = [1, 2, 5, 10, 20]
GRIGLIA_SCALA = ["passthrough", StandardScaler(with_mean=False)]    # solo per "solo subreddit"
# Con le frazioni standardizzate e C grande liblinear converge lentamente (fino a ~35.000 iterazioni):
# il limite e' alto perche' ogni configurazione confrontata deve essere arrivata a convergenza [S9 p. 22]
MAX_ITER = 100_000
N_PESI = 15               # subreddit con peso maggiore verso ciascuna classe
SENZA_SUBREDDIT = "__senza_subreddit__"            # token esplicito per i commenti senza subreddit
log = logging.getLogger("ML4N")


class FrazioniSubreddit(BaseEstimator, TransformerMixin):
    """Da 'documento dei subreddit' (un nome di subreddit per commento, separati da spazi) a frazioni.

    fit: tiene i subreddit con almeno `min_utenti` utenti tra quelli ricevuti (il training).
    transform: frazione dei commenti dell'utente in ciascun subreddit tenuto. Il denominatore e' il numero
    totale di commenti dell'utente, quindi i subreddit esclusi riducono la somma della riga sotto 1.
    """

    def __init__(self, min_utenti: int = 5):
        self.min_utenti = min_utenti

    def fit(self, X, y=None):
        # analyzer=str.split: i nomi dei subreddit non contengono spazi e restano invariati (maiuscole comprese)
        self.vett_ = CountVectorizer(analyzer=str.split, min_df=self.min_utenti).fit(X)
        return self

    def transform(self, X):
        conteggi = self.vett_.transform(X).astype(np.float64)
        totali = np.array([max(len(d.split()), 1) for d in X], dtype=np.float64)
        return sparse.csr_matrix(sparse.diags(1.0 / totali) @ conteggi)

    def get_feature_names_out(self, input_features=None):
        return self.vett_.get_feature_names_out()


def aggiungi_subreddit(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per ogni utente, la colonna `subreddit_doc`: i subreddit dei suoi commenti, uno per commento."""
    commenti = pd.read_csv(FILE_COMMENTI, keep_default_na=False, usecols=["author", "subreddit"])
    vuoti = int((commenti["subreddit"] == "").sum())
    if vuoti:
        log.warning("%d commenti senza subreddit: contano come '%s'", vuoti, SENZA_SUBREDDIT)
    commenti["subreddit"] = commenti["subreddit"].replace("", SENZA_SUBREDDIT)
    doc = commenti.groupby("author")["subreddit"].apply(" ".join).rename("subreddit_doc")
    n = commenti.groupby("author").size().rename("n_commenti_sub")
    for nome, df in (("training", train), ("test", test)):
        df["subreddit_doc"] = df["author"].map(doc)
        mancanti = int(df["subreddit_doc"].isna().sum())
        diversi = int((df["author"].map(n) != df["n_commenti"]).sum())
        if mancanti or diversi:
            raise ValueError(f"{nome}: {mancanti} utenti senza commenti e {diversi} con un numero di commenti diverso "
                             "tra utenti.csv e supervised_preproc.csv: rieseguire la Sezione 1")
    return train, test


def modello_base(base: Pipeline):
    """Lo stesso tipo di modello della pipeline del 2.2c (stesso class_weight), con max_iter alto se iterativo."""
    m = clone(base.named_steps["modello"])
    if "max_iter" in m.get_params():
        m.set_params(max_iter=MAX_ITER)
    if "random_state" in m.get_params():
        m.set_params(random_state=SEED)
    return m


def griglia_modello(m, griglia_c: list) -> dict:
    """C per i modelli lineari, k per il kNN: l'iperparametro di regolarizzazione si ritara in ogni scenario."""
    return {"modello__C": griglia_c} if "C" in m.get_params() else {"modello__n_neighbors": GRIGLIA_K}


def pipeline_subreddit(base: Pipeline) -> Pipeline:
    return Pipeline([("subreddit", FrazioniSubreddit()), ("scala", "passthrough"), ("modello", modello_base(base))])


def parte_testo(base: Pipeline) -> Pipeline:
    return Pipeline([(nome, clone(passo)) for nome, passo in base.steps[:-1]])     # BoW + TF-IDF del 2.2c


def pipeline_testo_scalato(base: Pipeline) -> Pipeline:
    return Pipeline([("feature", ColumnTransformer([("testo", parte_testo(base), "doc")], sparse_threshold=1.0)),
                     ("scala", StandardScaler(with_mean=False)), ("modello", modello_base(base))])


def pipeline_entrambi(base: Pipeline) -> Pipeline:
    # sparse_threshold=1.0: l'uscita resta sparsa qualunque sia la densita' (con il default 0,3 potrebbe diventare
    # densa in alcuni fold e non in altri)
    feature = ColumnTransformer([("testo", parte_testo(base), "doc"),
                                 ("subreddit", FrazioniSubreddit(), "subreddit_doc")], sparse_threshold=1.0)
    return Pipeline([("feature", feature), ("scala", StandardScaler(with_mean=False)), ("modello", modello_base(base))])


def valuta(nome: str, pipe: Pipeline, colonne, train, test, cv_media: float, cv_std: float, param: str) -> dict:
    """Addestra sul training completo e valuta UNA volta sul test."""
    Xtr, Xte = train[colonne], test[colonne]
    t0 = time.perf_counter()
    pipe.fit(Xtr, train["gender"])
    tempo = time.perf_counter() - t0
    pred = pipe.predict(Xte)
    test[f"pred_{nome}"] = pred
    y = test["gender"]
    return {"feature": nome, "iperparametri": param, "macro-F1 CV": round(cv_media, 4), "dev. std CV": round(cv_std, 4),
            "macro-F1 training": round(f1_score(train["gender"], pipe.predict(Xtr), average="macro"), 4),
            "macro-F1 test": round(f1_score(y, pred, average="macro"), 4),
            "accuracy test": round(accuracy_score(y, pred), 4),
            "F1 femminile test": round(f1_score(y, pred, pos_label=1), 4),
            "tempo training [s]": round(tempo, 2),
            "converge": controlla_convergenza(pipe.named_steps["modello"], nome)}


def cerca(nome: str, pipe: Pipeline, griglia: dict, X, y) -> GridSearchCV:
    gs = GridSearchCV(pipe, griglia, scoring="f1_macro", cv=CV, n_jobs=N_JOBS, return_train_score=True,
                      error_score="raise")
    gs.fit(X, y)
    i = gs.best_index_
    log.info("%s: migliori %s, macro-F1 CV %.4f ± %.4f", nome, gs.best_params_,
             gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i])
    tab = pd.DataFrame(gs.cv_results_["params"])
    tab["macro-F1 validazione"] = gs.cv_results_["mean_test_score"].round(4)
    tab["dev. std validazione"] = gs.cv_results_["std_test_score"].round(4)
    tab["macro-F1 training"] = gs.cv_results_["mean_train_score"].round(4)
    tab = tab.astype(str)
    tab.to_csv(TAB / f"subreddit_cv_{nome}.csv", index=False)
    # Un iperparametro numerico migliore sul bordo della griglia suggerisce di allargarla
    for p, valori in griglia.items():
        numerici = [v for v in valori if isinstance(v, (int, float))]
        if len(numerici) == len(valori) and gs.best_params_[p] in (min(numerici), max(numerici)):
            log.warning("%s: il migliore %s = %g e' sul bordo della griglia %s", nome, p, gs.best_params_[p], numerici)
    return gs


def descrivi(gs: GridSearchCV) -> str:
    return ", ".join(f"{k.split('__')[-1]} = {'standardizzate' if k == 'scala' and v != 'passthrough' else 'non standardizzate' if k == 'scala' else format(v, 'g') if isinstance(v, float) else v}"
                     for k, v in gs.best_params_.items())


def pesi_subreddit(pipe: Pipeline) -> pd.DataFrame:
    """Subreddit con il peso maggiore verso 'femminile' (positivo) e verso 'maschile' (negativo).

    Con C molto piccoli (forte regolarizzazione) i pesi assoluti sono dell'ordine di 1e-3 o meno: arrotondarli a
    poche cifre decimali li azzera tutti. Si tengono quindi 4 cifre significative e si aggiunge il peso relativo,
    peso / max |peso|, che non dipende dalla scala dei pesi e si legge allo stesso modo per qualsiasi C.
    """
    colonne = ["verso", "subreddit", "peso", "peso relativo"]
    modello = pipe.named_steps["modello"]
    if not hasattr(modello, "coef_"):
        log.warning("Il modello %s non ha pesi (coef_): tabella dei subreddit non calcolata", type(modello).__name__)
        return pd.DataFrame(columns=colonne)
    nomi = pipe.named_steps["subreddit"].get_feature_names_out()
    w = modello.coef_.ravel()
    w_max = float(np.abs(w).max())
    if w_max == 0:
        raise ValueError("Tutti i pesi del modello 'solo subreddit' sono nulli: la tabella non avrebbe significato")
    ordine = np.argsort(w)

    def riga(verso: str, i: int) -> dict:
        return {"verso": verso, "subreddit": nomi[i], "peso": float(f"{w[i]:.4g}"),
                "peso relativo": round(float(w[i]) / w_max, 3)}

    righe = [riga("femminile", i) for i in ordine[::-1][:N_PESI]]
    righe += [riga("maschile", i) for i in ordine[:N_PESI]]
    return pd.DataFrame(righe, columns=colonne)


def per_fascia(test: pd.DataFrame, nomi: list[str]) -> pd.DataFrame:
    righe = []
    for f in FASCE + ["tutti"]:
        g = test if f == "tutti" else test[test["fascia_commenti"].astype(str) == f]
        riga = {"fascia": f, "utenti": len(g), "femminile": int(g["gender"].sum())}
        for n in nomi:
            riga[f"macro-F1 {n}"] = round(f1_score(g["gender"], g[f"pred_{n}"], average="macro", zero_division=0), 3)
        righe.append(riga)
    return pd.DataFrame(righe)


def grafico(fasce: pd.DataFrame, nomi: list[str], titolo_modello: str) -> None:
    t = fasce
    x = np.arange(len(t))
    larg = 0.8 / len(nomi)
    colori = ["#2f6fd6", "#9aa5b1", "#eb6834", "#1baa7a"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for k, (n, c) in enumerate(zip(nomi, colori)):
        v = t[f"macro-F1 {n}"].to_numpy()
        ax.bar(x + (k - (len(nomi) - 1) / 2) * larg, v, width=larg * 0.92, color=c, label=n)
        for xi, vi in zip(x, v):
            ax.annotate(f"{vi:.2f}", (xi + (k - (len(nomi) - 1) / 2) * larg, vi), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, [f"{f}\n(n={u}, F={nf})" for f, u, nf in zip(t["fascia"], t["utenti"], t["femminile"])])
    ax.set_ylim(0.3, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("Commenti per utente (utenti di test)"); ax.set_ylabel("macro-F1 sul test")
    ax.set_title(f"Testo, subreddit o entrambi? ({titolo_modello})")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG / "subreddit_confronto.png", dpi=150, bbox_inches="tight")
    plt.close()


def conclusioni(c: pd.DataFrame, fasce: pd.DataFrame) -> str:
    r = c.set_index("feature")
    a, a2, b, e = r.loc["solo testo"], r.loc["solo testo, standardizzato"], r.loc["solo subreddit"], r.loc["testo + subreddit"]

    def confronto(x, y) -> str:
        d_cv, d_te = x["macro-F1 CV"] - y["macro-F1 CV"], x["macro-F1 test"] - y["macro-F1 test"]
        soglia = max(x["dev. std CV"], y["dev. std CV"])
        giudizio = ("oltre la dev. std tra i fold" if abs(d_cv) > soglia else "entro la dev. std tra i fold: non distinguibili")
        return f"CV {d_cv:+.3f}, test {d_te:+.3f} ({giudizio}, dev. std fino a {soglia:.3f})"

    righe = [
        f"- **Solo subreddit contro solo testo**: macro-F1 test {b['macro-F1 test']:.3f} contro {a['macro-F1 test']:.3f}; "
        f"{confronto(b, a)}. I subreddit da soli sono quindi "
        + ("quasi altrettanto informativi del testo" if abs(b["macro-F1 CV"] - a["macro-F1 CV"]) <= max(a["dev. std CV"], b["dev. std CV"]) * 2
           else ("più informativi del testo" if b["macro-F1 CV"] > a["macro-F1 CV"] else "meno informativi del testo"))
        + ": dove un utente scrive dice molto sul suo genere.",
        f"- **Testo + subreddit contro solo testo standardizzato** (stessa scala e stesso tuning, cambia solo l'aggiunta "
        f"dei subreddit): {confronto(e, a2)}. "
        + ("Aggiungere i subreddit **migliora** il modello." if e["macro-F1 CV"] - a2["macro-F1 CV"] > max(e["dev. std CV"], a2["dev. std CV"])
           else "Il miglioramento, se c'è, è **piccolo rispetto alla variabilità**: va descritto come \"migliora leggermente\"."),
        f"- Rispetto alla pipeline del 2.2c invariata (solo testo): {confronto(e, a)}. Questa differenza mescola l'effetto "
        "dei subreddit con quello della standardizzazione e del nuovo tuning, per questo il confronto principale è il "
        "precedente.",
    ]
    f15 = fasce[fasce["fascia"] == FASCE[0]].iloc[0]
    righe.append(f"- Con pochi commenti ({FASCE[0]}) i subreddit da soli danno {f15['macro-F1 solo subreddit']:.3f} contro "
                 f"{f15['macro-F1 solo testo']:.3f} del testo ({int(f15['femminile'])} utenti femminili nella fascia): "
                 "quando il testo è poco, anche un solo subreddit porta informazione.")
    righe.append("- I subreddit con il peso maggiore (tabella sotto) descrivono la popolazione di questo campione di "
                 "Reddit, non regole generali: un subreddit tematico (tecnologia, sport, un paese) pesa verso un genere "
                 "solo perché nel training è frequentato soprattutto da quel genere. È la scorciatoia che il punto 2.3b "
                 "prova a togliere.")
    return "\n".join(righe)


def main() -> int:
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    configura_log("s2_3a")

    if not FILE_MODELLO.is_file():
        raise FileNotFoundError(f"Manca {FILE_MODELLO}: eseguire prima s2_2c_tuning.py")
    base = joblib.load(FILE_MODELLO)          # serve solo per copiare gli iperparametri (clone = non addestrata)
    log.info("Pipeline del 2.2c: %s", [(n, p) for n, p in base.steps])
    m = modello_base(base)
    nome_modello = type(m).__name__ + (f", class_weight = {m.class_weight}" if "class_weight" in m.get_params() else "")

    train, test = carica_split()
    train, test = aggiungi_subreddit(train, test)
    y = train["gender"]
    n_sub = train["subreddit_doc"].str.split().explode().nunique()
    log.info("Utenti: %d training, %d test; subreddit distinti nel training: %d", len(train), len(test), n_sub)

    # A. solo testo: stessi iperparametri del 2.2c, CV ripetuta con gli stessi fold per avere media e dev. std
    cv_a = cross_validate(clone(base), train["doc"], y, scoring="f1_macro", cv=CV, n_jobs=N_JOBS, error_score="raise")
    righe = [valuta("solo testo", clone(base), "doc", train, test,
                    cv_a["test_score"].mean(), cv_a["test_score"].std(), "come nel 2.2c")]

    # A'. solo testo standardizzato, modello ritarato: controllo per C
    gs_a2 = cerca("solo_testo_standardizzato", pipeline_testo_scalato(base), griglia_modello(m, GRIGLIA_C_ENTRAMBI),
                  train[["doc"]], y)
    i = gs_a2.best_index_
    righe.append(valuta("solo testo, standardizzato", clone(gs_a2.best_estimator_), ["doc"], train, test,
                        gs_a2.cv_results_["mean_test_score"][i], gs_a2.cv_results_["std_test_score"][i], descrivi(gs_a2)))

    # B. solo subreddit
    gs_b = cerca("solo_subreddit", pipeline_subreddit(base),
                 {"subreddit__min_utenti": GRIGLIA_MIN_UTENTI, "scala": GRIGLIA_SCALA,
                  **griglia_modello(m, GRIGLIA_C_SUBREDDIT)},
                 train["subreddit_doc"], y)
    i = gs_b.best_index_
    pipe_b = gs_b.best_estimator_
    righe.append(valuta("solo subreddit", clone(pipe_b), "subreddit_doc", train, test,
                        gs_b.cv_results_["mean_test_score"][i], gs_b.cv_results_["std_test_score"][i], descrivi(gs_b)))

    # C. testo + subreddit
    gs_c = cerca("testo_e_subreddit", pipeline_entrambi(base),
                 {"feature__subreddit__min_utenti": GRIGLIA_MIN_UTENTI, **griglia_modello(m, GRIGLIA_C_ENTRAMBI)},
                 train[["doc", "subreddit_doc"]], y)
    i = gs_c.best_index_
    righe.append(valuta("testo + subreddit", clone(gs_c.best_estimator_), ["doc", "subreddit_doc"], train, test,
                        gs_c.cv_results_["mean_test_score"][i], gs_c.cv_results_["std_test_score"][i], descrivi(gs_c)))

    confronto = pd.DataFrame(righe)
    confronto.to_csv(TAB / "subreddit_confronto.csv", index=False)

    # Copertura: utenti di test senza nessun subreddit tra quelli tenuti (vettore nullo)
    sub_b = pipe_b.named_steps["subreddit"]
    vuoti = int((sub_b.transform(test["subreddit_doc"]).getnnz(axis=1) == 0).sum())
    n_colonne = len(sub_b.get_feature_names_out())

    pesi = pesi_subreddit(pipe_b)
    pesi.to_csv(TAB / "subreddit_pesi.csv", index=False)
    nomi = ["solo testo", "solo testo, standardizzato", "solo subreddit", "testo + subreddit"]
    fasce = per_fascia(test, nomi)
    fasce.to_csv(TAB / "subreddit_per_fascia.csv", index=False)
    grafico(fasce, nomi, nome_modello)

    log.info("\n%s", confronto.to_string(index=False))
    log.info("\n%s", fasce.to_string(index=False))
    log.info("\n%s", pesi.to_string(index=False))

    testo = f"""# ML4N Project 7 — Sezione 2.3a: feature dei subreddit

Feature: per ogni utente, la frazione dei suoi commenti scritta in ciascun subreddit. Subreddit tenuti: quelli
con almeno `min_utenti` utenti di training (scelto in CV). Subreddit distinti nel training: {n_sub:,}; colonne
del modello "solo subreddit": {n_colonne:,}. Utenti di test senza nessun subreddit tenuto: {vuoti}.

Modello: lo stesso tipo della pipeline scelta nel punto 2.2c ({nome_modello}). Per "solo testo, standardizzato",
"solo subreddit" e "testo + subreddit" l'iperparametro di regolarizzazione e min_utenti (e per "solo subreddit"
anche la standardizzazione) sono scelti con CV a 5 fold sul training (macro-F1, configurazione con la validazione
migliore). Dove testo e subreddit compaiono insieme tutte le colonne sono standardizzate (StandardScaler,
with_mean=False), perché TF-IDF e frazioni hanno scale diverse; "solo testo, standardizzato" fa lo stesso senza
i subreddit ed è il controllo di "testo + subreddit". Il test è usato una sola volta per pipeline.

## Risposta
{conclusioni(confronto, fasce)}

## Confronto
{md(confronto)}

## Per numero di commenti (test)
{md(fasce)}

Grafico: `figures/subreddit_confronto.png`.

## Subreddit con il peso maggiore (modello "solo subreddit")
"peso" = coefficiente del modello (4 cifre significative; iperparametri: {descrivi(gs_b)}; con C piccoli i pesi
sono piccoli per effetto della regolarizzazione); "peso relativo" = peso / max |peso| su tutti i subreddit, tra -1 e 1:
è la colonna da leggere per confrontare i subreddit tra loro. Positivo = verso femminile, negativo = verso maschile.

{md(pesi)}

Tabelle: `tables/subreddit_confronto.csv`, `tables/subreddit_per_fascia.csv`, `tables/subreddit_pesi.csv`; griglie
complete: `tables/subreddit_cv_solo_testo_standardizzato.csv`, `tables/subreddit_cv_solo_subreddit.csv`,
`tables/subreddit_cv_testo_e_subreddit.csv`.
"""
    (RISULTATI / "report_s2_3a.md").write_text(testo, encoding="utf-8")
    log.info("Report: %s", RISULTATI / "report_s2_3a.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.3a")
