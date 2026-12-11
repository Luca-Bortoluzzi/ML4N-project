#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.3b: togliere le scorciatoie e vedere cosa resta.

Due scorciatoie possibili per indovinare il genere:
  1. commenti scritti in subreddit molto sbilanciati verso un genere (MakeupAddiction, nfl, ...);
  2. commenti in cui l'autore rivela il genere ("as a guy", "I'm a woman", "my husband", "[25M]").
Si tolgono questi commenti dal dataset (training E test), si ricostruisce il documento di ogni utente e si
ripetono addestramento e valutazione: nessuna rimozione, senza 1, senza 2, senza entrambi, piu' due CONTROLLI in
cui ogni utente perde lo stesso numero di commenti, ma scelti a caso (ripetuti con piu' semi).

Riferimenti alla teoria (S = pacco di slide, pagina del PDF; Note = note del corso):
  - Criterio per i subreddit sbilanciati, due condizioni, entrambe stimate sui SOLI utenti di training:
    a) EFFETTO (regola di Bayes [S10 p. 30-31; Note p. 75]). Per ogni subreddit s, x_s = "l'utente ha scritto
       almeno un commento in s". Per frequenza relativa (massima verosimiglianza [S10 p. 27, 31]) con lo smoothing
       di Laplace [Note p. 76] si stimano P(F), P(x_s=1|F), P(x_s=1|M). In forma di odds:
       P(F|x_s=1)/P(M|x_s=1) = [P(F)/P(M)] * LR_s, con LR_s = P(x_s=1|F)/P(x_s=1|M). Verso F: s basta da solo a
       cambiare la decisione di Bayes, P(F|s) > 1/2, cioe' LR_s > P(M)/P(F) (circa 2,7). Verso M la decisione di
       Bayes e' gia' "maschile" senza informazioni: si usa la soglia simmetrica sugli odds, LR_s < P(F)/P(M), cioe'
       s sposta gli odds verso M di quanto un subreddit "F" li sposta verso F;
    b) EVIDENZA (da verificare con il materiale del corso). Con pochi utenti la stima e' rumorosa (10 utenti e
       0 donne capitano per caso nel 4% dei subreddit con la quota di donne della popolazione). Si richiede che
       l'intervallo di Wilson al 95% della quota di donne tra gli utenti di s escluda la quota della popolazione
       P(F): la differenza dalla popolazione non e' spiegabile dal caso;
    e almeno MIN_DF utenti di training, la stessa soglia usata per le parole rare (1.4a).
  - Commenti espliciti: espressioni regolari sul testo ORIGINALE (colonna body), prima del preprocessing,
    perche' lo stemming e le stopword cancellano proprio "I'm", "a", "my". La precisione delle regole,
    TP/(TP+FP) [S8 p. 18; Note p. 54], si stima controllando a mano un campione casuale dei commenti trovati
    (tables/commenti_espliciti_campione.csv: compilare la colonna "corretto" con si/no e rieseguire).
  - Pipeline: si ricostruiscono vocabolario, idf e modello sul nuovo training [S7 p. 34, 44]; il test si usa
    una volta per scenario, alla fine [S7 p. 53-54]. Le scelte che imparano dai dati (quali subreddit sono
    sbilanciati) usano solo gli utenti di training [S7 p. 34].
  - Gli iperparametri restano quelli della pipeline scelta nel punto 2.2c: si cambia un solo fattore, i dati,
    cosi' la differenza di macro-F1 misura solo l'effetto della rimozione. La CV a 5 fold stratificata sul nuovo
    training [S7 p. 37-41, 47] da' media e dev. std, per capire se una differenza supera la variabilita'.
  - Cosa impara il modello: le parole con il peso maggiore. In un modello lineare il peso dipende dall'unita'
    di misura della feature [S10 p. 12]; la TF-IDF non e' standardizzata, quindi si confronta
    peso * deviazione standard della feature, che e' il peso che si avrebbe sulla feature standardizzata [S3 p. 59].
  - Metriche: macro-F1, accuracy, F1 femminile [S8 p. 18-20; Note p. 55].

Esecuzione, dalla cartella codice/ (dopo s2_2c_tuning.py):
    python3 s2_3b_shortcut.py
"""

from __future__ import annotations

import logging
import re
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_validate

from comune import (FASCE, FIG, FILE_COMMENTI, FILE_MODELLO, MIN_DF, N_JOBS, RISULTATI, SEED, TAB, baseline_macro_f1,
                    carica_split, configura_log, controlla_convergenza, crea_cv, esegui, md)

CV = crea_cv()
MIN_UTENTI_SUBREDDIT = MIN_DF          # stessa soglia delle parole rare (1.4a)
Z_WILSON = 1.96                        # intervallo al 95%
N_CAMPIONE = 60                        # commenti espliciti da controllare a mano
N_PAROLE = 20                          # parole con il peso maggiore per ciascun verso
RIPETIZIONI_CONTROLLO = 10             # sorteggi dei controlli casuali (semi SEED, SEED+1, ...)
FILE_CAMPIONE = TAB / "commenti_espliciti_campione.csv"
COLONNA_CORRETTO = "corretto (da compilare a mano)"
log = logging.getLogger("ML4N")

# Espressioni regolari sul testo originale, senza distinguere maiuscole e minuscole.
NOMI = r"(?:man|woman|guy|girl|dude|lady|gal|male|female|mom|mum|mother|dad|father|wife|husband|boyfriend|girlfriend)"
AGGETTIVI = r"(?:(?:straight|gay|single|young|old|married|tall|short|black|white|bi|trans|grown|middle-aged)\s+)?"
# "as a guy" vale solo se segue la prima persona ("as a guy, I...", "as a woman who...", "as a man am"):
# esclude "as a guy once told me", "his role as a father", "as a girl, you might..." (dal controllo a mano).
DOPO_AS = r"(?:\s*,\s*(?:i|i'm|i've|i'd|im|my|me|we)\b|\s+(?:who|myself|i|am|here)\b|\s*\.\.\.)"
REGOLE = {
    # "I'm a guy", "I am a woman", "I'm female", "as a mom, I", "as a straight male who"
    "dichiarazione": rf"\b(?:i\s*'?\s*m|i\s+am)\s+an?\s+{AGGETTIVI}{NOMI}\b|\bi\s*'?\s*m\s+(?:fe)?male\b"
                     rf"|\bi\s+am\s+(?:fe)?male\b|\bas\s+an?\s+{AGGETTIVI}{NOMI}{DOPO_AS}",
    # "my husband", "my gf", "my fiancee": il genere del partner suggerisce quello dell'autore.
    # "my BF" seguito da un numero o da "at/around" e' la percentuale di grasso corporeo (body fat), non il partner.
    "partner": r"\bmy\s+(?:husband|wife|hubby|boyfriend|girlfriend|gf|fianc[eé]e?|bf(?!\s+(?:at|around|of)\b)(?!\s*~?\d))\b",
    # tag di Reddit con eta' e genere: "[25M]", "(F29)", "(21/f)"; non preceduti da '-' o cifra (temperature)
    "tag eta-genere": r"(?<![-\d])[\(\[]\s*(?:1[3-9]|[2-6]\d)\s*/?\s*[mf]\s*[\)\]]|[\(\[]\s*[mf]\s*/?\s*(?:1[3-9]|[2-6]\d)\s*[\)\]]",
}
# Radici (dopo lo stemming della Sezione 1.2) che dichiarano un genere: servono solo a dire quali parole
# esplicite restano tra le piu' pesanti dopo la rimozione (le regole sopra le colgono solo in certe frasi).
RADICI_DI_GENERE = {"husband", "wife", "boyfriend", "girlfriend", "gf", "bf", "hubbi", "woman", "women", "man", "men",
                    "guy", "girl", "femal", "male", "ladi", "dude", "mom", "dad", "gender", "fianc", "fiance"}
SCENARI = ["nessuna rimozione", "senza subreddit sbilanciati", "senza commenti espliciti", "senza entrambi"]
CONTROLLI = {"controllo di 'senza entrambi'": "senza entrambi",
             "controllo di 'senza commenti espliciti'": "senza commenti espliciti"}


def wilson(k: np.ndarray, n: np.ndarray, z: float = Z_WILSON) -> tuple[np.ndarray, np.ndarray]:
    """Intervallo di Wilson per una proporzione k/n (da verificare con il materiale del corso)."""
    p = k / n
    centro = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    semi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centro - semi, centro + semi


def subreddit_sbilanciati(commenti: pd.DataFrame, train: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Regola di Bayes con smoothing di Laplace + intervallo di Wilson, stimati sui soli utenti di training."""
    genere = dict(zip(train["author"], train["gender"]))
    presenze = commenti.loc[commenti["author"].isin(genere), ["author", "subreddit"]].drop_duplicates()
    presenze["F"] = presenze["author"].map(genere)
    s = presenze.groupby("subreddit")["F"].agg(utenti="size", femminili="sum")
    s["maschili"] = s["utenti"] - s["femminili"]
    n_f = int(train["gender"].sum()); n_m = len(train) - n_f
    p_f = n_f / len(train)
    s["P(s|F)"] = (s["femminili"] + 1) / (n_f + 2)            # Laplace: x_s binaria, +1 su ciascuno dei 2 valori
    s["P(s|M)"] = (s["maschili"] + 1) / (n_m + 2)
    s["LR"] = s["P(s|F)"] / s["P(s|M)"]
    odds_prior = n_f / n_m
    s["P(F|s)"] = s["LR"] * odds_prior / (1 + s["LR"] * odds_prior)
    s["quota F"] = s["femminili"] / s["utenti"]
    s["Wilson basso"], s["Wilson alto"] = wilson(s["femminili"].to_numpy(float), s["utenti"].to_numpy(float))
    soglia = 1 / odds_prior                                   # LR oltre cui P(F|s) > 1/2
    effetto = np.where(s["LR"] > soglia, "femminile", np.where(s["LR"] < 1 / soglia, "maschile", ""))
    evidenza = (s["Wilson basso"] > p_f) | (s["Wilson alto"] < p_f)
    s["solo regola di Bayes"] = np.where(s["utenti"] >= MIN_UTENTI_SUBREDDIT, effetto, "")
    s["verso"] = np.where(evidenza, s["solo regola di Bayes"], "")
    s = s.sort_values("LR", ascending=False).reset_index()
    for c in ["P(s|F)", "P(s|M)", "LR", "P(F|s)", "quota F", "Wilson basso", "Wilson alto"]:
        s[c] = s[c].round(4)
    return s, soglia, p_f


def sensibilita_criterio(sub: pd.DataFrame, commenti: pd.DataFrame) -> pd.DataFrame:
    """Quanti subreddit e quanti commenti toglierebbero criteri diversi (solo descrittivo: si usa 'verso')."""
    criteri = {
        "solo regola di Bayes (criterio della prima versione)": sub["solo regola di Bayes"] != "",
        "regola di Bayes + intervallo di Wilson (usato)": sub["verso"] != "",
        f"estremi: P(F|s) < 0,05 o > 0,85, almeno {MIN_UTENTI_SUBREDDIT} utenti":
            (sub["utenti"] >= MIN_UTENTI_SUBREDDIT) & ((sub["P(F|s)"] < 0.05) | (sub["P(F|s)"] > 0.85)),
    }
    righe = []
    for nome, m in criteri.items():
        scelti = set(sub.loc[m, "subreddit"])
        righe.append({"criterio": nome, "subreddit": int(m.sum()),
                      "verso F": int((m & (sub["P(F|s)"] > 0.5)).sum()), "verso M": int((m & (sub["P(F|s)"] <= 0.5)).sum()),
                      "quota commenti tolti [%]": round(100 * commenti["subreddit"].isin(scelti).mean(), 2)})
    return pd.DataFrame(righe)


def commenti_espliciti(commenti: pd.DataFrame) -> pd.DataFrame:
    """Una colonna booleana per regola, piu' 'esplicito' = almeno una regola."""
    out = pd.DataFrame(index=commenti.index)
    for nome, regola in REGOLE.items():
        out[nome] = commenti["body"].str.contains(regola, flags=re.IGNORECASE, regex=True)
    out["esplicito"] = out[list(REGOLE)].any(axis=1)
    return out


def campione_da_controllare(commenti: pd.DataFrame, espl: pd.DataFrame) -> pd.DataFrame:
    """Campione casuale dei commenti trovati, con il pezzo di testo che ha fatto scattare la regola."""
    idx = espl.index[espl["esplicito"]]
    # Le regole sono state rifinite guardando un primo campione (seme SEED): la precisione si stima su un campione
    # NUOVO (seme SEED + 1), come non si valuta un modello sui dati con cui e' stato costruito [S7 p. 50, 53].
    scelti = pd.Series(idx).sample(n=min(N_CAMPIONE, len(idx)), random_state=SEED + 1)
    righe = []
    for i in scelti:
        testo = commenti.at[i, "body"]
        for nome, regola in REGOLE.items():
            m = re.search(regola, testo, flags=re.IGNORECASE)
            if m:
                righe.append({"regola": nome, "trovato": m.group(0),
                              "contesto": testo[max(0, m.start() - 80): m.end() + 80].replace("\n", " "),
                              COLONNA_CORRETTO: ""})
                break
    return pd.DataFrame(righe)


def precisione_regole(campione: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Se il campione e' gia' stato compilato a mano (stessi commenti), lo conserva e calcola la precisione."""
    if FILE_CAMPIONE.is_file():
        vecchio = pd.read_csv(FILE_CAMPIONE, keep_default_na=False)
        compilato = vecchio[COLONNA_CORRETTO].str.strip().str.lower().isin(["si", "sì", "si'", "no"])
        if compilato.any():
            if list(vecchio["contesto"]) != list(campione["contesto"]):
                # dati o regole cambiati: il vecchio campione compilato non vale piu', ma non si butta
                archivio = FILE_CAMPIONE.with_name(FILE_CAMPIONE.stem + "_precedente.csv")
                FILE_CAMPIONE.replace(archivio)
                log.warning("Il campione compilato a mano non corrisponde piu' ai commenti trovati: spostato in %s, "
                            "va compilato quello nuovo", archivio)
                campione.to_csv(FILE_CAMPIONE, index=False)
                return campione, ("Precisione **da ristimare**: dati o regole sono cambiati, il campione precedente e' in "
                                  f"`tables/{archivio.name}`; compilare il nuovo `tables/{FILE_CAMPIONE.name}` e rieseguire.")
            giusti = vecchio[COLONNA_CORRETTO].str.strip().str.lower().isin(["si", "sì", "si'"])
            n = int(compilato.sum())
            per_regola = vecchio[compilato].assign(ok=giusti[compilato]).groupby("regola")["ok"].agg(["sum", "size"])
            dettagli = ", ".join(f"{r}: {int(v['sum'])}/{int(v['size'])}" for r, v in per_regola.iterrows())
            return vecchio, (f"Precisione stimata sul campione controllato a mano: {int(giusti.sum())}/{n} = "
                             f"{giusti.sum() / n:.0%} ({dettagli}).")
    campione.to_csv(FILE_CAMPIONE, index=False)
    return campione, ("Precisione **non ancora stimata**: compilare la colonna \"corretto\" di "
                      "`tables/commenti_espliciti_campione.csv` con si/no (il commento rivela il genere dell'autore?) "
                      "e rieseguire lo script.")


def controllo_casuale(commenti: pd.DataFrame, tieni_scenario: pd.Series, seed: int) -> pd.Series:
    """Ogni utente perde lo STESSO numero di commenti che perde nello scenario, ma scelti a caso.

    Togliere commenti riduce anche la quantita' di testo, che da sola abbassa la macro-F1 (2.2d). Il confronto
    con questo scenario separa l'effetto delle scorciatoie da quello della quantita' di testo.
    """
    rng = np.random.default_rng(seed)
    tieni = pd.Series(True, index=commenti.index)
    tolti = (~tieni_scenario).groupby(commenti["author"]).sum()
    for autore, idx in commenti.groupby("author").groups.items():
        k = int(tolti.get(autore, 0))
        if k:
            tieni.loc[rng.choice(np.asarray(idx), size=k, replace=False)] = False
    return tieni


def documenti(commenti: pd.DataFrame, tieni: pd.Series) -> pd.Series:
    """Stesso documento della Sezione 1: commenti non vuoti dell'utente uniti da uno spazio."""
    k = commenti[tieni]
    return k.groupby("author")["clean_text"].agg(lambda s: " ".join(t for t in s if t))


def pesi_parole(pipe, docs_train: pd.Series) -> pd.DataFrame:
    """Peso * dev. std della feature sul training = peso sulla feature standardizzata [S10 p. 12; S3 p. 59]."""
    modello = pipe[-1]
    if not hasattr(modello, "coef_"):
        log.warning("Il modello %s non ha pesi (coef_): tabella delle parole non calcolata", type(modello).__name__)
        return pd.DataFrame()
    X = pipe[:-1].transform(docs_train)
    media = np.asarray(X.mean(axis=0)).ravel()
    media2 = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    std = np.sqrt(np.maximum(media2 - media ** 2, 0))
    w = modello.coef_.ravel() * std
    nomi = pipe.named_steps["bow"].get_feature_names_out()
    # Quota delle occorrenze della parola dovuta al solo utente che la usa di piu': se e' alta, il peso riflette
    # un singolo utente estremo (outlier [S3 p. 56]) e non un'abitudine di molti utenti.
    conteggi = pipe.named_steps["bow"].transform(docs_train).tocsc()
    somma = np.asarray(conteggi.sum(axis=0)).ravel()
    massimo = conteggi.max(axis=0).toarray().ravel()
    quota = np.divide(massimo, somma, out=np.zeros_like(somma, dtype=float), where=somma > 0)
    ordine = np.argsort(w)
    f, m = ordine[::-1][:N_PAROLE], ordine[:N_PAROLE]
    return pd.DataFrame({"verso femminile": nomi[f], "peso F": w[f].round(4), "quota 1 utente F": quota[f].round(2),
                         "verso maschile": nomi[m], "peso M": w[m].round(4), "quota 1 utente M": quota[m].round(2)})


def esegui_scenario(nome: str, base, commenti, tieni, train, test, pesi: bool = True
                    ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    docs = documenti(commenti, tieni)
    tr = train[train["author"].isin(docs.index)].copy()
    te = test[test["author"].isin(docs.index)].copy()
    persi_tr, persi_te = len(train) - len(tr), len(test) - len(te)
    if persi_tr or persi_te:
        log.info("%s: %d utenti di training e %d di test restano senza commenti e sono esclusi", nome, persi_tr, persi_te)
    tr["doc"] = tr["author"].map(docs); te["doc"] = te["author"].map(docs)

    cv = cross_validate(clone(base), tr["doc"], tr["gender"], scoring="f1_macro", cv=CV, n_jobs=N_JOBS,
                        error_score="raise")
    pipe = clone(base)
    t0 = time.perf_counter()
    pipe.fit(tr["doc"], tr["gender"])
    tempo = time.perf_counter() - t0
    te["pred"] = pipe.predict(te["doc"])
    riga = {"scenario": nome,
            "commenti tolti": int((~tieni).sum()), "quota commenti tolti [%]": round(100 * float((~tieni).mean()), 3),
            "utenti training": len(tr), "utenti test": len(te),
            "macro-F1 CV": round(float(cv["test_score"].mean()), 4),
            "dev. std CV": round(float(cv["test_score"].std()), 4),
            "macro-F1 test": round(f1_score(te["gender"], te["pred"], average="macro"), 4),
            "accuracy test": round(accuracy_score(te["gender"], te["pred"]), 4),
            "F1 femminile test": round(f1_score(te["gender"], te["pred"], pos_label=1), 4),
            "tempo training [s]": round(tempo, 2),
            "converge": controlla_convergenza(pipe[-1], nome)}
    log.info("%s: %s", nome, riga)
    return riga, te[["author", "gender", "fascia_commenti", "pred"]].assign(scenario=nome), \
        (pesi_parole(pipe, tr["doc"]) if pesi else pd.DataFrame())


def grafico(fasce: pd.DataFrame) -> None:
    colori = ["#7f7f7f", "#2f6fd6", "#eb6834", "#1baa7a"]
    gruppi = FASCE + ["tutti"]
    x = np.arange(len(gruppi)); larg = 0.8 / len(SCENARI)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for k, (s, c) in enumerate(zip(SCENARI, colori)):
        v = [fasce.loc[(fasce["scenario"] == s) & (fasce["fascia"] == g), "macro-F1"].iloc[0] for g in gruppi]
        pos = x + (k - (len(SCENARI) - 1) / 2) * larg
        ax.bar(pos, v, width=larg * 0.92, color=c, label=s)
        for xi, vi in zip(pos, v):
            ax.annotate(f"{vi:.2f}", (xi, vi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(x, gruppi); ax.set_ylim(0.3, 1.0); ax.grid(axis="y", alpha=0.3)
    ax.set_xlabel("Commenti per utente (numero originale, utenti di test comuni a tutti gli scenari)")
    ax.set_ylabel("macro-F1 sul test")
    ax.set_title("Quanto scende la macro-F1 togliendo le scorciatoie (pipeline del 2.2c)")
    ax.legend(fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    plt.tight_layout(); plt.savefig(FIG / "shortcut_scenari.png", dpi=150, bbox_inches="tight"); plt.close()


def macro_f1_comuni(pred: pd.DataFrame, comuni: set) -> float:
    g = pred[pred["author"].isin(comuni)]
    return round(f1_score(g["gender"], g["pred"], average="macro"), 4)


def cosa_impara(confronto: pd.DataFrame, controlli: pd.DataFrame, pesi: dict, base_f1: float) -> str:
    r = confronto.set_index("scenario")
    c = controlli.set_index("controllo")
    nessuna = r.loc["nessuna rimozione", "macro-F1 test (utenti comuni)"]
    righe = []
    for s in SCENARI[1:]:
        calo = nessuna - r.loc[s, "macro-F1 test (utenti comuni)"]
        righe.append(f"- **{s}**: macro-F1 test (utenti comuni) {r.loc[s, 'macro-F1 test (utenti comuni)']:.3f}, calo {calo:.3f} "
                     f"rispetto a nessuna rimozione; in CV {r.loc[s, 'macro-F1 CV']:.3f} ± {r.loc[s, 'dev. std CV']:.3f} contro "
                     f"{r.loc['nessuna rimozione', 'macro-F1 CV']:.3f} ± {r.loc['nessuna rimozione', 'dev. std CV']:.3f}.")
    for nome_c, scen in CONTROLLI.items():
        m_te, s_te = c.loc[nome_c, "macro-F1 test (utenti comuni) media"], c.loc[nome_c, "dev. std tra i sorteggi (test)"]
        effetto = m_te - r.loc[scen, "macro-F1 test (utenti comuni)"]
        giudizio = ("supera la variabilità tra i sorteggi: è l'effetto delle scorciatoie, al netto della quantità di testo"
                    if effetto > 2 * s_te else
                    "è dentro la variabilità tra i sorteggi: non si distingue dalla semplice perdita di testo")
        righe.append(f"- Il controllo di **{scen}** (stessi commenti per utente tolti a caso, {RIPETIZIONI_CONTROLLO} sorteggi) "
                     f"dà {m_te:.3f} ± {s_te:.3f}: la differenza con lo scenario, {effetto:.3f}, {giudizio}.")
    resto = r.loc["senza entrambi", "macro-F1 test (utenti comuni)"]
    righe.append(f"- Senza entrambe le scorciatoie la macro-F1 resta {resto:.3f}, molto sopra la baseline ({base_f1:.3f}): il "
                 "modello usa le scorciatoie, ma impara anche altro dal modo di scrivere e dagli argomenti.")
    for scen in ("nessuna rimozione", "senza entrambi"):
        w = pesi.get(scen)
        if w is None or w.empty:
            continue
        singoli = [f"`{p}` ({q:.2f})" for col_p, col_q in (("verso femminile", "quota 1 utente F"),
                                                            ("verso maschile", "quota 1 utente M"))
                   for p, q in zip(w[col_p], w[col_q]) if q >= 0.5]
        espliciti = sorted({p for col in ("verso femminile", "verso maschile") for p in w[col] if p in RADICI_DI_GENERE})
        if singoli:
            righe.append(f"- {scen}: tra le {N_PAROLE} parole più pesanti per verso, " + ", ".join(singoli)
                         + " hanno metà o più delle occorrenze da **un solo utente** (colonna \"quota 1 utente\"): "
                           "il modello impara anche singoli utenti molto attivi, non solo abitudini di genere.")
        if espliciti:
            righe.append(f"- {scen}: restano tra le più pesanti parole che dichiarano un genere ("
                         + ", ".join(f"`{p}`" for p in espliciti) + "): le regole sui commenti espliciti le colgono solo "
                         "in certe frasi, quindi la rimozione è parziale.")
    return "\n".join(righe)


def main() -> int:
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    configura_log("s2_3b")
    if not FILE_MODELLO.is_file():
        raise FileNotFoundError(f"Manca {FILE_MODELLO}: eseguire prima s2_2c_tuning.py")
    base = joblib.load(FILE_MODELLO)            # solo gli iperparametri: ogni scenario usa clone() = non addestrata

    train, test = carica_split()
    commenti = pd.read_csv(FILE_COMMENTI, keep_default_na=False, usecols=["author", "subreddit", "body", "clean_text"])
    commenti = commenti[commenti["author"].isin(set(train["author"]) | set(test["author"]))].reset_index(drop=True)
    log.info("Commenti degli utenti dello split: %d", len(commenti))
    base_f1 = baseline_macro_f1(test["gender"])

    # 1. Subreddit sbilanciati (solo training)
    sub, soglia, p_f = subreddit_sbilanciati(commenti, train)
    sub.to_csv(TAB / "subreddit_sbilanciati_tutti.csv", index=False)
    scelti = sub[sub["verso"] != ""]
    scelti.to_csv(TAB / "subreddit_sbilanciati.csv", index=False)
    sens = sensibilita_criterio(sub, commenti)
    sens.to_csv(TAB / "subreddit_sbilanciati_criteri.csv", index=False)
    nel_sbil = commenti["subreddit"].isin(set(scelti["subreddit"]))
    log.info("Subreddit sbilanciati: %d (F %d, M %d), soglia LR %.3f; commenti coinvolti %.1f%%", len(scelti),
             (scelti["verso"] == "femminile").sum(), (scelti["verso"] == "maschile").sum(), soglia, 100 * nel_sbil.mean())

    # 2. Commenti espliciti
    espl = commenti_espliciti(commenti)
    conteggi = pd.DataFrame([{"regola": r, "commenti": int(espl[r].sum()),
                              "quota commenti [%]": round(100 * float(espl[r].mean()), 3),
                              "utenti": int(commenti.loc[espl[r], "author"].nunique())}
                             for r in list(REGOLE) + ["esplicito"]])
    conteggi["regola"] = conteggi["regola"].replace({"esplicito": "almeno una regola"})
    conteggi.to_csv(TAB / "commenti_espliciti_conteggi.csv", index=False)
    _, testo_precisione = precisione_regole(campione_da_controllare(commenti, espl))

    # 3. Scenari
    tieni = {"nessuna rimozione": pd.Series(True, index=commenti.index),
             "senza subreddit sbilanciati": ~nel_sbil,
             "senza commenti espliciti": ~espl["esplicito"],
             "senza entrambi": ~nel_sbil & ~espl["esplicito"]}
    righe, pred, pesi = [], {}, {}
    for s in SCENARI:
        r, p, w = esegui_scenario(s, base, commenti, tieni[s], train, test)
        righe.append(r); pred[s] = p; pesi[s] = w
    confronto = pd.DataFrame(righe)

    # 4. Controlli casuali, ripetuti con piu' semi (stessi commenti per utente dello scenario, scelti a caso)
    pred_controlli, righe_c = {}, []
    for nome_c, scen in CONTROLLI.items():
        cv_r, te_r, preds = [], [], []
        for k in range(RIPETIZIONI_CONTROLLO):
            t = controllo_casuale(commenti, tieni[scen], seed=SEED + k)
            r, p, _ = esegui_scenario(f"{nome_c} (seme {SEED + k})", base, commenti, t, train, test, pesi=False)
            cv_r.append(r["macro-F1 CV"]); te_r.append(r["macro-F1 test"]); preds.append(p)
        pred_controlli[nome_c] = preds
        righe_c.append({"controllo": nome_c, "sorteggi": RIPETIZIONI_CONTROLLO, "semi": f"{SEED}–{SEED + RIPETIZIONI_CONTROLLO - 1}",
                        "macro-F1 CV media": round(float(np.mean(cv_r)), 4), "dev. std tra i sorteggi (CV)": round(float(np.std(cv_r)), 4),
                        "macro-F1 test media": round(float(np.mean(te_r)), 4), "dev. std tra i sorteggi (test)": round(float(np.std(te_r)), 4)})

    # Confronto equo: solo gli utenti di test presenti in tutti gli scenari e in tutti i controlli
    tutti_pred = list(pred.values()) + [p for ps in pred_controlli.values() for p in ps]
    comuni = set.intersection(*[set(p["author"]) for p in tutti_pred])
    confronto["macro-F1 test (utenti comuni)"] = [macro_f1_comuni(pred[s], comuni) for s in SCENARI]
    confronto["differenza test (utenti comuni)"] = (confronto["macro-F1 test (utenti comuni)"]
                                                   - confronto.loc[0, "macro-F1 test (utenti comuni)"]).round(4)
    controlli = pd.DataFrame(righe_c)
    controlli["macro-F1 test (utenti comuni) media"] = [
        round(float(np.mean([macro_f1_comuni(p, comuni) for p in pred_controlli[n]])), 4) for n in CONTROLLI]
    controlli["dev. std tra i sorteggi (test)"] = [
        round(float(np.std([macro_f1_comuni(p, comuni) for p in pred_controlli[n]])), 4) for n in CONTROLLI]
    confronto.to_csv(TAB / "shortcut_confronto.csv", index=False)
    controlli.to_csv(TAB / "shortcut_controlli_casuali.csv", index=False)

    fasce = []
    for s in SCENARI:
        g0 = pred[s][pred[s]["author"].isin(comuni)]
        for f in FASCE + ["tutti"]:
            g = g0 if f == "tutti" else g0[g0["fascia_commenti"].astype(str) == f]
            fasce.append({"scenario": s, "fascia": f, "utenti": len(g), "femminile": int(g["gender"].sum()),
                          "macro-F1": round(f1_score(g["gender"], g["pred"], average="macro", zero_division=0), 3)})
    fasce = pd.DataFrame(fasce)
    fasce.to_csv(TAB / "shortcut_per_fascia.csv", index=False)
    for s, w in pesi.items():
        w.to_csv(TAB / f"shortcut_pesi_{re.sub(r'[^a-z0-9]+', '_', s).strip('_')}.csv", index=False)
    grafico(fasce)

    log.info("\n%s", confronto.to_string(index=False))
    log.info("\n%s", controlli.to_string(index=False))
    # Tabella per fascia sui soli utenti di test comuni a tutti gli scenari e controlli: la riga "tutti" NON e' il
    # test completo (1.000 utenti), per questo differisce dalla macro-F1 test del 2.2c / 2.2d. Righe nell'ordine
    # delle fasce (il pivot le ordinerebbe alfabeticamente: 1-5, 21-100, 6-20, >100).
    etichetta_tutti = f"tutti ({len(comuni)} utenti comuni)"
    tab_fasce = (fasce.pivot(index="fascia", columns="scenario", values="macro-F1")
                 .reindex(FASCE + ["tutti"])[SCENARI]
                 .rename(index={"tutti": etichetta_tutti}).reset_index())
    log.info("Macro-F1 per fascia sui %d utenti di test comuni (non sui %d del test completo):\n%s",
             len(comuni), len(test), tab_fasce.to_string(index=False))

    tab_sub = scelti[["subreddit", "verso", "utenti", "femminili", "quota F", "Wilson basso", "Wilson alto", "LR", "P(F|s)"]]
    testo = f"""# ML4N Project 7 — Sezione 2.3b: rimozione delle scorciatoie

## Cosa impara davvero il modello?
{cosa_impara(confronto, controlli, pesi, base_f1)}

## 1. Subreddit sbilanciati (stimati sui soli utenti di training)
Due condizioni (dettagli e fonti nel docstring dello script):
- **effetto**, regola di Bayes con smoothing di Laplace: verso F se il subreddit da solo porta P(F|s) sopra 1/2,
  cioè LR = P(s|F)/P(s|M) > P(M)/P(F) = {soglia:.3f}; verso M con la soglia simmetrica sugli odds, LR < {1/soglia:.3f};
- **evidenza**: l'intervallo di Wilson al 95% della quota di donne tra gli utenti del subreddit esclude la quota
  della popolazione di training ({p_f:.3f}), cioè la differenza non è spiegabile dal caso (da verificare con il
  materiale del corso);
- almeno {MIN_UTENTI_SUBREDDIT} utenti di training.

Subreddit sbilanciati: {len(scelti)} ({(scelti['verso'] == 'femminile').sum()} verso F,
{(scelti['verso'] == 'maschile').sum()} verso M); i loro commenti sono il {100 * nel_sbil.mean():.1f}% del totale.
Quanto toglierebbero criteri diversi (solo descrittivo):

{md(sens)}

Verso F (primi 15):
{md(tab_sub[tab_sub['verso'] == 'femminile'].head(15))}

Verso M (primi 15):
{md(tab_sub[tab_sub['verso'] == 'maschile'].sort_values('LR').head(15))}

Elenco completo: `tables/subreddit_sbilanciati.csv`; tutti i subreddit: `tables/subreddit_sbilanciati_tutti.csv`.
Nella CV di ogni scenario l'elenco dei subreddit resta quello stimato sull'intero training (fold di validazione
compresi): l'effetto sulla CV è modesto, ma le colonne "macro-F1 CV" degli scenari non sono del tutto indipendenti
da quella scelta. Il test non entra mai nella scelta.

## 2. Commenti in cui l'autore rivela il genere
Espressioni regolari sul testo originale (maiuscole e minuscole indifferenti):
{chr(10).join(f'- **{k}**: `{v}`' for k, v in REGOLE.items())}

{md(conteggi)}

{testo_precisione} Le regole sono state rifinite guardando un primo campione di commenti di tutti gli utenti, test
compreso: il campione per la precisione è nuovo (seme {SEED + 1}).

## 3. Scenari (pipeline del 2.2c, iperparametri invariati)
{md(confronto)}

"utenti comuni": utenti di test presenti in tutti gli scenari e in tutti i sorteggi dei controlli ({len(comuni)}): il
confronto principale è su di loro, perché togliendo commenti alcuni utenti restano senza testo.

## 4. Controlli casuali
Ogni utente perde lo stesso numero di commenti dello scenario, scelti a caso; {RIPETIZIONI_CONTROLLO} sorteggi con semi
diversi. La differenza tra lo scenario e il suo controllo è l'effetto delle scorciatoie, al netto della quantità di testo.

{md(controlli)}

## Per numero di commenti (utenti di test comuni, fascia dal numero originale di commenti)
La tabella usa solo i {len(comuni)} utenti di test presenti in tutti gli scenari e in tutti i controlli (su {len(test)}):
la riga "tutti" è quindi la macro-F1 su questi utenti, non sull'intero test, e per "nessuna rimozione" vale
{confronto.loc[0, 'macro-F1 test (utenti comuni)']:.4f} invece di {confronto.loc[0, 'macro-F1 test']:.4f} (punto 2.2c).

{md(tab_fasce)}

## 5. Parole con il peso maggiore (peso x dev. std della feature)
"quota 1 utente": quota delle occorrenze della parola nel training dovuta al solo utente che la usa di più. Vicina a 1
= la parola è di fatto di un solo utente, e il suo peso descrive quell'utente, non un'abitudine di genere.

Nessuna rimozione:
{md(pesi['nessuna rimozione'])}

Senza entrambi:
{md(pesi['senza entrambi'])}

Grafico: `figures/shortcut_scenari.png`. Tutte le tabelle dei pesi: `tables/shortcut_pesi_*.csv`.
"""
    (RISULTATI / "report_s2_3b.md").write_text(testo, encoding="utf-8")
    log.info("Report: %s", RISULTATI / "report_s2_3b.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.3b")
