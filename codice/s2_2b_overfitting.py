#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.2b: overfitting o underfitting? Le prove.

Strumenti del corso (7_ModelValidationSelection, 8_Metrics_Hyperparameter_tuning):
  1. divario tra metrica sul training e sul test (dai risultati di s2_2a_default.py, che la traccia chiede di
     riportare: servono solo a descrivere i default, nessuna scelta si basa su di essi);
  2. LEARNING CURVE: macro-F1 di training e di validazione al crescere del numero di utenti di training
     -> dice se servirebbero piu' dati (varianza) o se il modello e' troppo semplice (bias) [S8, pp. 30-32];
  3. VALIDATION CURVE: macro-F1 al variare dell'iperparametro che controlla la complessita'
     (C per Logistic Regression e Linear SVM, k per kNN) -> mostra il passaggio underfitting -> overfitting
     [S8, pp. 36-37; S7, pp. 28-32].

Le curve usano SOLO i 4.000 utenti di training, con StratifiedKFold a 5 fold: il test set resta intatto.
Ogni fold riaddestra l'intera Pipeline (vocabolario e idf compresi).

Scelte:
  - la rappresentazione (BoW o TF-IDF) di ogni modello si sceglie con la CV sul training, non guardando il test
    del 2.2a (il test non si usa per scegliere [S7, pp. 53-54]);
  - i modelli sono quelli di default del 2.2a (class_weight = None), con max_iter alto (comune.MAX_ITER_*) cosi'
    ogni punto converge e la curva misura l'effetto di C, non quello di un'ottimizzazione interrotta (lab_5);
    la convergenza si controlla al C piu' grande, il caso piu' lento;
  - error_score = "raise": un fold che fallisce ferma lo script invece di diventare un NaN nella curva.

Esecuzione, dalla cartella codice/ (dopo s2_2a_default.py):
    python3 s2_2b_overfitting.py
"""

from __future__ import annotations

import logging
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, learning_curve, validation_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from comune import (FIG, MAX_ITER_LOGREG, MAX_ITER_SVM, N_JOBS, RISULTATI, SEED, TAB, addestra, baseline_macro_f1,
                    carica_split, configura_log, controlla_convergenza, crea_cv, crea_pipeline, esegui, md)

CV = crea_cv()
SCORING = "f1_macro"
log = logging.getLogger("ML4N")
NOMI_RAPP = {"bow": "BoW", "tfidf": "TF-IDF"}

# Per ogni modello: l'iperparametro di complessita', i valori da provare (griglie logaritmiche, 8_Metrics) e il
# valore di default di scikit-learn. Verso sinistra il modello e' piu' semplice.
ESPERIMENTI = {
    "Logistic Regression": {
        "modello": LogisticRegression(max_iter=MAX_ITER_LOGREG, random_state=SEED),
        "parametro": "modello__C", "valori": np.logspace(-4, 2, 7), "default": 1.0,
        "asse": "C (inverso della regolarizzazione, scala log)", "log": True,
    },
    "Linear SVM": {
        "modello": LinearSVC(max_iter=MAX_ITER_SVM, random_state=SEED),
        "parametro": "modello__C", "valori": np.logspace(-5, 1, 7), "default": 1.0,
        "asse": "C (inverso della regolarizzazione, scala log)", "log": True,
    },
    "kNN": {
        "modello": KNeighborsClassifier(),
        # k grande = modello piu' semplice (decisione mediata su molti vicini): valori in ordine decrescente
        "parametro": "modello__n_neighbors", "valori": np.array([201, 101, 51, 21, 11, 5, 3, 1]), "default": 5,
        "asse": "k = numero di vicini (da semplice a complesso)", "log": False,
    },
}
DIMENSIONI = np.linspace(0.1, 1.0, 7)        # quota dei dati di training di ogni fold


def divario_train_test() -> pd.DataFrame:
    f = TAB / "metriche_default.csv"
    if not f.is_file():
        raise FileNotFoundError(f"Manca {f}: eseguire prima s2_2a_default.py")
    tab = pd.read_csv(f)
    piv = tab.pivot_table(index=["modello", "rappresentazione"], columns="insieme", values="macro-F1", sort=False)
    piv["divario (training - test)"] = piv["training"] - piv["test"]
    piv = piv.round(3).reset_index()
    piv.to_csv(TAB / "overfitting_divario_train_test.csv", index=False)
    return piv


def scegli_rappresentazioni(train: pd.DataFrame) -> pd.DataFrame:
    """Per ogni modello di default, BoW o TF-IDF in base alla macro-F1 di CV sul solo training."""
    righe = []
    for nome, e in ESPERIMENTI.items():
        for rapp in ("bow", "tfidf"):
            s = cross_val_score(crea_pipeline(rapp, e["modello"]), train["doc"], train["gender"], cv=CV,
                                scoring=SCORING, n_jobs=N_JOBS, error_score="raise")
            righe.append({"modello": nome, "rappresentazione": NOMI_RAPP[rapp], "chiave": rapp,
                          "macro-F1 CV": round(s.mean(), 4), "dev. std CV": round(s.std(), 4)})
    tab = pd.DataFrame(righe)
    migliore = tab.loc[tab.groupby("modello", sort=False)["macro-F1 CV"].idxmax()]
    tab["usata per le curve"] = np.where(tab.index.isin(migliore.index), "si'", "")
    for _, r in migliore.iterrows():
        ESPERIMENTI[r["modello"]]["rappresentazione"] = r["chiave"]
    tab = tab.drop(columns="chiave")
    tab.to_csv(TAB / "overfitting_scelta_rappresentazione.csv", index=False)
    return tab


def curve_di_apprendimento(train: pd.DataFrame, base: float) -> pd.DataFrame:
    righe = []
    fig, axes = plt.subplots(1, len(ESPERIMENTI), figsize=(15, 4.4), sharey=True)
    for ax, (nome, e) in zip(axes, ESPERIMENTI.items()):
        t0 = time.perf_counter()
        pipe = crea_pipeline(e["rappresentazione"], e["modello"])
        n, s_tr, s_va = learning_curve(pipe, train["doc"], train["gender"], train_sizes=DIMENSIONI, cv=CV,
                                       scoring=SCORING, n_jobs=N_JOBS, shuffle=True, random_state=SEED,
                                       error_score="raise")
        log.info("Learning curve %s: %.0f s", nome, time.perf_counter() - t0)
        for ni, tr, va in zip(n, s_tr, s_va):
            righe.append({"modello": nome, "rappresentazione": NOMI_RAPP[e["rappresentazione"]],
                          "utenti di training": int(ni),
                          "macro-F1 training": round(tr.mean(), 4), "dev. std training": round(tr.std(), 4),
                          "macro-F1 validazione": round(va.mean(), 4), "dev. std validazione": round(va.std(), 4)})
        for s, col, et in ((s_tr, "#9aa5b1", "training"), (s_va, "#2f6fd6", "validazione (CV 5 fold)")):
            ax.plot(n, s.mean(axis=1), marker="o", color=col, label=et)
            ax.fill_between(n, s.mean(axis=1) - s.std(axis=1), s.mean(axis=1) + s.std(axis=1), color=col, alpha=0.2)
        ax.axhline(base, color="black", ls="--", lw=1, label=f"baseline {base:.2f}")
        ax.set_title(f"{nome} ({NOMI_RAPP[e['rappresentazione']]})")
        ax.set_xlabel("Utenti di training"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1"); axes[0].set_ylim(0.3, 1.05); axes[0].legend(loc="lower right")
    fig.suptitle("Learning curve: il divario tra training e validazione si riduce con piu' dati?")
    plt.tight_layout()
    plt.savefig(FIG / "learning_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    tab = pd.DataFrame(righe)
    tab.to_csv(TAB / "learning_curve.csv", index=False)
    return tab


def curve_di_validazione(train: pd.DataFrame, base: float) -> pd.DataFrame:
    righe = []
    fig, axes = plt.subplots(1, len(ESPERIMENTI), figsize=(15, 4.4), sharey=True)
    for ax, (nome, e) in zip(axes, ESPERIMENTI.items()):
        t0 = time.perf_counter()
        pipe = crea_pipeline(e["rappresentazione"], e["modello"])
        s_tr, s_va = validation_curve(pipe, train["doc"], train["gender"], param_name=e["parametro"],
                                      param_range=e["valori"], cv=CV, scoring=SCORING, n_jobs=N_JOBS,
                                      error_score="raise")
        log.info("Validation curve %s: %.0f s", nome, time.perf_counter() - t0)
        x = np.arange(len(e["valori"])) if not e["log"] else e["valori"]
        for v, tr, va in zip(e["valori"], s_tr, s_va):
            righe.append({"modello": nome, "rappresentazione": NOMI_RAPP[e["rappresentazione"]],
                          "parametro": e["parametro"].replace("modello__", ""), "valore": float(f"{v:.6g}"),
                          "macro-F1 training": round(tr.mean(), 4), "macro-F1 validazione": round(va.mean(), 4),
                          "dev. std validazione": round(va.std(), 4),
                          "divario": round(tr.mean() - va.mean(), 4)})
        for s, col, et in ((s_tr, "#9aa5b1", "training"), (s_va, "#2f6fd6", "validazione (CV 5 fold)")):
            ax.plot(x, s.mean(axis=1), marker="o", color=col, label=et)
            ax.fill_between(x, s.mean(axis=1) - s.std(axis=1), s.mean(axis=1) + s.std(axis=1), color=col, alpha=0.2)
        migliore = int(np.argmax(s_va.mean(axis=1)))
        ax.axvline(x[migliore], color="#2f6fd6", ls=":", lw=1)
        ax.annotate(f"migliore: {e['valori'][migliore]:g}\nmacro-F1 {s_va.mean(axis=1)[migliore]:.3f}",
                    (x[migliore], s_va.mean(axis=1)[migliore]), xytext=(6, -32), textcoords="offset points", fontsize=8)
        if e["log"]:
            ax.set_xscale("log")
        else:
            ax.set_xticks(x, [f"{v:g}" for v in e["valori"]])
        ax.axhline(base, color="black", ls="--", lw=1, label=f"baseline {base:.2f}")
        ax.set_title(f"{nome} ({NOMI_RAPP[e['rappresentazione']]})")
        ax.set_xlabel(e["asse"]); ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro-F1"); axes[0].set_ylim(0.3, 1.05); axes[0].legend(loc="lower right")
    fig.suptitle("Validation curve: da underfitting (sinistra) a overfitting (destra)")
    plt.tight_layout()
    plt.savefig(FIG / "validation_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    tab = pd.DataFrame(righe)
    tab.to_csv(TAB / "validation_curve.csv", index=False)
    return tab


def convergenza_estremi(train: pd.DataFrame) -> pd.DataFrame:
    """I worker di validation_curve non riportano i ConvergenceWarning: si riaddestra a parte il caso piu' lento."""
    righe = []
    for nome, e in ESPERIMENTI.items():
        if not hasattr(e["modello"], "max_iter"):
            continue
        valore = float(np.max(e["valori"]))
        pipe = crea_pipeline(e["rappresentazione"], e["modello"]).set_params(**{e["parametro"]: valore})
        _, converge = addestra(pipe, train["doc"], train["gender"])
        stato = controlla_convergenza(pipe.named_steps["modello"], f"{nome} con {e['parametro']} = {valore:g}")
        righe.append({"modello": nome, "valore piu' complesso": valore, "max_iter": e["modello"].max_iter,
                      "iterazioni": int(np.max(pipe.named_steps["modello"].n_iter_)),
                      "converge": "si'" if converge and stato == "si'" else "NO"})
    tab = pd.DataFrame(righe)
    tab.to_csv(TAB / "overfitting_convergenza.csv", index=False)
    return tab


def diagnosi(divario: pd.DataFrame, lc: pd.DataFrame, vc: pd.DataFrame) -> str:
    """Risposte alla traccia ("overfitting o underfitting? perche'? come intervenire?") calcolate dai numeri."""
    righe = []
    for nome, e in ESPERIMENTI.items():
        l = lc[lc["modello"] == nome]
        v = vc[vc["modello"] == nome].reset_index(drop=True)
        primo, ultimo = l.iloc[0], l.iloc[-1]
        guadagno = ultimo["macro-F1 validazione"] - l.iloc[-2]["macro-F1 validazione"]
        gap = ultimo["macro-F1 training"] - ultimo["macro-F1 validazione"]
        i_best = int(v["macro-F1 validazione"].idxmax())
        best = v.iloc[i_best]
        i_def = int((v["valore"] - e["default"]).abs().idxmin())
        default = v.iloc[i_def]
        pari = v[v["macro-F1 validazione"] >= best["macro-F1 validazione"] - best["dev. std validazione"]]["valore"]
        bordo = i_best in (0, len(v) - 1)
        if gap > 0.15:
            tipo = (f"**overfitting** (varianza): con tutti gli utenti di training la macro-F1 è {ultimo['macro-F1 training']:.3f} "
                    f"sul training e {ultimo['macro-F1 validazione']:.3f} in validazione (divario {gap:.3f})")
        elif ultimo["macro-F1 training"] < 0.8:
            tipo = (f"**underfitting** (bias): training {ultimo['macro-F1 training']:.3f} e validazione "
                    f"{ultimo['macro-F1 validazione']:.3f} sono bassi e vicini (divario {gap:.3f})")
        else:
            tipo = f"nessun forte squilibrio (training {ultimo['macro-F1 training']:.3f}, validazione {ultimo['macro-F1 validazione']:.3f})"
        righe.append(f"- **{nome}** ({NOMI_RAPP[e['rappresentazione']]}): {tipo}.")
        righe.append(f"  - Learning curve: la validazione passa da {primo['macro-F1 validazione']:.3f} con {primo['utenti di training']:,} "
                     f"utenti a {ultimo['macro-F1 validazione']:.3f} con {ultimo['utenti di training']:,}; l'ultimo passo aggiunge "
                     f"{guadagno:+.3f} (dev. std tra i fold {ultimo['dev. std validazione']:.3f}). "
                     + ("Sta ancora crescendo: più dati aiuterebbero." if guadagno > ultimo["dev. std validazione"] / 2
                        else "La crescita è ormai dentro la variabilità tra i fold: più dati aiuterebbero poco."))
        righe.append(f"  - Validation curve: al default ({e['parametro'].replace('modello__', '')} = {e['default']:g}) "
                     f"training {default['macro-F1 training']:.3f}, validazione {default['macro-F1 validazione']:.3f}; il massimo "
                     f"della validazione è {best['macro-F1 validazione']:.3f} a {best['valore']:g}"
                     + (" (sul bordo della griglia)" if bordo else "")
                     + f". Valori entro una dev. std dal massimo: {', '.join(f'{x:g}' for x in pari)}: tra questi la "
                       "differenza non è distinguibile dal rumore.")
    lin = divario[divario["modello"] != "kNN"]["divario (training - test)"]
    righe += [
        "",
        "**Perché.** Con circa 12.000 parole per 4.000 utenti un modello lineare ha abbastanza parametri per separare "
        f"perfettamente il training (divario training–test dei default fino a {lin.max():.3f}), imparando anche parole "
        "di singoli utenti: è varianza dovuta a un modello grande rispetto ai dati [S7, pp. 31–32]. Riducendo C (più "
        "regolarizzazione) il training scende e il divario si chiude; con C troppo piccolo scendono entrambi "
        "(underfitting). Il kNN invece resta basso anche sul training: in migliaia di dimensioni, con vettori non "
        "normalizzati, la distanza euclidea misura soprattutto quanto scrive un utente (maledizione della "
        "dimensionalità [S3, p. 46]), e più vicini o più dati non bastano.",
        "",
        "**Come intervenire** (applicato nel 2.2c, scegliendo in cross-validation): più regolarizzazione (C piccolo) "
        "per i modelli lineari; meno feature (min_df più alto, max_df più basso); peso bilanciato delle classi, per non "
        "sacrificare la classe minoritaria (le curve qui usano i default, class_weight = None); per il kNN una distanza "
        "che ignori la lunghezza dei vettori (coseno). Più dati aiuterebbero dove la learning curve sale ancora, ma il "
        "dataset è fisso.",
    ]
    return "\n".join(righe)


def report(divario, scelta, lc, vc, conv) -> None:
    estremi = lc.groupby("modello", sort=False).agg(
        rappresentazione=("rappresentazione", "first"),
        primo=("utenti di training", "first"), val_primo=("macro-F1 validazione", "first"),
        ultimo=("utenti di training", "last"), val_ultimo=("macro-F1 validazione", "last"),
        train_ultimo=("macro-F1 training", "last")).reset_index()
    testo = f"""# ML4N Project 7 — Sezione 2.2b: overfitting e underfitting

## Risposta
{diagnosi(divario, lc, vc)}

## 1. Divario tra training e test (parametri di default, punto 2.2a)
{md(divario)}

## 2. Rappresentazione usata nelle curve (scelta in CV sul training)
{md(scelta)}

## 3. Learning curve (CV a 5 fold sui 4.000 utenti di training)
{md(estremi.rename(columns={"primo": "utenti (min)", "val_primo": "macro-F1 val. (min)", "ultimo": "utenti (max)",
                             "val_ultimo": "macro-F1 val. (max)", "train_ultimo": "macro-F1 training (max)"}))}

Tabella completa: `tables/learning_curve.csv`; grafico: `figures/learning_curve.png` (bande: ±1 dev. std tra i fold).

## 4. Validation curve
Modelli di default (class_weight = None), con max_iter alto: i valori ottimi di C qui non coincidono con quelli del
2.2c, dove la griglia include anche class_weight = balanced e le soglie del vocabolario.

{md(vc)}

Grafico: `figures/validation_curve.png`.

Convergenza al valore più complesso della griglia (il caso più lento):

{md(conv)}
"""
    (RISULTATI / "report_s2_2b.md").write_text(testo, encoding="utf-8")


def main() -> int:
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    configura_log("s2_2b")

    train, _ = carica_split()          # il test non si usa: le curve lavorano solo sul training
    base = baseline_macro_f1(train["gender"])
    divario = divario_train_test()
    log.info("Divario training/test:\n%s", divario.to_string(index=False))
    scelta = scegli_rappresentazioni(train)
    log.info("Rappresentazioni (CV sul training):\n%s", scelta.to_string(index=False))
    lc = curve_di_apprendimento(train, base)
    log.info("Learning curve:\n%s", lc.to_string(index=False))
    vc = curve_di_validazione(train, base)
    log.info("Validation curve:\n%s", vc.to_string(index=False))
    conv = convergenza_estremi(train)
    log.info("Convergenza:\n%s", conv.to_string(index=False))
    report(divario, scelta, lc, vc, conv)
    log.info("FINE. Report: %s", RISULTATI / "report_s2_2b.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.2b")
