#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 2.2a: tre modelli con i parametri di default, su BoW e TF-IDF.

Modelli (tutti trattati nel corso):
  - Logistic Regression  -> loss logistica (6_EmpiricalRiskMinimization, 9_GradientLearning, lab_5)
  - Linear SVM           -> squared hinge loss, il default di LinearSVC (6_EmpiricalRiskMinimization;
                            10_SupervisedTechniques, slide 25)
  - k-Nearest Neighbors  -> nessuna loss, nessun addestramento vero (10_SupervisedTechniques, slide 63-64)
Ognuno con la configurazione di DEFAULT di scikit-learn: il tuning e' il punto 2.2c. L'unico argomento passato
e' random_state = SEED (Logistic Regression e Linear SVM), che non cambia il modello ma rende ripetibile
l'ordine con cui liblinear visita i dati. Per kNN il default e' la distanza euclidea (metric='minkowski', p=2).

Incertezza sul test: per ogni combinazione si riporta anche un intervallo bootstrap al 95% della macro-F1,
ricampionando gli utenti di test (da verificare con il materiale del corso: serve solo a dire se due macro-F1
sono distinguibili con 1.000 utenti di test).

Per ogni combinazione modello x rappresentazione: training sui 4.000 utenti di training (vettorizzazione
compresa, dentro la Pipeline), valutazione su training E test, confusion matrix e classification report,
tempo di training e warning di convergenza (la verifica con max_iter alto e' in s2_2_verifiche.py).

Esecuzione, dalla cartella codice/ (dopo s2_1_dataset.py):
    python s2_2a_default.py
Output in codice/risultati_sezione2/: tables/, figures/, classification_reports_default.txt, report_s2_2a.md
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
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from comune import (ETICHETTE, FIG, RISULTATI, SEED, TAB, addestra, baseline_macro_f1, carica_split, configura_log,
                    crea_pipeline, esegui, intervallo_bootstrap, md)

log = logging.getLogger("ML4N")

MODELLI = {
    "Logistic Regression": lambda: LogisticRegression(random_state=SEED),
    "Linear SVM": lambda: LinearSVC(random_state=SEED),
    "kNN": KNeighborsClassifier,
}
RAPPRESENTAZIONI = {"BoW": "bow", "TF-IDF": "tfidf"}
NOMI_CLASSI = [ETICHETTE[0], ETICHETTE[1]]


def metriche(y_vero, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_vero, y_pred),
        "precision femminile": precision_score(y_vero, y_pred, pos_label=1, zero_division=0),
        "recall femminile": recall_score(y_vero, y_pred, pos_label=1, zero_division=0),
        "F1 maschile": f1_score(y_vero, y_pred, pos_label=0, zero_division=0),
        "F1 femminile": f1_score(y_vero, y_pred, pos_label=1, zero_division=0),
        "macro-F1": f1_score(y_vero, y_pred, average="macro", zero_division=0),
    }


def addestra_e_valuta(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict, list[str]]:
    righe, confusioni, testi = [], {}, []
    for nome_modello, crea in MODELLI.items():
        for nome_rapp, rapp in RAPPRESENTAZIONI.items():
            pipe = crea_pipeline(rapp, crea())            # parametri di default
            t_train, converge = addestra(pipe, train["doc"], train["gender"])
            if not converge:
                log.warning("%s %s: ConvergenceWarning con i parametri di default (vedi s2_2_verifiche.py)",
                            nome_modello, nome_rapp)

            for nome_ins, df in (("training", train), ("test", test)):
                t0 = time.perf_counter()
                pred = pipe.predict(df["doc"])
                t_pred = time.perf_counter() - t0
                m = metriche(df["gender"], pred)
                lo, hi = intervallo_bootstrap(df["gender"], pred) if nome_ins == "test" else (np.nan, np.nan)
                righe.append({"modello": nome_modello, "rappresentazione": nome_rapp, "insieme": nome_ins,
                              "utenti": len(df),
                              **{k: round(v, 4) for k, v in m.items()},
                              "macro-F1 IC95 basso": round(lo, 3), "macro-F1 IC95 alto": round(hi, 3),
                              "tempo training [s]": round(t_train, 2), "tempo predizione [s]": round(t_pred, 2),
                              "convergenza": "si" if converge else "NO (ConvergenceWarning)"})
                cm = confusion_matrix(df["gender"], pred, labels=[0, 1])
                confusioni[(nome_modello, nome_rapp, nome_ins)] = cm
                cr = classification_report(df["gender"], pred, labels=[0, 1], target_names=NOMI_CLASSI,
                                           digits=3, zero_division=0)
                titolo = f"{nome_modello} — {nome_rapp} — {nome_ins}"
                testi.append(f"{'=' * len(titolo)}\n{titolo}\n{'=' * len(titolo)}\n"
                             f"Confusion matrix (righe = vero, colonne = predetto; ordine: maschile, femminile)\n"
                             f"{pd.DataFrame(cm, index=['vero maschile', 'vero femminile'], columns=['pred. maschile', 'pred. femminile']).to_string()}\n\n"
                             f"{cr}")
                log.info("%s | macro-F1 %.3f | accuracy %.3f", titolo, m["macro-F1"], m["accuracy"])
    return pd.DataFrame(righe), confusioni, testi


def grafico_confusioni(confusioni: dict, insieme: str) -> None:
    fig, axes = plt.subplots(len(MODELLI), len(RAPPRESENTAZIONI), figsize=(8.5, 3.0 * len(MODELLI)))
    for i, nome_modello in enumerate(MODELLI):
        for j, nome_rapp in enumerate(RAPPRESENTAZIONI):
            ax = axes[i, j]
            cm = confusioni[(nome_modello, nome_rapp, insieme)]
            quota = cm / cm.sum(axis=1, keepdims=True)          # quota per classe vera (recall sulla diagonale)
            ax.imshow(quota, cmap="Blues", vmin=0, vmax=1)
            for r in range(2):
                for c in range(2):
                    ax.text(c, r, f"{cm[r, c]}\n({quota[r, c]:.0%})", ha="center", va="center",
                            color="white" if quota[r, c] > 0.6 else "black", fontsize=10)
            ax.set_xticks([0, 1], ["pred. M", "pred. F"]); ax.set_yticks([0, 1], ["vero M", "vero F"])
            ax.set_title(f"{nome_modello} — {nome_rapp}", fontsize=10)
    fig.suptitle(f"Confusion matrix sul {insieme} (parametri di default; % = quota della classe vera)", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG / f"confusion_default_{insieme}.png", dpi=150, bbox_inches="tight")
    plt.close()


def grafico_train_test(tab: pd.DataFrame, base: float) -> None:
    piv = tab.pivot_table(index=["modello", "rappresentazione"], columns="insieme", values="macro-F1", sort=False)
    etichette = [f"{m}\n{r}" for m, r in piv.index]
    x = np.arange(len(piv))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - 0.2, piv["training"], width=0.4, color="#9aa5b1", label="training")
    ax.bar(x + 0.2, piv["test"], width=0.4, color="#2f6fd6", label="test")
    for xi, (tr, te) in zip(x, piv[["training", "test"]].to_numpy()):
        ax.text(xi - 0.2, tr + 0.01, f"{tr:.2f}", ha="center", fontsize=9)
        ax.text(xi + 0.2, te + 0.01, f"{te:.2f}", ha="center", fontsize=9)
    ax.axhline(base, color="black", ls="--", lw=1, label=f"baseline (classe maggioritaria) {base:.2f}")
    ax.set_xticks(x, etichette, fontsize=9); ax.set_ylim(0, 1.22); ax.set_ylabel("macro-F1")
    ax.set_title("macro-F1 su training e test — parametri di default")
    ax.legend(loc="upper center", ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(FIG / "macro_f1_default_train_test.png", dpi=150, bbox_inches="tight")
    plt.close()


def conclusioni(tab: pd.DataFrame, base_f1: float) -> str:
    """Testo delle conclusioni calcolato dai numeri: cosi' resta coerente se i risultati cambiano."""
    test = tab[tab["insieme"] == "test"].sort_values("macro-F1", ascending=False).reset_index(drop=True)
    train = tab[tab["insieme"] == "training"].set_index(["modello", "rappresentazione"])
    m = test.iloc[0]
    # combinazioni indistinguibili dalla migliore: la loro macro-F1 cade nell'intervallo bootstrap della migliore
    pari = test[(test.index > 0) & (test["macro-F1"] >= m["macro-F1 IC95 basso"])]
    righe = [f"- **Migliore sul test: {m['modello']} con {m['rappresentazione']}**, macro-F1 {m['macro-F1']:.3f} "
             f"(IC95 {m['macro-F1 IC95 basso']:.3f}–{m['macro-F1 IC95 alto']:.3f}), contro {base_f1:.3f} della baseline."]
    if len(pari):
        righe.append("- La differenza con " + ", ".join(f"{r['modello']} {r['rappresentazione']} ({r['macro-F1']:.3f})"
                                                     for _, r in pari.iterrows())
                     + " è dentro l'intervallo bootstrap della migliore: con 1.000 utenti di test queste combinazioni "
                       "non sono distinguibili, e la classifica tra loro non va letta come un risultato.")
    for modello in MODELLI:
        d = test[test["modello"] == modello].set_index("rappresentazione")["macro-F1"]
        righe.append(f"- {modello}: TF-IDF {d['TF-IDF']:.3f}, BoW {d['BoW']:.3f} sul test; macro-F1 di training "
                     f"{train.at[(modello, 'TF-IDF'), 'macro-F1']:.3f} / {train.at[(modello, 'BoW'), 'macro-F1']:.3f}.")
    non_conv = tab[(tab["insieme"] == "training") & (tab["convergenza"] != "si")]
    if len(non_conv):
        righe.append("- Non convergono con i default: " + ", ".join(f"{r['modello']} {r['rappresentazione']}"
                                                                  for _, r in non_conv.iterrows())
                     + ". Il loro risultato dipende da dove si è fermato l'ottimizzatore: `report_s2_2_verifiche.md` "
                       "ripete la stessa configurazione fino a convergenza e mostra se la classifica cambia.")
    knn_train = train.xs("kNN", level="modello")["macro-F1"].max()
    lin_train = train.drop(index="kNN", level="modello")["macro-F1"].min()
    righe.append(f"- I modelli lineari arrivano quasi a 1 sul training (almeno {lin_train:.3f}) e perdono molto sul test: "
                 f"overfitting. Il kNN resta basso già sul training (al più {knn_train:.3f}): underfitting, perché con "
                 "vettori non normalizzati la distanza euclidea misura soprattutto quanto scrive un utente. Diagnosi e "
                 "prove nel punto 2.2b; i rimedi (regolarizzazione, peso delle classi, distanza coseno) nel 2.2c.")
    righe.append("- Con i default la TF-IDF delle slide, non normalizzata, ha valori più grandi della BoW: a parità di C "
                 "la regolarizzazione pesa meno, e per la Linear SVM questo può peggiorare il test. Il confronto tra "
                 "rappresentazioni va fatto dopo il tuning (2.2c), non con i default.")
    return "\n".join(righe)


def report(tab: pd.DataFrame, base_f1: float, base_acc: float) -> None:
    sintesi = (tab.pivot_table(index=["modello", "rappresentazione"], columns="insieme",
                               values=["accuracy", "macro-F1"], sort=False).round(3))
    sintesi.columns = [f"{m} {i}" for m, i in sintesi.columns]
    sintesi = sintesi.reset_index()
    ic = tab[tab["insieme"] == "test"][["modello", "rappresentazione", "macro-F1 IC95 basso", "macro-F1 IC95 alto"]]
    sintesi = sintesi.merge(ic, on=["modello", "rappresentazione"])
    tempi = tab[tab["insieme"] == "training"][["modello", "rappresentazione", "tempo training [s]", "convergenza"]]
    n_tr = int(tab.loc[tab["insieme"] == "training", "utenti"].iloc[0])
    n_te = int(tab.loc[tab["insieme"] == "test", "utenti"].iloc[0])
    testo = f"""# ML4N Project 7 — Sezione 2.2a: modelli con parametri di default

Training sui {n_tr:,} utenti di training, valutazione su training e test ({n_te:,} utenti). Baseline (sempre
"maschile") sul test: macro-F1 {base_f1:.3f}, accuracy {base_acc:.3f}.
Modelli: Logistic Regression (loss logistica), Linear SVM (squared hinge loss) e kNN [S6; S10, pp. 25, 63–64; lab_5, lab_6].

## Sintesi
{md(sintesi)}

IC95: intervallo bootstrap al 95% della macro-F1 sul test (1.000 ricampionamenti degli utenti di test;
da verificare con il materiale del corso). Grafico: `figures/macro_f1_default_train_test.png`.

## Conclusioni
{conclusioni(tab, base_f1)}

## Metriche complete
{md(tab.drop(columns=["tempo training [s]", "tempo predizione [s]", "utenti"]))}

## Tempi di training e convergenza
{md(tempi)}

Il tempo è quello dell'addestramento sul training (vettorizzazione compresa), misurato una volta in questo script:
`report_s2_2_verifiche.md` lo rimisura in condizioni controllate.

Confusion matrix e classification report di ogni combinazione: `classification_reports_default.txt` e
`figures/confusion_default_training.png`, `figures/confusion_default_test.png`.
"""
    (RISULTATI / "report_s2_2a.md").write_text(testo, encoding="utf-8")


def main() -> int:
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    configura_log("s2_2a")

    train, test = carica_split()
    log.info("Training: %s utenti — test: %s utenti", f"{len(train):,}", f"{len(test):,}")
    tab, confusioni, testi = addestra_e_valuta(train, test)

    tab.to_csv(TAB / "metriche_default.csv", index=False, encoding="utf-8")
    (RISULTATI / "classification_reports_default.txt").write_text("\n\n".join(testi), encoding="utf-8")
    for ins in ("training", "test"):
        grafico_confusioni(confusioni, ins)
    base_f1 = baseline_macro_f1(test["gender"])
    base_acc = float((test["gender"] == np.bincount(train["gender"]).argmax()).mean())
    grafico_train_test(tab, base_f1)
    report(tab, base_f1, base_acc)
    print("\n\n".join(testi))
    log.info("Metriche:\n%s", tab.to_string(index=False))
    log.info("FINE. Report: %s", RISULTATI / "report_s2_2a.md")
    return 0


if __name__ == "__main__":
    esegui(main, "Sezione 2.2a")
