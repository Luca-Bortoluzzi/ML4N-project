#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML4N Project 7 — Sezione 1.2: pulizia e preprocessing del testo.

Legge i CSV ORIGINALI (gli stessi della Sezione 1.1), ripete la pulizia di qualita'
dei dati della Sezione 1.1 e applica preprocessing.preprocess() a ogni commento.

Riferimenti: rumore [S3, p. 18]; preprocessing dei documenti (document splitting, tokenizzazione, case
normalization, stopword, stemming) [S3, pp. 71-76].

Esecuzione (sul cluster, dalla cartella codice/):
    source ~/ml4n-env/bin/activate
    nohup python3 s1_2_preprocessing.py > log_s1_2.txt 2>&1 &          # dati completi
    ML4N_RIGHE_TEST=5000 python3 s1_2_preprocessing.py                 # prova veloce sulle prime righe

Output in CARTELLA_RISULTATI:
    supervised_preproc.csv, unsupervised_preproc.csv  -> dataset con colonne clean_text e n_token
                                                         (n_token = 0: commento vuoto dopo il preprocessing)
    riepilogo_preprocessing.csv                               -> conteggi da riportare nella relazione
    esempi_preprocessing_<dataset>.csv                        -> 30 esempi prima/dopo da controllare a mano
    report_s1_2.md                                            -> risposte ai punti 1.2a-c
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from comune import DIR_PREPROC, FILE_SUPERVISED, FILE_UNSUPERVISED, N_JOBS, SEED, md
from preprocessing import MANTIENI_NEGAZIONI, SEGNAPOSTO_RIMOSSI, STOP_WORDS, preprocess, preprocess_many

# ======================================================================
# CONFIGURAZIONE — i percorsi e il seme stanno in comune.py
# ======================================================================
CARTELLA_RISULTATI = DIR_PREPROC

# Prova: ML4N_RIGHE_TEST=N legge solo le prime N righe di ogni CSV. Non impostata = dataset completo
# (run_all.sh rifiuta di partire se e' impostata).
N_RIGHE_TEST = int(os.environ["ML4N_RIGHE_TEST"]) if os.environ.get("ML4N_RIGHE_TEST") else None
DIMENSIONE_BLOCCO = 20_000
ESEMPI_REPORT = [
    "Haha you've got a legit source, no way I'm gonna argue with that.",
    "&gt; quoted line\nCanadians being nice. We suck. [link](http://example.com/a.gif) u/someone",
    "I don't think the café's résumé is playing well... 10/10 :)",
]
COLONNE = ["author", "subreddit", "created_utc", "body"]


def leggi_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"File non trovato: {path}. Correggere CARTELLA_DATI / FILE_*.")
    # Come in s1_1_esplorazione.py: solo le celle vuote sono mancanti ("None", "NA", "null" restano testo).
    df = pd.read_csv(path, nrows=N_RIGHE_TEST, low_memory=False, encoding="utf-8",
                     keep_default_na=False, na_values=[""])
    df.columns = df.columns.str.strip()
    mancanti = set(COLONNE) - set(df.columns)
    if mancanti:
        raise ValueError(f"{path.name}: mancano le colonne {sorted(mancanti)}")
    return df[COLONNE]


def pulizia_qualita(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stessa politica della Sezione 1.1 (slide 'Data Quality') + segnaposto rimossi."""
    stats = {"righe_lette": len(df)}
    df = df.drop_duplicates(keep="first").copy()
    stats["duplicati_esatti_rimossi"] = stats["righe_lette"] - len(df)

    df["author"] = df["author"].astype("string").str.strip()
    df["subreddit"] = df["subreddit"].astype("string").str.strip()
    df["body"] = df["body"].astype("string")
    vuoti = df["author"].isna() | (df["author"] == "") | df["body"].isna() | (df["body"].str.strip() == "")
    stats["righe_senza_testo_o_autore"] = int(vuoti.sum())
    df = df.loc[~vuoti]

    segnaposto = df["body"].str.strip().str.lower().isin(SEGNAPOSTO_RIMOSSI)
    stats["commenti_deleted_removed"] = int(segnaposto.sum())
    df = df.loc[~segnaposto].copy()
    return df, stats


def preprocess_parallelo(testi: list[str]) -> list[str]:
    blocchi = [testi[i:i + DIMENSIONE_BLOCCO] for i in range(0, len(testi), DIMENSIONE_BLOCCO)]
    if N_JOBS == 1 or len(blocchi) == 1:
        risultati = [preprocess_many(b) for b in blocchi]
    else:
        risultati = Parallel(n_jobs=N_JOBS)(delayed(preprocess_many)(b) for b in blocchi)
    return [t for blocco in risultati for t in blocco]


def elabora(nome: str, path: Path, out: Path) -> dict:
    log = logging.getLogger("ML4N")
    t0 = time.perf_counter()
    df, stats = pulizia_qualita(leggi_csv(path))
    log.info("%s: %s righe lette, %s dopo la pulizia di qualita'", nome,
             f"{stats['righe_lette']:,}", f"{len(df):,}")

    df["clean_text"] = preprocess_parallelo(df["body"].tolist())
    df["n_token"] = df["clean_text"].str.split().str.len().fillna(0).astype("int32")

    # I commenti rimasti senza token (solo stopword, numeri, link...) NON vengono
    # eliminati qui: alcuni utenti supervised hanno solo commenti di questo tipo e
    # perderemmo la loro etichetta. Restano con n_token = 0; ogni fase decide:
    #  - Sezione 2: l'aggregazione per autore li tiene (documento eventualmente vuoto)
    #  - Sezione 3: il clustering applichera' una soglia minima di token
    vuoti_dopo = df["n_token"] == 0
    stats["commenti_vuoti_dopo_preprocessing"] = int(vuoti_dopo.sum())
    autori_tutti = set(df["author"])
    autori_con_testo = set(df.loc[~vuoti_dopo, "author"])
    stats["autori_solo_commenti_vuoti"] = len(autori_tutti - autori_con_testo)

    tutti_i_token = df.loc[~vuoti_dopo, "clean_text"].str.split().explode()
    stats.update({
        "dataset": nome,
        "commenti_finali": len(df),
        "autori_finali": int(df["author"].nunique()),
        "token_totali": int(df["n_token"].sum()),
        "vocabolario_stem_distinti": int(tutti_i_token.nunique()),
        "token_per_commento_media": round(float(df.loc[~vuoti_dopo, "n_token"].mean()), 2),
        "token_per_commento_mediana": float(df.loc[~vuoti_dopo, "n_token"].median()),
        "secondi_elaborazione": round(time.perf_counter() - t0, 1),
    })

    esempi = df.sample(n=min(30, len(df)), random_state=SEED)[["body", "clean_text"]]
    esempi.to_csv(out / f"esempi_preprocessing_{nome}.csv", index=False, encoding="utf-8")
    df[COLONNE + ["clean_text", "n_token"]].to_csv(out / f"{nome}_preproc.csv", index=False, encoding="utf-8")
    log.info("%s: %s commenti salvati, di cui %s vuoti dopo il preprocessing (%s autori con soli commenti vuoti), "
             "vocabolario %s stem (%.0f s)",
             nome, f"{stats['commenti_finali']:,}", f"{stats['commenti_vuoti_dopo_preprocessing']:,}",
             f"{stats['autori_solo_commenti_vuoti']:,}",
             f"{stats['vocabolario_stem_distinti']:,}", stats["secondi_elaborazione"])
    return stats


def report(tab: pd.DataFrame, out: Path) -> None:
    """report_s1_2.md: passi del preprocessing, scelte motivate e conteggi (punti 1.2a, 1.2b, 1.2c)."""
    r = tab.set_index("dataset")
    sup = r.loc["supervised"]
    esempi = pd.DataFrame({"testo originale": ESEMPI_REPORT, "dopo il preprocessing": [preprocess(t) for t in ESEMPI_REPORT]})
    risultati = pd.DataFrame({
        "misura": ["commenti letti", "duplicati esatti rimossi", "righe senza testo o autore rimosse",
                   "commenti [deleted]/[removed] rimossi", "commenti dopo la pulizia", "commenti vuoti dopo il preprocessing",
                   "autori con soli commenti vuoti", "token totali", "radici distinte (vocabolario)",
                   "token per commento non vuoto: media", "token per commento non vuoto: mediana"],
        **{d: [r.at[d, c] for c in ["righe_lette", "duplicati_esatti_rimossi", "righe_senza_testo_o_autore",
                                     "commenti_deleted_removed", "commenti_finali", "commenti_vuoti_dopo_preprocessing",
                                     "autori_solo_commenti_vuoti", "token_totali", "vocabolario_stem_distinti",
                                     "token_per_commento_media", "token_per_commento_mediana"]] for d in r.index}})
    prova = f"\n> **PROVA su {N_RIGHE_TEST} righe per dataset: i numeri non sono quelli dei dati completi.**\n" if N_RIGHE_TEST else ""
    testo = f"""# ML4N Project 7 — Sezione 1.2: pulizia e standardizzazione del testo
{prova}
Script: `s1_2_preprocessing.py`, funzioni in `preprocessing.py`. Si leggono i CSV originali, si ripete la pulizia
del punto 1.1 (duplicati esatti, righe senza testo o autore), si tolgono i commenti `[deleted]` e `[removed]` (non
contengono testo dell'autore) e si applica a ogni commento la sequenza di passi delle slide [S3, p. 71].

## Passi (1.2a pulizia, 1.2b stopword, 1.2c stemming)
| Passo | Cosa fa | Perché |
|---|---|---|
| 0. rumore | decodifica le entità HTML, toglie le righe citate (`>`), gli URL e le menzioni `u/nome`; dei link markdown tiene il testo; uniforma gli apostrofi | le citazioni sono parole di un altro utente; URL e nomi utente non sono testo e creerebbero migliaia di token unici [S3, p. 18] |
| 1. document splitting | non applicato | ogni commento è già un documento breve [S3, p. 72] |
| 2–3. tokenizzazione e minuscolo | minuscolo, accenti rimossi, contrazioni con apostrofo espanse (don't → do not), poi solo sequenze di lettere | forme diverse della stessa parola finiscono sullo stesso token [S3, pp. 73–75]; numeri, punteggiatura ed emoji sono esclusi per avere un vocabolario di parole |
| 4. stopword | lista inglese di scikit-learn ({len(STOP_WORDS)} parole{', negazioni mantenute' if MANTIENI_NEGAZIONI else ', negazioni comprese'}), poi possessivo 's e token di una lettera | parole comuni con poco significato [S3, p. 76]; per la sentiment analysis (4.1a) le negazioni contano e VADER userà il testo originale |
| 5. stemming | PorterStemmer di nltk | la traccia ammette stemming o lemmatizzazione: lo stemming è il passo delle slide [S3, p. 71], basato su regole e veloce su più di un milione di commenti; il prezzo sono radici poco leggibili (peopl, realli) |

Limite: le contrazioni vengono espanse solo se scritte con l'apostrofo; "dont" o "isnt" restano token propri.

## Esempi
{md(esempi)}

Altri 30 esempi per dataset, da controllare a mano: `esempi_preprocessing_<dataset>.csv`.

## Risultati
{md(risultati)}

I commenti rimasti senza token (solo stopword, link o simboli) non vengono eliminati: {int(sup['autori_solo_commenti_vuoti'])} utenti
supervised hanno solo commenti di questo tipo, e toglierli farebbe sparire la loro etichetta; nella Sezione 2 questi utenti
hanno un vettore nullo. Un commento non vuoto ha in mediana {sup['token_per_commento_mediana']:g} token: troppo pochi per
classificare il genere da un solo commento, ed è il motivo dell'aggregazione per utente del punto 1.3a.
Tabella completa: `riepilogo_preprocessing.csv`.
"""
    (out / "report_s1_2.md").write_text(testo, encoding="utf-8")


def main() -> int:
    out = CARTELLA_RISULTATI.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(out / "esecuzione_s1_2.log", encoding="utf-8")])
    log = logging.getLogger("ML4N")
    modo = f"PROVA su {N_RIGHE_TEST} righe" if N_RIGHE_TEST else "DATASET COMPLETO"
    log.info("Sezione 1.2 — %s — risultati in %s", modo, out)

    riepilogo = [elabora("supervised", FILE_SUPERVISED, out),
                 elabora("unsupervised", FILE_UNSUPERVISED, out)]
    cols = ["dataset", "righe_lette", "duplicati_esatti_rimossi", "righe_senza_testo_o_autore",
            "commenti_deleted_removed", "commenti_finali", "commenti_vuoti_dopo_preprocessing",
            "autori_solo_commenti_vuoti",
            "autori_finali", "token_totali", "vocabolario_stem_distinti",
            "token_per_commento_media", "token_per_commento_mediana", "secondi_elaborazione"]
    tab = pd.DataFrame(riepilogo)[cols]
    tab.to_csv(out / "riepilogo_preprocessing.csv", index=False, encoding="utf-8")
    log.info("Riepilogo:\n%s", tab.T.to_string(header=False))
    if N_RIGHE_TEST:
        log.warning("PROVA su %d righe: riepilogo e report NON rappresentano i dati completi", N_RIGHE_TEST)
    report(tab, out)
    log.info("FINE. Report: %s", out / "report_s1_2.md")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logging.exception("Sezione 1.2 interrotta da un errore")
        raise
