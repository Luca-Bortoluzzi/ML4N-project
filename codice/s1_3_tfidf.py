#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# # ML4N Project 7 — Sezione 1.3c–d: TF-IDF e confronto con la BoW
#
# Secondo dei tre script di vettorizzazione (eseguire prima **s1_3_bow**).
#
# | Script | Traccia | Contenuto |
# |---|---|---|
# | s1_3_bow | 1.3a, 1.3b, 1.4a | aggregazione per autore, BoW, soglie sul vocabolario |
# | **s1_3_tfidf** (questo) | 1.3c, 1.3d | TF-IDF (formula della slide 84) e confronto con la BoW |
# | s1_4_pca | 1.4b | PCA come nel lab_4 e PCA senza standardizzazione (effetto di scala e rappresentazione) |
#
# **Fonte**: *3_DataPreProcessing*, slide 83–84. La TF-IDF si calcola con **esattamente la formula della slide**:
#
# $$\text{tf-idf}(t, d) = \text{freq}(t, d)\cdot \log\frac{m}{\text{freq}(t, D)}$$
#
# con $m$ = numero di documenti (utenti) e $\text{freq}(t, D)$ = numero di documenti che contengono $t$.
# `TfidfVectorizer` di sklearn usa una variante diversa (idf + 1, smoothing, normalizzazione L2 delle righe),
# quindi la TF-IDF si ottiene dalla BoW del script precedente, sullo stesso vocabolario ridotto, con la classe
# `TfidfSlide` di `comune.py`: la stessa usata nella Sezione 2, cosi' la formula esiste in un solo punto.
#
# **Input**: `bow.npz`, `vocabolario.csv`, `utenti.csv` (da s1_3_bow.py).
# **Output**: `tfidf.npz`, `vocabolario_idf.csv`, tabelle e `report_s1_3_tfidf.md` (punti 1.3c, 1.3d).

import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse

from comune import DIR_VETTORIZZAZIONE, TfidfSlide, md

OUT = DIR_VETTORIZZAZIONE
TAB = OUT / "tables"
for f in (OUT / "bow.npz", OUT / "vocabolario.csv", OUT / "utenti.csv"):
    if not f.is_file():
        raise FileNotFoundError(f"Manca {f}: esegui prima s1_3_bow.py")

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 250)


def display(*oggetti) -> None:
    """Stampa tabelle e valori a terminale (equivalente testuale del display dei script)."""
    for o in oggetti:
        print(o.to_string() if isinstance(o, (pd.DataFrame, pd.Series)) else o)
        print()



def salva_tabella(df: pd.DataFrame, nome: str, index: bool = False) -> None:
    df.to_csv(TAB / f"{nome}.csv", index=index, encoding="utf-8")


X_bow = sparse.load_npz(OUT / "bow.npz").tocsr()
vocab_info = pd.read_csv(OUT / "vocabolario.csv", keep_default_na=False)
vocab = vocab_info["parola"].to_numpy()
utenti = pd.read_csv(OUT / "utenti.csv", keep_default_na=False, usecols=["author", "gender", "n_commenti", "n_token"])
assert X_bow.shape == (len(utenti), len(vocab))
print(f"BoW caricata: {X_bow.shape[0]:,} utenti × {X_bow.shape[1]:,} parole")

# ## 1. Calcolo della TF-IDF (traccia 1.3c)

tfidf = TfidfSlide().fit(X_bow)            # freq(t,d) * log(m / freq(t,D)), slide 84
X_tfidf, idf = tfidf.transform(X_bow), tfidf.idf_
vocab_info["idf"] = idf

print(f"TF-IDF: {X_tfidf.shape[0]:,} × {X_tfidf.shape[1]:,}, celle non nulle {X_tfidf.nnz:,} (BoW: {X_bow.nnz:,})")
print(f"idf: min {idf.min():.2f} (parola più diffusa), max {idf.max():.2f} (parola più rara)")
display(vocab_info.sort_values("idf").iloc[np.r_[0:5, -5:0]][["parola", "utenti", "idf"]])

# ## 2. Differenze tra BoW e TF-IDF (traccia 1.3d)
#
# La slide 83 avverte che le parole più frequenti *"are not always representative"*; la TF-IDF (slide 84) premia
# i termini frequenti in un documento ma rari nella collezione. Lo verifichiamo in tre modi.
#
# ### 2.1 Parole più pesanti per alcuni utenti di esempio

def top_parole(X: sparse.csr_matrix, riga: int, k: int = 10) -> str:
    r = X.getrow(riga)
    ordine = np.argsort(-r.data)[:k]
    return ", ".join(f"{vocab[r.indices[i]]} ({r.data[i]:.1f})" for i in ordine)


def utente_vicino(mask: pd.Series, valore: float) -> int:
    return int((utenti.loc[mask, "n_commenti"] - valore).abs().idxmin())


mediana = utenti["n_commenti"].median()
esempi_idx = {
    "maschile, n. commenti mediano": utente_vicino(utenti["gender"] == 0, mediana),
    "femminile, n. commenti mediano": utente_vicino(utenti["gender"] == 1, mediana),
    "utente molto attivo (p99)": utente_vicino(utenti["n_commenti"] > 0, utenti["n_commenti"].quantile(.99)),
}
confronto_utenti = pd.DataFrame([
    {"utente": d, "commenti": utenti.loc[i, "n_commenti"],
     "top-10 BoW (conteggio)": top_parole(X_bow, i), "top-10 TF-IDF (peso)": top_parole(X_tfidf, i)}
    for d, i in esempi_idx.items()])
salva_tabella(confronto_utenti, "bow_vs_tfidf_utenti_esempio")
with pd.option_context("display.max_colwidth", None):
    display(confronto_utenti)

# ### 2.2 Parole più pesanti sull'intera collezione

k = 20
tot_bow = np.asarray(X_bow.sum(axis=0)).ravel()
tot_tfidf = np.asarray(X_tfidf.sum(axis=0)).ravel()
top_globali = pd.DataFrame({"top BoW (somma conteggi)": vocab[np.argsort(-tot_bow)[:k]],
                            "top TF-IDF (somma pesi)": vocab[np.argsort(-tot_tfidf)[:k]]})
salva_tabella(top_globali, "bow_vs_tfidf_top_globali")
rho = pd.Series(tot_bow).corr(pd.Series(idf), method="spearman")
print(f"Correlazione di Spearman tra frequenza totale e idf delle parole: {rho:.2f} "
      "(negativa: più una parola è usata, meno pesa nella TF-IDF)")
display(top_globali)

# ### 2.3 Effetto della lunghezza dei documenti
# Con la formula della slide nessuna delle due rappresentazioni normalizza le righe: un utente che scrive molto
# ha un vettore "più grande" in entrambe.

massa = pd.DataFrame({
    "n_token": utenti["n_token"],
    "somma riga BoW": np.asarray(X_bow.sum(axis=1)).ravel(),
    "norma L2 riga TF-IDF": np.sqrt(np.asarray(X_tfidf.multiply(X_tfidf).sum(axis=1)).ravel()),
})
print("Correlazione di Spearman con il numero di token dell'utente:")
corr_massa = massa.corr(method="spearman")["n_token"].drop("n_token").round(3)
display(corr_massa)

# ## 3. Salvataggio e report (risposta 1.3d)
# vocabolario.csv resta quello di s1_3_bow.py; l'idf va in un file a parte, cosi' rieseguire questo script
# non riscrive l'output di un altro.

sparse.save_npz(OUT / "tfidf.npz", X_tfidf)
vocab_info.to_csv(OUT / "vocabolario_idf.csv", index=False, encoding="utf-8")

i_min, i_max = int(np.argmin(idf)), int(np.argmax(idf))
m = X_bow.shape[0]
testo = f"""# ML4N Project 7 — Sezione 1.3c–d: TF-IDF e confronto con la BoW

Script: `s1_3_tfidf.py`. Analisi esplorativa su tutti i {m:,} utenti (nella Sezione 2 l'idf si calcola sul solo training).

## 1.3c — TF-IDF
Formula delle slide [S3, p. 81; 3_DataPreProcessing, slide 84]: tf-idf(t, d) = freq(t, d) · log(m / freq(t, D)), con
m = numero di documenti (utenti) e freq(t, D) = numero di documenti che contengono t. Si ottiene dalla BoW di
`s1_3_bow.py` moltiplicando ogni colonna per il suo idf (classe `TfidfSlide` di `comune.py`, la stessa della Sezione 2).
`TfidfVectorizer` di scikit-learn non è usato perché usa un idf diverso (ln((1+m)/(1+df)) + 1) e normalizza le righe.

L'idf va da {idf[i_min]:.2f} (`{vocab[i_min]}`, la parola più diffusa rimasta, usata da {vocab_info['utenti'].iloc[i_min]:,} utenti)
a {idf[i_max]:.2f} (parole presenti in {vocab_info['utenti'].iloc[i_max]:,} utenti). Una parola presente in tutti i documenti
avrebbe idf = log 1 = 0.

## 1.3d — Differenze tra BoW e TF-IDF
La BoW descrive un utente con le parole che usa di più; la TF-IDF con le parole che lo distinguono dagli altri.
La correlazione di Spearman tra la frequenza totale di una parola e il suo idf è {rho:.2f}: più una parola è usata,
meno pesa nella TF-IDF.

**Utenti di esempio** (prime 10 parole per peso):

{md(confronto_utenti)}

Nella BoW in testa ci sono parole generiche; nella TF-IDF emergono argomenti e nomi propri specifici dell'utente
(la slide avverte che le parole più frequenti "are not always representative" [S3, p. 80]).

**Sull'intera collezione** le differenze sono minori:
- **stessa sparsità**: le celle non nulle sono le stesse ({X_bow.nnz:,} BoW, {X_tfidf.nnz:,} TF-IDF); cambia il peso, non quali
  parole sono presenti;
- **classifica globale simile**: sommando su tutti gli utenti, la somma è dominata dalle parole frequenti e dagli utenti
  che scrivono molto (`tables/bow_vs_tfidf_top_globali.csv`):

{md(top_globali.head(10))}

- **nessuna normalizzazione per utente**: entrambe crescono con la quantità di testo. Spearman con il numero di token
  dell'utente: {corr_massa['somma riga BoW']:.3f} per la somma della riga BoW, {corr_massa['norma L2 riga TF-IDF']:.3f} per la norma
  della riga TF-IDF. Chi scrive molto ha vettori molto più grandi: l'effetto si vede nella PCA (1.4b) e nei modelli
  basati sulle distanze (kNN, 2.2).
"""
(OUT / "report_s1_3_tfidf.md").write_text(testo, encoding="utf-8")
print(f"Salvati in {OUT}: tfidf.npz, vocabolario_idf.csv, report_s1_3_tfidf.md")
