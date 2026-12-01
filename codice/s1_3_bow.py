#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# # ML4N Project 7 — Sezione 1.3a–b e 1.4a: aggregazione per autore e Bag-of-Words
#
# Primo dei tre script di vettorizzazione (vanno eseguiti in ordine):
#
# | Script | Traccia | Contenuto |
# |---|---|---|
# | **s1_3_bow** (questo) | 1.3a, 1.3b, 1.4a | aggregazione per autore, BoW, soglie sul vocabolario |
# | s1_3_tfidf | 1.3c, 1.3d | TF-IDF (formula della slide 84) e confronto con la BoW |
# | s1_4_pca | 1.4b | PCA come nel lab_4 e PCA senza standardizzazione (effetto di scala e rappresentazione) |
#
# Fonti del corso usate qui:
# - **aggregazione**: *3_DataPreProcessing*, slide 40–41; `groupby().agg()` come nel lab_4 (punto 2.1);
# - **BoW**: *3_DataPreProcessing*, slide 80–83 (schema *simple frequency*);
# - **soglie**: *3_DataPreProcessing*, slide 47–48 (curse of dimensionality, feature irrilevanti/ridondanti);
#   ECDF e percentili (*2_DataExploration*, lab_3). La traccia (1.4a) chiede di usare la BoW per identificarle.
#
# **Input**: `risultati_sezione1/preprocessing/supervised_preproc.csv` (da `s1_2_preprocessing.py`) e `target_supervised.csv`.
# **Output** in `risultati_sezione1/vettorizzazione/`: `utenti.csv`, `bow.npz`, `vocabolario.csv`, figure, tabelle e
# `report_s1_3_bow.md` (risposte ai punti 1.3a, 1.3b, 1.4a).
#
# > **Data leakage.** Qui tutto è calcolato sui 5.000 utenti perché è analisi esplorativa (Sezione 1).
# > Nella Sezione 2 vettorizzazione e soglie andranno rifatte dentro una `Pipeline` addestrata solo sul training set
# > (*7_ModelValidationSelection*: "Never train on validation").

import time

import matplotlib
matplotlib.use("Agg")  # grafici salvati su file (terminale del cluster)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

# Percorsi, soglie (MIN_DF, MAX_DF), fasce e seme in un solo posto, condiviso con la Sezione 2
from comune import (DIR_VETTORIZZAZIONE, FASCE, FILE_COMMENTI, FILE_TARGET, LIMITI_FASCE, MAX_DF, MIN_DF, SEED,
                    md)

FILE_PREPROC = FILE_COMMENTI
OUT = DIR_VETTORIZZAZIONE
FIG, TAB = OUT / "figures", OUT / "tables"
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)
for f in (FILE_PREPROC, FILE_TARGET):
    if not f.is_file():
        raise FileNotFoundError(f"Manca {f}: esegui lo script da codice/ dopo s1_2_preprocessing.py")

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 250)


def display(*oggetti) -> None:
    """Stampa tabelle e valori a terminale (equivalente testuale del display dei script)."""
    for o in oggetti:
        print(o.to_string() if isinstance(o, (pd.DataFrame, pd.Series)) else o)
        print()



def salva_figura(nome: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG / f"{nome}.png", dpi=150, bbox_inches="tight")
    plt.close()


def salva_tabella(df: pd.DataFrame, nome: str, index: bool = False) -> None:
    df.to_csv(TAB / f"{nome}.csv", index=index, encoding="utf-8")


def descrivi_matrice(nome: str, X: sparse.spmatrix) -> dict:
    m, v = X.shape
    return {"rappresentazione": nome, "documenti": m, "parole (feature)": v,
            "celle non nulle": X.nnz, "sparsità [%]": round(100 * (1 - X.nnz / (m * v)), 4)}

# ## 1. Aggregazione dei commenti per autore (traccia 1.3a)
#
# Per la classificazione il campione è l'**utente**: uniamo tutti i suoi commenti preprocessati in un unico
# documento (*aggregation*: *"combining two or more objects into a single object… more stable data"*).
# I commenti vuoti dopo il preprocessing (`n_token = 0`) contano solo nel numero di commenti.

# keep_default_na=False: i clean_text vuoti restano stringhe vuote (non NaN)
commenti = pd.read_csv(FILE_PREPROC, keep_default_na=False, usecols=["author", "clean_text", "n_token"])
target = pd.read_csv(FILE_TARGET, keep_default_na=False)
target["gender"] = target["gender"].astype(int)
print(f"Commenti caricati: {len(commenti):,} — autori: {commenti['author'].nunique():,}")

utenti = (commenti
          .groupby("author", sort=True)
          .agg(doc=("clean_text", lambda s: " ".join(t for t in s if t)),
               n_commenti=("clean_text", "size"),
               n_token=("n_token", "sum"))
          .reset_index()
          .merge(target, on="author", how="outer", validate="one_to_one", indicator=True))
# Ogni autore con commenti deve avere un'etichetta e viceversa: un merge "inner" li scarterebbe senza avvisi
solo_commenti = int((utenti["_merge"] == "left_only").sum())
solo_target = int((utenti["_merge"] == "right_only").sum())
if solo_commenti or solo_target:
    raise ValueError(f"{solo_commenti} autori con commenti ma senza etichetta, {solo_target} etichette senza commenti: "
                     "controllare s1_1_esplorazione.py (integrity_checks.csv)")
utenti = utenti.drop(columns="_merge")
utenti["gender"] = utenti["gender"].astype(int)
del commenti

utenti["fascia_commenti"] = pd.cut(utenti["n_commenti"], bins=LIMITI_FASCE, labels=FASCE)
print(f"Utenti (documenti): {len(utenti):,} — documenti vuoti: {(utenti['n_token'] == 0).sum()}")

# Fasce di commenti per utente: serviranno al punto **2.2d**.

tab_fasce = pd.crosstab(utenti["fascia_commenti"], utenti["gender"], margins=True, margins_name="totale")
tab_fasce.columns = [{0: "maschile (0)", 1: "femminile (1)"}.get(c, c) for c in tab_fasce.columns]
salva_tabella(tab_fasce, "utenti_per_fascia_commenti", index=True)
display(tab_fasce)
desc_utenti = utenti[["n_commenti", "n_token"]].describe(percentiles=[.25, .5, .75, .9, .99]).T
salva_tabella(desc_utenti, "statistiche_per_utente", index=True)
display(desc_utenti)

# ## 2. Bag-of-Words sul vocabolario completo (traccia 1.3b)
#
# Schema *simple frequency* della slide 83: la cella $(d, t)$ è il numero di volte in cui la parola $t$ compare
# nel documento dell'utente $d$. I documenti sono già tokenizzati e in minuscolo, quindi `CountVectorizer`
# usa semplicemente `analyzer=str.split`.

t0 = time.perf_counter()
bow_completa = CountVectorizer(analyzer=str.split)
X_bow_full = bow_completa.fit_transform(utenti["doc"])
vocab_full = bow_completa.get_feature_names_out()
print(f"BoW completa: {time.perf_counter() - t0:.1f} s")

riepilogo = pd.DataFrame([descrivi_matrice("BoW (vocabolario completo)", X_bow_full)])
display(riepilogo)

# ## 3. Soglie sul vocabolario usando la BoW (traccia 1.4a)
#
# Con ~80.000 parole e 5.000 documenti lo spazio è enorme e sparso (*curse of dimensionality*, slide 47).
# Applichiamo la *feature subset selection* (slide 48) usando la **document frequency** (in quanti utenti compare
# ogni parola), calcolata dalla BoW:
# - parole usate da **pochissimi** utenti: refusi, nomi propri, gergo personale → **irrilevanti**
#   per descrivere gruppi di utenti (soglia `MIN_DF`);
# - parole usate da **quasi tutti**: non distinguono nessuno → **irrilevanti** per separare gli utenti
#   (soglia `MAX_DF`).

m = X_bow_full.shape[0]
df_t = np.asarray((X_bow_full > 0).sum(axis=0)).ravel()     # document frequency di ogni parola
occ_t = np.asarray(X_bow_full.sum(axis=0)).ravel()          # occorrenze totali di ogni parola

percentili = [50, 75, 90, 95, 99, 99.9]
tab_percentili = pd.DataFrame({"percentile": percentili, "document frequency": np.percentile(df_t, percentili)})
salva_tabella(tab_percentili, "document_frequency_percentili")
print(f"Parole presenti in 1 solo utente: {(df_t == 1).sum():,} su {len(df_t):,} ({100 * (df_t == 1).mean():.1f}%) "
      f"— ma solo il {100 * occ_t[df_t == 1].sum() / occ_t.sum():.1f}% delle occorrenze")
display(tab_percentili)

fig, ax = plt.subplots(figsize=(8, 4.5))
sns.ecdfplot(x=df_t, log_scale=True, ax=ax)
ax.set_xlabel("Document frequency (n. di utenti che usano la parola, scala log)")
ax.set_ylabel("Frazione cumulativa delle parole")
ax.set_title("ECDF della document frequency (BoW, vocabolario completo)")
salva_figura("ecdf_document_frequency")

# Effetto delle due soglie: parole tenute e quota di occorrenze conservata
# i valori scelti in comune.py sono sempre tra i candidati, cosi' il report puo' citarli
candidati_min = sorted({1, 2, 3, 5, 10, 20, 50, 100, MIN_DF})
candidati_max = sorted({1.0, 0.9, 0.7, 0.5, 0.3, MAX_DF}, reverse=True)
vocab_min = pd.DataFrame({
    "min_df (utenti)": candidati_min,
    "parole tenute": [int((df_t >= k).sum()) for k in candidati_min],
    "occorrenze conservate [%]": [round(100 * occ_t[df_t >= k].sum() / occ_t.sum(), 1) for k in candidati_min]})
vocab_max = pd.DataFrame({
    "max_df (frazione utenti)": candidati_max,
    "parole eliminate": [int((df_t > f * m).sum()) for f in candidati_max],
    "occorrenze eliminate [%]": [round(100 * occ_t[df_t > f * m].sum() / occ_t.sum(), 1) for f in candidati_max]})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(vocab_min.iloc[:, 0], vocab_min.iloc[:, 1], marker="o")
axes[0].set_xscale("log"); axes[0].set_yscale("log")
axes[0].set_xlabel("min_df (n. minimo di utenti)"); axes[0].set_ylabel("Dimensione del vocabolario")
axes[0].set_title("Parole tenute in funzione di min_df")
axes[1].plot(vocab_max.iloc[:, 0], vocab_max.iloc[:, 1], marker="o")
axes[1].invert_xaxis()
axes[1].set_xlabel("max_df (frazione massima di utenti)"); axes[1].set_ylabel("Parole eliminate")
axes[1].set_title("Parole eliminate in funzione di max_df")
salva_figura("vocabolario_vs_soglie")
salva_tabella(vocab_min, "vocabolario_vs_min_df")
salva_tabella(vocab_max, "parole_eliminate_vs_max_df")
display(vocab_min, vocab_max)

# Le parole più diffuse: candidate a essere eliminate con MAX_DF
piu_diffuse = (pd.DataFrame({"parola": vocab_full, "utenti": df_t, "quota utenti [%]": (100 * df_t / m).round(1)})
               .sort_values("utenti", ascending=False).head(30))
salva_tabella(piu_diffuse, "parole_piu_diffuse")
display(piu_diffuse)

# **Scelta delle soglie.** I valori scelti (motivati nel report con le tabelle sopra: parole tenute,
# occorrenze conservate, parole eliminate da `MAX_DF`) stanno in UN SOLO posto, `comune.py`,
# cosi' Sezione 1 e Sezione 2 usano sempre gli stessi (MIN_DF utenti, MAX_DF quota di utenti).
# Nota: qui le soglie sono guardate su tutti gli utenti (analisi esplorativa). Nella Sezione 2 vengono
# ri-stimate solo sul training dentro la Pipeline, e la grid search (s2_2c_tuning.py) prova anche altri valori.

bow = CountVectorizer(analyzer=str.split, min_df=MIN_DF, max_df=MAX_DF)
X_bow = bow.fit_transform(utenti["doc"]).tocsr()
vocab = bow.get_feature_names_out()

eliminate_rare = int((df_t < MIN_DF).sum())
eliminate_comuni = sorted(vocab_full[df_t > MAX_DF * m])
print(f"Vocabolario: {len(vocab_full):,} → {len(vocab):,} parole "
      f"({100 * len(vocab) / len(vocab_full):.1f}% del vocabolario, "
      f"{100 * X_bow.sum() / X_bow_full.sum():.1f}% delle occorrenze)")
print(f"Eliminate perché rare (< {MIN_DF} utenti): {eliminate_rare:,}")
print(f"Eliminate perché troppo comuni (> {MAX_DF:.0%} degli utenti): {len(eliminate_comuni)} → {eliminate_comuni}")
print(f"Utenti con documento vuoto dopo le soglie: {(np.asarray(X_bow.sum(axis=1)).ravel() == 0).sum()}")

riepilogo = pd.concat([riepilogo, pd.DataFrame([descrivi_matrice(f"BoW (min_df={MIN_DF}, max_df={MAX_DF})", X_bow)])],
                      ignore_index=True)
salva_tabella(riepilogo, "bow_riepilogo")
display(riepilogo)

# Attributi mantenuti: esempi per fascia di diffusione
vocab_info = pd.DataFrame({"parola": vocab,
                           "utenti": np.asarray((X_bow > 0).sum(axis=0)).ravel(),
                           "occorrenze": np.asarray(X_bow.sum(axis=0)).ravel()})
vocab_info["quota utenti [%]"] = (100 * vocab_info["utenti"] / m).round(2)
limiti_diffusione = [MIN_DF - 1] + [b for b in (20, 100, 500, 1000) if MIN_DF - 1 < b < m] + [m]
fasce_diffusione = pd.cut(vocab_info["utenti"], bins=limiti_diffusione,
                          labels=[f"{a + 1}-{b}" for a, b in zip(limiti_diffusione[:-1], limiti_diffusione[1:])])
esempi_attributi = (vocab_info.assign(fascia=fasce_diffusione)
                    .groupby("fascia", observed=True)
                    .apply(lambda g: pd.Series({"n. parole": len(g),
                                                "esempi": ", ".join(g.sample(min(12, len(g)), random_state=SEED)["parola"])}),
                           include_groups=False))
salva_tabella(esempi_attributi, "attributi_mantenuti_esempi", index=True)
with pd.option_context("display.max_colwidth", None):
    display(esempi_attributi)

# La risposta al punto 1.4a, con i numeri di questa esecuzione, e' in report_s1_3_bow.md (§5 qui sotto).

# ## 4. Salvataggio per i script successivi

utenti[["author", "gender", "n_commenti", "n_token", "fascia_commenti", "doc"]].to_csv(
    OUT / "utenti.csv", index=False, encoding="utf-8")
sparse.save_npz(OUT / "bow.npz", X_bow)
vocab_info.to_csv(OUT / "vocabolario.csv", index=False, encoding="utf-8")
pd.DataFrame([{"MIN_DF": MIN_DF, "MAX_DF": MAX_DF, "vocabolario_completo": len(vocab_full),
               "vocabolario_ridotto": len(vocab)}]).to_csv(TAB / "soglie_scelte.csv", index=False)
print(f"Salvati in {OUT}: utenti.csv, bow.npz ({X_bow.shape[0]:,} × {X_bow.shape[1]:,}), vocabolario.csv")

# ## 5. Report (risposte ai punti 1.3a, 1.3b, 1.4a)

riga_min = vocab_min.set_index("min_df (utenti)")
vuoti_dopo = int((np.asarray(X_bow.sum(axis=1)).ravel() == 0).sum())
quota_una = 100 * (df_t == 1).mean()
occ_una = 100 * occ_t[df_t == 1].sum() / occ_t.sum()
perc = dict(zip(tab_percentili["percentile"], tab_percentili["document frequency"]))
oltre = vocab_min[vocab_min["min_df (utenti)"] > MIN_DF]
testo_oltre = ", ".join(f"{r['occorrenze conservate [%]']:g}% con {r['min_df (utenti)']} utenti" for _, r in oltre.iterrows())
testo = f"""# ML4N Project 7 — Sezione 1.3a–b e 1.4a: aggregazione per utente, Bag of Words, soglie sul vocabolario

Script: `s1_3_bow.py`. Analisi esplorativa su tutti i {m:,} utenti: nella Sezione 2 vocabolario e soglie vengono
ricalcolati sui soli utenti di training, dentro una Pipeline (7_ModelValidationSelection).

## 1.3a — Aggregazione per utente
Per la classificazione il campione è l'utente, perché l'etichetta è dell'utente: tutti i suoi commenti preprocessati
sono uniti in un unico documento [S3, p. 39: l'aggregazione riduce i dati e li rende più stabili]. Un commento ha in
mediana pochi token (report 1.2), un utente ne ha {desc_utenti.at['n_token', '50%']:,.0f} in mediana.
I commenti vuoti dopo il preprocessing contano solo nel numero di commenti. Documenti: {len(utenti):,}, di cui
{(utenti['n_token'] == 0).sum()} vuoti.

Utenti per fascia di commenti (serviranno al punto 2.2d):

{md(tab_fasce, index=True)}

## 1.3b — Bag of Words
`CountVectorizer(analyzer=str.split)`: il testo è già tokenizzato e ridotto a radici, quindi il vettorizzatore deve
solo dividere sugli spazi. Peso "simple frequency": la cella (d, t) è il numero di occorrenze della parola t nel
documento d [S3, pp. 77–80]. Matrice sparsa (CSR).

{md(riepilogo)}

## 1.4a — Soglie sul vocabolario
Con il vocabolario completo ogni utente è un vettore in {len(vocab_full):,} dimensioni, quasi tutte nulle: è la
maledizione della dimensionalità [S3, p. 46]. Si eliminano le feature irrilevanti [S3, p. 47] usando la document
frequency (in quanti utenti compare una parola), calcolata dalla BoW.

**Distribuzione.** La coda è lunghissima: il {quota_una:.0f}% delle parole compare in un solo utente ma vale solo
l'{occ_una:.1f}% delle occorrenze; mediana {perc[50]:g} utente, 90° percentile {perc[90]:g}, 99° percentile {perc[99]:g}
(`figures/ecdf_document_frequency.png`, `tables/document_frequency_percentili.csv`).

{md(vocab_min)}

{md(vocab_max)}

Grafico: `figures/vocabolario_vs_soglie.png`.

**Scelta: min_df = {MIN_DF} utenti.** Fino a {MIN_DF} utenti il vocabolario scende a {riga_min.at[MIN_DF, 'parole tenute']:,} parole
({100 * (1 - riga_min.at[MIN_DF, 'parole tenute'] / len(vocab_full)):.0f}% in meno) mentre le occorrenze conservate sono ancora il
{riga_min.at[MIN_DF, 'occorrenze conservate [%]']:g}%; oltre, si perde testo più in fretta ({testo_oltre}). Le parole tolte sono
refusi, nomi propri, gergo di singole persone: una parola usata da meno di {MIN_DF} utenti su {m:,} descrive un
individuo più che un gruppo. È un'ipotesi: la grid search del 2.2c prova anche altri valori di min_df in cross-validation.

**Scelta: max_df = {MAX_DF}.** Elimina {len(eliminate_comuni)} parole ({', '.join(eliminate_comuni)}), presenti in più del
{MAX_DF:.0%} degli utenti, che non distinguono nessuno. Soglie più basse toglierebbero molto più testo (tabella sopra),
comprese parole con un significato; anche max_df è riprovato nella grid search del 2.2c.

**Risultato.** {len(vocab):,} parole ({100 * len(vocab) / len(vocab_full):.1f}% del vocabolario) che conservano il
{100 * X_bow.sum() / X_bow_full.sum():.1f}% delle occorrenze; sparsità da {riepilogo.iloc[0]['sparsità [%]']:.2f}% a
{riepilogo.iloc[1]['sparsità [%]']:.2f}%. Utenti con documento vuoto dopo le soglie: {vuoti_dopo}. Le stesse soglie valgono
per BoW e TF-IDF, che condividono il vocabolario. Esempi di parole tenute per fascia di diffusione:
`tables/attributi_mantenuti_esempi.csv`.

**Dichiarazione.** Le soglie sono state guardate su tutti gli utenti, compresi quelli che nella Sezione 2 diventano il
test: è una piccola fuga di informazione nella scelta dei valori di partenza, non nel modello (che ricalcola
vocabolario e idf sul solo training). L'effetto è limitato perché il 2.2c ri-sceglie min_df e max_df in
cross-validation sul solo training [S7, p. 34].
"""
(OUT / "report_s1_3_bow.md").write_text(testo, encoding="utf-8")
print(f"Report: {OUT / 'report_s1_3_bow.md'}")
