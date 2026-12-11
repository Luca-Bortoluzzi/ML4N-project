#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# # ML4N Project 7 — Sezione 1.4b: PCA (procedura del lab_4)
#
# Terzo dei tre script di vettorizzazione (eseguire prima **s1_3_bow** e **s1_3_tfidf**).
#
# | Script | Traccia | Contenuto |
# |---|---|---|
# | s1_3_bow | 1.3a, 1.3b, 1.4a | aggregazione per autore, BoW, soglie sul vocabolario |
# | s1_3_tfidf | 1.3c, 1.3d | TF-IDF (formula della slide 84) e confronto con la BoW |
# | **s1_4_pca** (questo) | 1.4b | PCA come nel lab_4, effetto di standardizzazione e rappresentazione |
#
# Fonti: *4_DimensionalityReduction* (criteri per il numero di componenti, dipendenza dalla scala) e
# dimostrazione della PCA (le componenti sono gli autovettori della matrice di covarianza, la varianza lungo
# ciascuna è il suo autovalore); **lab_4**, punti 2.1–2.5, replicati uno per uno:
#
# | lab_4 | qui |
# |---|---|
# | 2.1 `StandardScaler` | §1 |
# | 2.3 PCA, varianza cumulativa, scelta delle componenti | §2 |
# | 2.3 loading score | §3 |
# | 2.4 correlazione dopo la PCA | §4 |
# | 2.5 PCA senza standardizzazione | §6 (un fattore alla volta: prima la scala, poi la rappresentazione) |
#
# **Input**: `tfidf.npz`, `bow.npz`, `vocabolario.csv`, `utenti.csv`.
# **Output**: figure, tabelle e `report_s1_4_pca.md` (risposte al punto 1.4b).

import time

import matplotlib
matplotlib.use("Agg")  # grafici salvati su file (terminale del cluster)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from comune import DIR_VETTORIZZAZIONE, SEED_PCA, md

OUT = DIR_VETTORIZZAZIONE
FIG, TAB = OUT / "figures", OUT / "tables"
for f in (OUT / "tfidf.npz", OUT / "bow.npz", OUT / "vocabolario.csv", OUT / "utenti.csv"):
    if not f.is_file():
        raise FileNotFoundError(f"Manca {f}: esegui prima s1_3_bow.py e s1_3_tfidf.py")

RANDOM_STATE_PCA = SEED_PCA      # stesso valore del lab_4 (comune.py)
sns.set_theme(style="whitegrid")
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


X_tfidf = sparse.load_npz(OUT / "tfidf.npz").tocsr()
X_bow = sparse.load_npz(OUT / "bow.npz").tocsr()
vocab = pd.read_csv(OUT / "vocabolario.csv", keep_default_na=False)["parola"].to_numpy()
utenti = pd.read_csv(OUT / "utenti.csv", keep_default_na=False, usecols=["author", "gender", "n_commenti", "n_token"])
if X_tfidf.shape != X_bow.shape or X_tfidf.shape != (len(utenti), len(vocab)):
    raise ValueError(f"Forme incoerenti (TF-IDF {X_tfidf.shape}, BoW {X_bow.shape}, {len(utenti)} utenti, "
                     f"{len(vocab)} parole): rieseguire s1_3_bow.py e s1_3_tfidf.py")
print(f"TF-IDF: {X_tfidf.shape[0]:,} utenti × {X_tfidf.shape[1]:,} parole")

# ## 1. Standardizzazione (lab_4, 2.1)
# Le slide: *"PCA should be applied on data with approximately the same scale"*. Ogni parola (colonna) viene
# portata a media 0 e varianza 1 con `StandardScaler`.
#
# La PCA deve **centrare** i dati: una matrice sparsa diventa **densa**. È il problema citato dalla traccia:
# qui la matrice densa (5.000 × |vocabolario|) entra nella RAM del cluster; con matrici molto più grandi
# (centinaia di migliaia di commenti) la densificazione diventerebbe il limite.

# float32 dimezza la memoria rispetto a float64 senza perdita di precisione rilevante per la PCA
X_dense = X_tfidf.astype(np.float32).toarray()   # float32 prima di densificare: meta' memoria
mb_sparsa = (X_tfidf.data.nbytes + X_tfidf.indices.nbytes + X_tfidf.indptr.nbytes) / 1e6
gb_densa = X_dense.nbytes / 1e9
print(f"Matrice densa: {gb_densa:.2f} GB (sparsa: {mb_sparsa:.0f} MB)")
X_std = StandardScaler().fit_transform(X_dense)
del X_dense

# ## 2. Varianza spiegata e numero di componenti (lab_4, 2.3)
# Criteri delle slide:
# - **gomito** dello scree plot;
# - **soglia** sulla varianza cumulativa (le slide citano il 66%);
# - **Kaiser**: componenti con autovalore > 1 (su dati standardizzati ogni feature ha varianza 1, quindi si
#   tengono le componenti che spiegano più varianza di una singola parola).

# Calcolo pesante (decomposizione completa di una matrice 5.000 × |vocabolario|): sul cluster qualche minuto.
t0 = time.perf_counter()
pca = PCA(random_state=RANDOM_STATE_PCA)
pca.fit(X_std)
secondi_pca = time.perf_counter() - t0
print(f"PCA: {secondi_pca:.1f} s — componenti calcolate: {pca.n_components_:,}")

perc_cumul_exp_var = np.cumsum(pca.explained_variance_ratio_) * 100
SOGLIA_VARIANZA = 66
n_soglia = int(np.searchsorted(perc_cumul_exp_var, SOGLIA_VARIANZA) + 1)
n_kaiser = int((pca.explained_variance_ > 1).sum())
criteri = pd.DataFrame({
    "criterio": [f"varianza cumulativa ≥ {SOGLIA_VARIANZA}%", "Kaiser (autovalore > 1)",
                 "varianza della PC1", "varianza delle prime 10 PC", "varianza delle prime 100 PC"],
    "valore": [f"{n_soglia} componenti",
               f"{n_kaiser} componenti ({perc_cumul_exp_var[n_kaiser - 1]:.1f}% della varianza)",
               f"{perc_cumul_exp_var[0]:.2f}%", f"{perc_cumul_exp_var[9]:.2f}%", f"{perc_cumul_exp_var[99]:.2f}%"]})
salva_tabella(criteri, "pca_criteri_scelta_componenti")
display(criteri)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(np.arange(1, len(perc_cumul_exp_var) + 1), perc_cumul_exp_var)
axes[0].axhline(SOGLIA_VARIANZA, color="tab:red", ls="--", lw=1, label=f"{SOGLIA_VARIANZA}%")
axes[0].axvline(n_soglia, color="tab:red", ls=":", lw=1, label=f"{n_soglia} PC (soglia)")
axes[0].axvline(n_kaiser, color="tab:green", ls=":", lw=1, label=f"{n_kaiser} PC (Kaiser)")
axes[0].set_xlabel("# Principal Components (PCs)"); axes[0].set_ylabel("Cumulative explained variance [%]")
axes[0].set_title(rf"{n_soglia} PCs explain {perc_cumul_exp_var[n_soglia - 1]:.2f}% of $\sigma^2$")
axes[0].legend()
n_scree = 100
axes[1].plot(np.arange(1, n_scree + 1), pca.explained_variance_[:n_scree], marker=".")
axes[1].axhline(1, color="tab:green", ls="--", lw=1, label="autovalore = 1 (Kaiser)")
axes[1].set_yscale("log")
axes[1].set_xlabel("# Principal Component"); axes[1].set_ylabel("Autovalore (scala log)")
axes[1].set_title(f"Scree plot — prime {n_scree} componenti (gomito)"); axes[1].legend()
salva_figura("pca_varianza_cumulativa_scree")

# **Numero di componenti scelto.** Modifica `N_COMPONENTI` dopo aver guardato gomito, soglia e Kaiser.

N_COMPONENTI = n_soglia
X_pca = pca.transform(X_std)[:, :N_COMPONENTI]
print(f"Componenti scelte: {N_COMPONENTI} ({perc_cumul_exp_var[N_COMPONENTI - 1]:.1f}% della varianza) "
      f"al posto di {X_std.shape[1]:,} parole")

# Verifica del §6.2 fatta qui, per blocchi di colonne, cosi' X_std si puo' liberare subito e non servono due
# matrici dense standardizzate in memoria: BoW standardizzata e TF-IDF standardizzata coincidono?
diff_std = 0.0
for inizio in range(0, X_bow.shape[1], 1000):
    blocco = StandardScaler().fit_transform(X_bow[:, inizio:inizio + 1000].astype(np.float32).toarray())
    diff_std = max(diff_std, float(np.abs(blocco - X_std[:, inizio:inizio + 1000]).max()))
del X_std, blocco

# Gomito dello scree plot (euristica): primo k da cui tutti i rapporti tra autovalori successivi, fino alla
# 20a componente, restano sotto 1,3 (la curva diventa piatta)
rapporti = pca.explained_variance_[:20] / pca.explained_variance_[1:21]
n_gomito = int(next((k for k in range(1, 20) if (rapporti[k - 1:] < 1.3).all()), 20))
autovalore_medio = pca.explained_variance_.sum() / (pca.explained_variance_ > 1e-10).sum()

# ## 3. Loading score e interpretazione fisica delle componenti (lab_4, 2.3)
# `loadings = pca.components_.T * np.sqrt(pca.explained_variance_)`: per dati standardizzati è la correlazione tra
# ogni parola e la componente. Le parole con loading più alto (positivo) e più basso (negativo) indicano
# **che cosa misura** la componente.
#
# Le prime componenti di una PCA ricalcolata con `n_components=N_COMPONENTI` coincidono con quelle della PCA
# completa, quindi i loading si leggono direttamente da `pca`.

N_PC_LOADING = 10
loadings = pd.DataFrame(pca.components_[:N_PC_LOADING].T * np.sqrt(pca.explained_variance_[:N_PC_LOADING]),
                        columns=[f"PC{i}" for i in range(1, N_PC_LOADING + 1)], index=vocab)
k = 12
tab_loading = pd.DataFrame([{
    "componente": pc,
    "varianza [%]": round(100 * pca.explained_variance_ratio_[i], 2),
    # "più alti" / "più bassi" e non "positivi" / "negativi": se una componente ha tutti i loading dello stesso
    # segno (la PC1, 100% positivi), i "più bassi" sono vicini a 0, non negativi
    "loading più alti": ", ".join(f"{w} ({v:.2f})" for w, v in loadings[pc].nlargest(k).items()),
    "loading più bassi": ", ".join(f"{w} ({v:.2f})" for w, v in loadings[pc].nsmallest(k).items()),
} for i, pc in enumerate(loadings.columns)])
salva_tabella(tab_loading, "pca_loading_top_parole")
with pd.option_context("display.max_colwidth", None):
    display(tab_loading)

# Grafico a barre orizzontali come nel lab_4 per PC1 e PC2
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, pc in zip(axes, ["PC1", "PC2"]):
    sel = loadings[pc].reindex(loadings[pc].abs().sort_values(ascending=False).index[:20]).sort_values()
    sel.plot.barh(ax=ax, color=np.where(sel > 0, "tab:blue", "tab:orange"))
    ax.set_xlabel("Loading"); ax.set_ylabel("Parola (stem)")
    ax.set_title(f"{pc} — 20 parole con |loading| maggiore")
salva_figura("pca_loading_pc1_pc2")

# Due verifiche numeriche aiutano l'interpretazione:
# - **quanto ogni componente dipende dalla quantità di testo dell'utente** (correlazione di Spearman con il numero
#   di token): se è alta, la componente misura "quanto scrive" l'utente più che "di cosa scrive";
# - **quanto ogni componente è legata al genere** (correlazione di Pearson con l'etichetta 0/1): anticipa quali
#   direzioni saranno utili nella classificazione.

# Quota della varianza di ogni componente dovuta ai 5 utenti con il punteggio piu' estremo: se e' alta, la
# componente descrive pochi utenti (outlier [S2, p. 41; S3, p. 19]) piu' che un tema della popolazione.
def quota_top5(v: np.ndarray) -> float:
    q = v ** 2
    return float(np.sort(q)[-5:].sum() / q.sum())


legame = pd.DataFrame({
    "componente": [f"PC{i}" for i in range(1, N_PC_LOADING + 1)],
    "varianza [%]": [round(100 * pca.explained_variance_ratio_[i], 2) for i in range(N_PC_LOADING)],
    "Spearman con n_token": [pd.Series(X_pca[:, i]).corr(utenti["n_token"], method="spearman") for i in range(N_PC_LOADING)],
    "Pearson con gender": [np.corrcoef(X_pca[:, i], utenti["gender"])[0, 1] for i in range(N_PC_LOADING)],
    "loading > 0 [%]": [round(100 * (loadings[pc] > 0).mean(), 1) for pc in loadings.columns],
    "quota varianza dai 5 utenti estremi": [quota_top5(X_pca[:, i]) for i in range(N_PC_LOADING)],
}).round(3)
salva_tabella(legame, "pca_componenti_vs_lunghezza_e_genere")
display(legame)

# ## 4. Correlazione dopo la PCA (lab_4, 2.4)
# Le componenti principali sono **scorrelate** per costruzione (autovettori ortogonali della matrice di covarianza).

corr_pc = pd.DataFrame(X_pca[:, :10], columns=[f"PC{i}" for i in range(1, 11)]).corr().abs()
plt.figure(figsize=(7, 5.5))
sns.heatmap(corr_pc, cmap="Blues", annot=True, fmt=".2f", vmin=0, vmax=1, cbar_kws={"label": "Correlation"})
plt.title("Correlazione (|Pearson|) tra le prime 10 componenti")
salva_figura("pca_correlazione_componenti")

# ## 5. Visualizzazione su PC1–PC2
# Come l'esempio Iris delle slide (*2_DataExploration*, "Visualization: PCA"): ogni punto è un utente.

def limiti(v: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(v, [0.5, 99.5])
    margine = 0.05 * (hi - lo)
    return lo - margine, hi + margine


pc_df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1],
                      "genere": utenti["gender"].map({0: "maschile (0)", 1: "femminile (1)"})})
plt.figure(figsize=(8, 6))
sns.scatterplot(data=pc_df, x="PC1", y="PC2", hue="genere", s=10, alpha=0.5, linewidth=0)
plt.xlim(limiti(pc_df["PC1"])); plt.ylim(limiti(pc_df["PC2"]))
plt.title("Utenti proiettati su PC1 e PC2 (assi limitati al 0,5–99,5° percentile)")
salva_figura("pca_scatter_pc1_pc2_genere")

# ## 6. Effetto della standardizzazione e della rappresentazione (lab_4, 2.5)
# Per attribuire una differenza a una sola causa si cambia **un fattore alla volta**:
# - §6.1 **sola standardizzazione**: stessa TF-IDF, PCA con e senza `StandardScaler` (come nel lab_4, 2.5,
#   dove si ripete la PCA sulle stesse feature non standardizzate);
# - §6.2 **sola rappresentazione**: BoW e TF-IDF, entrambe **non** standardizzate.
#
# ### 6.1 Stessa TF-IDF, senza standardizzazione
# La PCA lavora sulla covarianza: senza standardizzazione le parole con varianza maggiore dominano le prime
# componenti (il fenomeno "anomalo" del lab_4).


def pca_varianza(X_dense: np.ndarray) -> PCA:
    # copy=False: la matrice non serve piu' dopo il fit, la PCA la centra sul posto senza crearne una copia
    return PCA(random_state=RANDOM_STATE_PCA, copy=False).fit(X_dense)


def n_per_soglia(cum: np.ndarray) -> int:
    return int(np.searchsorted(cum, SOGLIA_VARIANZA) + 1)


t0 = time.perf_counter()
X_tfidf_dense = X_tfidf.astype(np.float32).toarray()
varianza_colonne_tfidf = pd.Series(X_tfidf_dense.var(axis=0), index=vocab)
pca_tfidf_raw = pca_varianza(X_tfidf_dense)
del X_tfidf_dense
print(f"PCA sulla TF-IDF non standardizzata: {time.perf_counter() - t0:.1f} s")

cum_tfidf_raw = np.cumsum(pca_tfidf_raw.explained_variance_ratio_) * 100
n_soglia_tfidf_raw = n_per_soglia(cum_tfidf_raw)
loading_tfidf_raw_pc1 = pd.Series(pca_tfidf_raw.components_[0] * np.sqrt(pca_tfidf_raw.explained_variance_[0]), index=vocab)
rho_var = loading_tfidf_raw_pc1.abs().corr(varianza_colonne_tfidf, method="spearman")
quota_top10 = 100 * varianza_colonne_tfidf.nlargest(10).sum() / varianza_colonne_tfidf.sum()
print(f"TF-IDF standardizzata: {n_soglia} componenti per il {SOGLIA_VARIANZA}%, PC1 = {perc_cumul_exp_var[0]:.2f}%")
print(f"TF-IDF NON standardizzata: {n_soglia_tfidf_raw} componenti per il {SOGLIA_VARIANZA}%, PC1 = {cum_tfidf_raw[0]:.2f}%")
print(f"Le 10 parole con varianza maggiore portano il {quota_top10:.1f}% della varianza totale della TF-IDF")
print(f"Spearman tra |loading PC1| (non standardizzata) e varianza della parola: {rho_var:.2f}")
display(varianza_colonne_tfidf.nlargest(15).round(2).rename("varianza TF-IDF").to_frame())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(np.arange(1, len(perc_cumul_exp_var) + 1), perc_cumul_exp_var, label="TF-IDF standardizzata")
axes[0].plot(np.arange(1, len(cum_tfidf_raw) + 1), cum_tfidf_raw, label="TF-IDF non standardizzata")
axes[0].axhline(SOGLIA_VARIANZA, color="tab:red", ls="--", lw=1)
axes[0].set_xscale("log")
axes[0].set_xlabel("# Principal Components (scala log)"); axes[0].set_ylabel("Cumulative explained variance [%]")
axes[0].set_title("Stessa TF-IDF: effetto della sola standardizzazione"); axes[0].legend()
sel = loading_tfidf_raw_pc1.reindex(loading_tfidf_raw_pc1.abs().sort_values(ascending=False).index[:20]).sort_values()
sel.plot.barh(ax=axes[1])
axes[1].set_xscale("symlog")
axes[1].set_xlabel("Loading PC1 (scala symlog)")
axes[1].set_title("PC1 della TF-IDF non standardizzata — 20 parole con |loading| maggiore")
salva_figura("pca_effetto_standardizzazione")

# ### 6.2 BoW e TF-IDF, entrambe non standardizzate
# Ora la scala è la stessa condizione (nessuna standardizzazione) e cambia solo la rappresentazione.
#
# **Nota importante.** Con la formula della slide la TF-IDF è la BoW con ogni colonna moltiplicata per una
# costante (l'idf della parola). `StandardScaler` divide ogni colonna per la sua deviazione standard e quindi
# **annulla quella costante**: BoW standardizzata e TF-IDF standardizzata sono la stessa matrice, e danno la
# stessa PCA. La differenza tra le due rappresentazioni si vede solo senza standardizzazione (qui sotto).

t0 = time.perf_counter()
X_bow_dense = X_bow.astype(np.float32).toarray()
print(f"Differenza massima tra BoW standardizzata e TF-IDF standardizzata: {diff_std:.2e} "
      "(≈ 0: sono la stessa matrice; calcolata per blocchi dopo il §2)")
pca_bow_raw = pca_varianza(X_bow_dense)
del X_bow_dense
print(f"PCA sulla BoW non standardizzata: {time.perf_counter() - t0:.1f} s")

cum_bow_raw = np.cumsum(pca_bow_raw.explained_variance_ratio_) * 100
n_soglia_bow_raw = n_per_soglia(cum_bow_raw)
loading_bow_raw_pc1 = pd.Series(pca_bow_raw.components_[0] * np.sqrt(pca_bow_raw.explained_variance_[0]), index=vocab)
frequenza_totale = pd.Series(np.asarray(X_bow.sum(axis=0)).ravel(), index=vocab)
rho_freq = loading_bow_raw_pc1.abs().corr(frequenza_totale, method="spearman")

confronto_pca = pd.DataFrame({
    "matrice": ["TF-IDF standardizzata (= BoW standardizzata)", "TF-IDF non standardizzata", "BoW non standardizzata"],
    f"componenti per il {SOGLIA_VARIANZA}%": [n_soglia, n_soglia_tfidf_raw, n_soglia_bow_raw],
    "varianza PC1 [%]": [round(perc_cumul_exp_var[0], 2), round(cum_tfidf_raw[0], 2), round(cum_bow_raw[0], 2)],
    "parole con |loading PC1| maggiore": [
        ", ".join(loadings["PC1"].abs().nlargest(8).index),
        ", ".join(loading_tfidf_raw_pc1.abs().nlargest(8).index),
        ", ".join(loading_bow_raw_pc1.abs().nlargest(8).index)],
})
salva_tabella(confronto_pca, "pca_confronto_scala_rappresentazione")
print(f"Spearman tra |loading PC1| (BoW non standardizzata) e frequenza totale della parola: {rho_freq:.2f}")
display(confronto_pca)

plt.figure(figsize=(8, 4.8))
plt.plot(np.arange(1, len(cum_tfidf_raw) + 1), cum_tfidf_raw, label="TF-IDF non standardizzata")
plt.plot(np.arange(1, len(cum_bow_raw) + 1), cum_bow_raw, label="BoW non standardizzata")
plt.plot(np.arange(1, len(perc_cumul_exp_var) + 1), perc_cumul_exp_var, ls="--", label="standardizzata (BoW = TF-IDF)")
plt.axhline(SOGLIA_VARIANZA, color="tab:red", ls="--", lw=1)
plt.xscale("log")
plt.xlabel("# Principal Components (scala log)"); plt.ylabel("Cumulative explained variance [%]")
plt.title("Effetto della rappresentazione (a parità di scala)"); plt.legend()
salva_figura("pca_effetto_rappresentazione")

# ## 7. Report (risposte al punto 1.4b)

pd.DataFrame([{"N_COMPONENTI": N_COMPONENTI, "varianza_spiegata_%": round(perc_cumul_exp_var[N_COMPONENTI - 1], 2),
               "n_kaiser": n_kaiser, "n_soglia_66": n_soglia,
               "n_soglia_66_tfidf_non_std": n_soglia_tfidf_raw, "n_soglia_66_bow_non_std": n_soglia_bow_raw}]
             ).to_csv(TAB / "pca_scelte.csv", index=False)
print(f"Figure in {FIG}, tabelle in {TAB}")

n_utenti, n_parole = X_tfidf.shape
pc_gen = legame.loc[legame["Pearson con gender"].abs().idxmax()]
tab_criteri = pd.DataFrame({
    "criterio": ["gomito dello scree plot (euristica: rapporti tra autovalori < 1,3)",
                 f"soglia sulla varianza cumulativa ({SOGLIA_VARIANZA}%)", "Kaiser (autovalore > 1)"],
    "componenti": [n_gomito, n_soglia, n_kaiser],
    "varianza spiegata [%]": [round(perc_cumul_exp_var[n_gomito - 1], 1), round(perc_cumul_exp_var[n_soglia - 1], 1),
                              round(perc_cumul_exp_var[n_kaiser - 1], 1)]})
testo = f"""# ML4N Project 7 — Sezione 1.4b: PCA

Script: `s1_4_pca.py`, procedura del lab_4 (StandardScaler, PCA completa, varianza spiegata, loading, correlazione
dopo la PCA, PCA senza standardizzazione) sulla TF-IDF ridotta ({n_utenti:,} utenti × {n_parole:,} parole).
Teoria: componenti = autovettori della matrice di covarianza, autovalori = varianze spiegate [S4, pp. 39–44];
la PCA dipende dalla scala e va applicata a variabili standardizzate [S4, p. 48; S3, p. 59]; criteri per il numero
di componenti: Kaiser, soglia sulla varianza cumulativa, gomito [S4, p. 49].

## Funziona?
**Dal punto di vista del calcolo sì, con un costo.** La standardizzazione centra i dati e la matrice sparsa
({mb_sparsa:.0f} MB) diventa densa: {gb_densa:.2f} GB in float32. La PCA completa ha richiesto {secondi_pca:.0f} s. Su centinaia di
migliaia di commenti (Sezione 3) una matrice densa di questo tipo non sarebbe gestibile.

**Come riduzione va letta in due modi.** In numero di feature è forte: {N_COMPONENTI} componenti al posto di
{n_parole:,} parole (−{100 * (1 - N_COMPONENTI / n_parole):.1f}%). In varianza è debole: le prime 10 componenti spiegano il
{perc_cumul_exp_var[9]:.1f}%, le prime 100 il {perc_cumul_exp_var[99]:.1f}%. Il testo non ha poche direzioni dominanti, e la
varianza conservata non garantisce di distinguere il genere (vedi sotto).

## Quante componenti e perché?
{md(tab_criteri)}

- Il gomito cade presto ma scarterebbe gran parte della varianza (`figures/pca_varianza_cumulativa_scree.png`).
- Kaiser qui non è affidabile: con {n_parole:,} variabili standardizzate e {n_utenti:,} utenti gli autovalori non nulli
  sono al più {n_utenti - 1:,}, e l'autovalore medio è {autovalore_medio:.1f}, non 1. La soglia 1, pensata per il caso con
  meno variabili che oggetti, tiene quasi tutte le componenti.
- **Scelta: la soglia del {SOGLIA_VARIANZA}% indicata nelle slide, {N_COMPONENTI} componenti.**

## Le componenti hanno un'interpretazione fisica?
Sì per le prime, lette dalle parole con loading più alto e più basso (`tables/pca_loading_top_parole.csv`,
`figures/pca_loading_pc1_pc2.png`):

{md(tab_loading[["componente", "varianza [%]", "loading più alti", "loading più bassi"]].head(5))}

"Loading più bassi" sono i valori più piccoli, non per forza negativi: per la PC1, che ha tutti i loading positivi,
sono le parole quasi scorrelate dalla componente.

{md(legame)}

- **PC1** ha il {legame.at[0, 'loading > 0 [%]']:g}% dei loading positivi e correlazione di Spearman {legame.at[0, 'Spearman con n_token']:.3f}
  con il numero di token: misura **quanto scrive** l'utente, non di cosa scrive. È l'effetto della mancata
  normalizzazione per utente visto nel punto 1.3d.
- Le componenti successive sono **argomenti** riconoscibili dalle parole con loading alto e basso.
- Ma la varianza di molte componenti viene da pochissimi utenti (colonna "quota varianza dai 5 utenti estremi"):
  sono gli outlier di cui parlano le slide [S2, p. 41; S3, p. 19], per esempio l'autore con quasi ventimila
  commenti visto nel punto 1.1. Le componenti descrivono singoli utenti più che temi dell'intera popolazione.
- Il legame con il genere è debole: tra le prime 10 componenti la correlazione massima con il genere è
  {pc_gen['Pearson con gender']:.3f} ({pc_gen['componente']}), e nella proiezione su PC1–PC2 le classi si sovrappongono
  (`figures/pca_scatter_pc1_pc2_genere.png`). Le componenti sono scorrelate per costruzione
  (`figures/pca_correlazione_componenti.png`).

## Effetto della scala e della rappresentazione (lab_4, punto 2.5)
{md(confronto_pca)}

- **Sola scala** (stessa TF-IDF): senza standardizzazione poche parole ad alta varianza dominano la PC1
  (Spearman {rho_var:.2f} tra |loading PC1| e varianza della parola; le 10 parole con varianza maggiore portano il
  {quota_top10:.1f}% della varianza totale). La compressione sembra migliore, ma descrive solo quelle parole
  (`figures/pca_effetto_standardizzazione.png`).
- **Sola rappresentazione** (entrambe non standardizzate): la PC1 della BoW segue la frequenza delle parole
  (Spearman {rho_freq:.2f} con la frequenza totale), quella della TF-IDF le parole ad alta varianza
  (`figures/pca_effetto_rappresentazione.png`).
- **Con la standardizzazione BoW e TF-IDF coincidono** (differenza massima {diff_std:.1e}, un errore di arrotondamento):
  la TF-IDF delle slide moltiplica ogni colonna della BoW per una costante (l'idf) e lo StandardScaler la annulla.

## Perché la PCA non è usata nella Sezione 2
La traccia chiede di classificare con "le rappresentazioni ridotte BoW e TF-IDF": nella Sezione 2 si usano quelle
ridotte con le soglie del punto 1.4a. La PCA non è nella pipeline perché comprime poco in varianza, le prime
componenti sono guidate da pochi utenti, e richiederebbe di densificare e standardizzare la matrice dentro ogni
fold della cross-validation; i modelli lineari lavorano direttamente sulle matrici sparse.
"""
(OUT / "report_s1_4_pca.md").write_text(testo, encoding="utf-8")
print(f"Report: {OUT / 'report_s1_4_pca.md'}")
