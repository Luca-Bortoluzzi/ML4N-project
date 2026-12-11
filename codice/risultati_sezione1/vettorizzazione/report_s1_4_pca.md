# ML4N Project 7 — Sezione 1.4b: PCA

Script: `s1_4_pca.py`, procedura del lab_4 (StandardScaler, PCA completa, varianza spiegata, loading, correlazione
dopo la PCA, PCA senza standardizzazione) sulla TF-IDF ridotta (5,000 utenti × 13,509 parole).
Teoria: componenti = autovettori della matrice di covarianza, autovalori = varianze spiegate [S4, pp. 39–44];
la PCA dipende dalla scala e va applicata a variabili standardizzate [S4, p. 48; S3, p. 59]; criteri per il numero
di componenti: Kaiser, soglia sulla varianza cumulativa, gomito [S4, p. 49].

## Funziona?
**Dal punto di vista del calcolo sì, con un costo.** La standardizzazione centra i dati e la matrice sparsa
(19 MB) diventa densa: 0.27 GB in float32. La PCA completa ha richiesto 821 s. Su centinaia di
migliaia di commenti (Sezione 3) una matrice densa di questo tipo non sarebbe gestibile.

**Come riduzione va letta in due modi.** In numero di feature è forte: 353 componenti al posto di
13,509 parole (−97.4%). In varianza è debole: le prime 10 componenti spiegano il
17.5%, le prime 100 il 42.6%. Il testo non ha poche direzioni dominanti, e la
varianza conservata non garantisce di distinguere il genere (vedi sotto).

## Quante componenti e perché?
| criterio | componenti | varianza spiegata [%] |
|---|---|---|
| gomito dello scree plot (euristica: rapporti tra autovalori < 1,3) | 3 | 11.8 |
| soglia sulla varianza cumulativa (66%) | 353 | 66 |
| Kaiser (autovalore > 1) | 1628 | 94.3 |

- Il gomito cade presto ma scarterebbe gran parte della varianza (`figures/pca_varianza_cumulativa_scree.png`).
- Kaiser qui non è affidabile: con 13,509 variabili standardizzate e 5,000 utenti gli autovalori non nulli
  sono al più 4,999, e l'autovalore medio è 2.7, non 1. La soglia 1, pensata per il caso con
  meno variabili che oggetti, tiene quasi tutte le componenti.
- **Scelta: la soglia del 66% indicata nelle slide, 353 componenti.**

## Le componenti hanno un'interpretazione fisica?
Sì per le prime, lette dalle parole con loading più alto e più basso (`tables/pca_loading_top_parole.csv`,
`figures/pca_loading_pc1_pc2.png`):

| componente | varianza [%] | loading più alti | loading più bassi |
|---|---|---|---|
| PC1 | 7.41 | come (0.93), did (0.92), good (0.92), know (0.91), make (0.91), place (0.91), want (0.89), sure (0.89), long (0.89), away (0.88), new (0.88), look (0.88) | fiona (-0.00), hodor (-0.00), helt (0.00), vara (0.00), che (0.00), ich (0.00), cordelia (0.01), aso (0.01), catan (0.01), nicht (0.01), mir (0.01), ein (0.01) |
| PC2 | 3.1 | jon (0.80), whimper (0.80), grin (0.80), caress (0.80), moan (0.80), jen (0.80), lick (0.80), mmm (0.80), heather (0.80), mistress (0.80), salli (0.80), eagerli (0.80) | peopl (-0.48), lot (-0.47), major (-0.47), reason (-0.46), issu (-0.46), differ (-0.45), thing (-0.44), gener (-0.44), exampl (-0.44), consid (-0.43), get (-0.43), term (-0.43) |
| PC3 | 1.29 | color (0.64), brush (0.64), powder (0.64), moistur (0.64), swatch (0.64), primer (0.63), sampl (0.63), foundat (0.63), shade (0.63), shimmer (0.63), dupe (0.63), taup (0.63) | semit (-0.63), syria (-0.63), israel (-0.63), isra (-0.62), egypt (-0.62), arab (-0.62), zionist (-0.62), iran (-0.62), iranian (-0.61), islam (-0.61), nationalist (-0.61), secular (-0.60) |
| PC4 | 1.09 | cleans (0.77), shimmer (0.67), swatch (0.66), brush (0.66), powder (0.65), victorian (0.65), dupe (0.65), foundat (0.65), underton (0.65), primer (0.65), taup (0.64), makeupaddict (0.64) | drive (-0.24), effici (-0.23), speed (-0.23), road (-0.23), requir (-0.22), mile (-0.22), built (-0.22), money (-0.22), electr (-0.21), engin (-0.21), liabil (-0.21), data (-0.21) |
| PC5 | 0.93 | relationship (0.58), partner (0.55), husband (0.53), sex (0.53), romant (0.51), sexual (0.51), monogam (0.49), resent (0.48), boundari (0.48), healthi (0.47), piv (0.47), feel (0.47) | govern (-0.49), congress (-0.45), feder (-0.45), medicar (-0.45), fund (-0.44), presid (-0.44), ir (-0.43), founder (-0.43), tax (-0.43), senat (-0.43), administr (-0.42), obamacar (-0.42) |

"Loading più bassi" sono i valori più piccoli, non per forza negativi: per la PC1, che ha tutti i loading positivi,
sono le parole quasi scorrelate dalla componente.

| componente | varianza [%] | Spearman con n_token | Pearson con gender | loading > 0 [%] | quota varianza dai 5 utenti estremi |
|---|---|---|---|---|---|
| PC1 | 7.41 | 0.996 | 0.011 | 100 | 0.413 |
| PC2 | 3.1 | -0.936 | -0.005 | 17.4 | 0.728 |
| PC3 | 1.29 | 0.552 | 0.063 | 60.7 | 0.825 |
| PC4 | 1.09 | -0.587 | 0.072 | 25.9 | 0.861 |
| PC5 | 0.93 | 0.187 | 0.146 | 45 | 0.548 |
| PC6 | 0.85 | 0.023 | -0.082 | 53.1 | 0.692 |
| PC7 | 0.84 | 0.183 | -0.027 | 46.6 | 0.794 |
| PC8 | 0.71 | 0.099 | 0.011 | 47.9 | 0.873 |
| PC9 | 0.67 | 0.456 | -0.054 | 59.5 | 0.505 |
| PC10 | 0.62 | 0.081 | -0.015 | 44.8 | 0.892 |

- **PC1** ha il 100% dei loading positivi e correlazione di Spearman 0.996
  con il numero di token: misura **quanto scrive** l'utente, non di cosa scrive. È l'effetto della mancata
  normalizzazione per utente visto nel punto 1.3d.
- Le componenti successive sono **argomenti** riconoscibili dalle parole con loading alto e basso.
- Ma la varianza di molte componenti viene da pochissimi utenti (colonna "quota varianza dai 5 utenti estremi"):
  sono gli outlier di cui parlano le slide [S2, p. 41; S3, p. 19], per esempio l'autore con quasi ventimila
  commenti visto nel punto 1.1. Le componenti descrivono singoli utenti più che temi dell'intera popolazione.
- Il legame con il genere è debole: tra le prime 10 componenti la correlazione massima con il genere è
  0.146 (PC5), e nella proiezione su PC1–PC2 le classi si sovrappongono
  (`figures/pca_scatter_pc1_pc2_genere.png`). Le componenti sono scorrelate per costruzione
  (`figures/pca_correlazione_componenti.png`).

## Effetto della scala e della rappresentazione (lab_4, punto 2.5)
| matrice | componenti per il 66% | varianza PC1 [%] | parole con |loading PC1| maggiore |
|---|---|---|---|
| TF-IDF standardizzata (= BoW standardizzata) | 353 | 7.41 | come, did, good, know, make, place, want, sure |
| TF-IDF non standardizzata | 29 | 29.86 | jon, kiss, moan, smile, grin, lick, nod, began |
| BoW non standardizzata | 4 | 48.98 | peopl, think, did, make, want, know, time, look |

- **Sola scala** (stessa TF-IDF): senza standardizzazione poche parole ad alta varianza dominano la PC1
  (Spearman 0.75 tra |loading PC1| e varianza della parola; le 10 parole con varianza maggiore portano il
  20.0% della varianza totale). La compressione sembra migliore, ma descrive solo quelle parole
  (`figures/pca_effetto_standardizzazione.png`).
- **Sola rappresentazione** (entrambe non standardizzate): la PC1 della BoW segue la frequenza delle parole
  (Spearman 0.91 con la frequenza totale), quella della TF-IDF le parole ad alta varianza
  (`figures/pca_effetto_rappresentazione.png`).
- **Con la standardizzazione BoW e TF-IDF coincidono** (differenza massima 1.5e-05, un errore di arrotondamento):
  la TF-IDF delle slide moltiplica ogni colonna della BoW per una costante (l'idf) e lo StandardScaler la annulla.

## Perché la PCA non è usata nella Sezione 2
La traccia chiede di classificare con "le rappresentazioni ridotte BoW e TF-IDF": nella Sezione 2 si usano quelle
ridotte con le soglie del punto 1.4a. La PCA non è nella pipeline perché comprime poco in varianza, le prime
componenti sono guidate da pochi utenti, e richiederebbe di densificare e standardizzare la matrice dentro ogni
fold della cross-validation; i modelli lineari lavorano direttamente sulle matrici sparse.
