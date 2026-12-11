# ML4N Project 7 — Sezione 1.1: esplorazione e qualità dei dati

## Ambito

Analisi esplorativa (EDA) dei due dataset di commenti e delle etichette, gestione delle righe duplicate e
dei valori mancanti. Il testo dei commenti resta nella forma originale: il preprocessing è nel punto 1.2
(`s1_2_preprocessing.py`), BoW, TF-IDF e PCA nei punti 1.3–1.4 (report in `risultati_sezione1/vettorizzazione/`).
Riferimenti del corso: distribuzioni empiriche, ECDF, percentili e outlier [S2, pp. 36–41; lab_3];
qualità dei dati, valori mancanti e duplicati [S3, pp. 17–21].

## Riepilogo dataset

| Dataset | Righe originali | Duplicati esatti | Altre righe rimosse | Righe pulite | Autori | Subreddit | Timestamp distinti | Testi distinti |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| supervised | 296.042 | 7 | 0 | 296.035 | 5.000 | 3.468 | 278.142 | 289.608 |
| unsupervised | 1.107.946 | 256.137 | 7 | 851.802 | 14.999 | 3.970 | 715.556 | 828.126 |

Valori distinti per campo prima della pulizia: `tables/<dataset>_distinct_values_before.csv`.

## Valori mancanti

- **supervised**: testi nulli 0, testi vuoti o di soli spazi 0, autori mancanti 0, subreddit mancanti 0, timestamp non validi 0.
- **unsupervised**: testi nulli 1, testi vuoti o di soli spazi 6, autori mancanti 0, subreddit mancanti 0, timestamp non validi 0.

Le righe senza testo o senza autore sono rimosse (colonna "Altre righe rimosse"): non contengono nulla da
analizzare o non si possono attribuire a un utente. Per questo nel dataset unsupervised il numero di autori
può scendere di qualche unità rispetto ai dati originali (autori che avevano solo commenti vuoti).
Un subreddit mancante non rende inutile il testo: quelle righe restano. Dettaglio: `tables/<dataset>_missing_and_blank.csv`.

## Duplicati

- **supervised**: 7 righe identiche in tutti i campi (0,00% delle righe), da 7 autori; la riga più ripetuta compare 2 volte (autore `Spidertech500`).
- **unsupervised**: 256.137 righe identiche in tutti i campi (23,12% delle righe), da 31 autori; la riga più ripetuta compare 118.643 volte (autore `MrN4T3`).

Righe identiche in autore, subreddit, timestamp e testo non possono essere commenti diversi: sono errori di
raccolta e vengono eliminate. I testi ripetuti con metadati diversi (6.434
nel supervised, 279.818 nell'unsupervised, contando anche i duplicati
esatti) restano: frasi brevi come "Thanks!" possono essere scritte davvero da più persone o in momenti diversi.
Le righe più ripetute: `tables/<dataset>_top_exact_duplicates.csv`.

## Distribuzioni (dati puliti)

### Supervised

- Intervallo dei dati (UTC): 2014-01-01T00:00:04+00:00 — 2014-01-31T23:59:52+00:00.
- Lunghezza del testo: media 183,16 caratteri, mediana 90,00, 99° percentile 1.482,00, massimo 14.271. La media è circa il doppio della mediana: distribuzione asimmetrica con una coda lunga a destra, fatta di pochi commenti molto lunghi (`figures/supervised_length_histogram.png`, `figures/supervised_length_ecdf.png`).
- Commenti per autore: media 59,21, mediana 16,00, 99° percentile 603,06, massimo 19.534. L'autore più attivo scrive da solo il 6,60% dei commenti: è un outlier [S2, p. 41] che pesa sulle statistiche per commento e, nelle sezioni successive, sulle rappresentazioni non normalizzate (`figures/supervised_authors_histogram.png`, `figures/supervised_authors_ecdf.png`).
- Subreddit: i primi 20 raccolgono il 40,84% dei commenti. Il più grande è `AskReddit` con 30.884 commenti di 2.599 autori (`figures/supervised_top_subreddits.png`).
- Attività nel tempo: `figures/supervised_daily_activity.png`, `figures/supervised_hourly_activity.png` (ore UTC).
- Commenti '[deleted]': 1; '[removed]': 0 (rimossi nel preprocessing, punto 1.2: non contengono testo dell'autore).

### Unsupervised

- Intervallo dei dati (UTC): 2014-01-01T00:00:02+00:00 — 2014-01-31T23:59:49+00:00.
- Lunghezza del testo: media 183,02 caratteri, mediana 92,00, 99° percentile 1.446,00, massimo 13.814. La media è circa il doppio della mediana: distribuzione asimmetrica con una coda lunga a destra, fatta di pochi commenti molto lunghi (`figures/unsupervised_length_histogram.png`, `figures/unsupervised_length_ecdf.png`).
- Commenti per autore: media 56,79, mediana 16,00, 99° percentile 566,04, massimo 7.359. L'autore più attivo scrive da solo il 0,86% dei commenti: è un outlier [S2, p. 41] che pesa sulle statistiche per commento e, nelle sezioni successive, sulle rappresentazioni non normalizzate (`figures/unsupervised_authors_histogram.png`, `figures/unsupervised_authors_ecdf.png`).
- Subreddit: i primi 20 raccolgono il 39,44% dei commenti. Il più grande è `AskReddit` con 98.562 commenti di 7.813 autori (`figures/unsupervised_top_subreddits.png`).
- Attività nel tempo: `figures/unsupervised_daily_activity.png`, `figures/unsupervised_hourly_activity.png` (ore UTC).
- Commenti '[deleted]': 7; '[removed]': 1 (rimossi nel preprocessing, punto 1.2: non contengono testo dell'autore).

## Classi supervisionate

- Utenti etichettati: 5.000.
- Classe 0 (maschile): 3.651 (73,02%).
- Classe 1 (femminile): 1.349 (26,98%).
- Le classi sono sbilanciate: nella Sezione 2 si usa la macro-F1 e la baseline della classe maggioritaria.
- Le etichette sono auto-dichiarate e non costituiscono una verifica indipendente dell'identità di genere.
- Grafici: `figures/gender_distribution.png`, `figures/comments_by_gender_boxplot.png`.

## Controlli di integrità

| Controllo | Valore | Esito |
|---|---:|---|
| Etichette non valide | 0 | OK |
| Autori duplicati nel target | 0 | OK |
| Autori con etichette conflittuali | 0 | OK |
| Autori supervised senza target | 0 | OK |
| Target senza commenti supervised | 0 | OK |
| Autori in entrambi i dataset | 0 | OK |

## Interpretazione e cautele

- Con autori così diversi per attività, le percentuali per commento e per utente non coincidono: i pochi autori
  molto attivi pesano molto sulle prime e nulla in più sulle seconde.
- Negli istogrammi della lunghezza il 99° percentile è un limite **grafico**, mentre le ECDF includono tutti i dati.
- I grafici temporali usano UTC, non l'ora locale.
- Il testo originale (`body`) resta disponibile per la sentiment analysis con VADER (punto 4.1a), che
  usa maiuscole, punteggiatura e negazioni.

## File generati

- `tables/`: statistiche, frequenze, distribuzioni, controllo etichette e integrità (versionate).
- `figures/`: istogrammi, ECDF, subreddit, grafici temporali e confronto tra classi (versionate).
- `data_clean/`: dati ripuliti dai duplicati esatti e dalle righe senza testo o autore; non versionata
  (i CSV sono esclusi da `.gitignore`), si rigenera con questo script. I commenti `[deleted]`/`[removed]`
  sono solo contati, non tolti: li toglie il preprocessing (1.2), per questo i conteggi di righe pulite
  di 1.1 e 1.2 differiscono di quei commenti. Nessuno script successivo legge `data_clean/`.
