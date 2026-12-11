# ML4N Project 7 — Sezione 1.3a–b e 1.4a: aggregazione per utente, Bag of Words, soglie sul vocabolario

Script: `s1_3_bow.py`. Analisi esplorativa su tutti i 5,000 utenti: nella Sezione 2 vocabolario e soglie vengono
ricalcolati sui soli utenti di training, dentro una Pipeline (7_ModelValidationSelection).

## 1.3a — Aggregazione per utente
Per la classificazione il campione è l'utente, perché l'etichetta è dell'utente: tutti i suoi commenti preprocessati
sono uniti in un unico documento [S3, p. 39: l'aggregazione riduce i dati e li rende più stabili]. Un commento ha in
mediana pochi token (report 1.2), un utente ne ha 195 in mediana.
I commenti vuoti dopo il preprocessing contano solo nel numero di commenti. Documenti: 5,000, di cui
8 vuoti.

Utenti per fascia di commenti (serviranno al punto 2.2d):

| fascia_commenti | maschile (0) | femminile (1) | totale |
|---|---|---|---|
| 1-5 | 978 | 428 | 1406 |
| 6-20 | 973 | 381 | 1354 |
| 21-100 | 1166 | 358 | 1524 |
| >100 | 534 | 182 | 716 |
| totale | 3651 | 1349 | 5000 |

## 1.3b — Bag of Words
`CountVectorizer(analyzer=str.split)`: il testo è già tokenizzato e ridotto a radici, quindi il vettorizzatore deve
solo dividere sugli spazi. Peso "simple frequency": la cella (d, t) è il numero di occorrenze della parola t nel
documento d [S3, pp. 77–80]. Matrice sparsa (CSR).

| rappresentazione | documenti | parole (feature) | celle non nulle | sparsità [%] |
|---|---|---|---|---|
| BoW (vocabolario completo) | 5000 | 79907 | 1745128 | 99.5632 |
| BoW (min_df=10, max_df=0.7) | 5000 | 13509 | 1608062 | 97.6193 |

## 1.4a — Soglie sul vocabolario
Con il vocabolario completo ogni utente è un vettore in 79,907 dimensioni, quasi tutte nulle: è la
maledizione della dimensionalità [S3, p. 46]. Si eliminano le feature irrilevanti [S3, p. 47] usando la document
frequency (in quanti utenti compare una parola), calcolata dalla BoW.

**Distribuzione.** La coda è lunghissima: il 54% delle parole compare in un solo utente ma vale solo
l'1.4% delle occorrenze; mediana 1 utente, 90° percentile 24, 99° percentile 483.94
(`figures/ecdf_document_frequency.png`, `tables/document_frequency_percentili.csv`).

| min_df (utenti) | parole tenute | occorrenze conservate [%] |
|---|---|---|
| 1 | 79907 | 100 |
| 2 | 36642 | 98.6 |
| 3 | 27566 | 97.9 |
| 5 | 20100 | 97 |
| 10 | 13511 | 95.5 |
| 20 | 9086 | 93.3 |
| 50 | 5190 | 89 |
| 100 | 3262 | 83.7 |

| max_df (frazione utenti) | parole eliminate | occorrenze eliminate [%] |
|---|---|---|
| 1 | 0 | 0 |
| 0.9 | 0 | 0 |
| 0.7 | 2 | 2.5 |
| 0.5 | 19 | 11.7 |
| 0.3 | 92 | 26.5 |

Grafico: `figures/vocabolario_vs_soglie.png`.

**Scelta: min_df = 10 utenti.** Fino a 10 utenti il vocabolario scende a 13,511 parole
(83% in meno) mentre le occorrenze conservate sono ancora il
95.5%; oltre, si perde testo più in fretta (93.3% con 20.0 utenti, 89% con 50.0 utenti, 83.7% con 100.0 utenti). Le parole tolte sono
refusi, nomi propri, gergo di singole persone: una parola usata da meno di 10 utenti su 5,000 descrive un
individuo più che un gruppo. È un'ipotesi: la grid search del 2.2c prova anche altri valori di min_df in cross-validation.

**Scelta: max_df = 0.7.** Elimina 2 parole (just, like), presenti in più del
70% degli utenti, che non distinguono nessuno. Soglie più basse toglierebbero molto più testo (tabella sopra),
comprese parole con un significato; anche max_df è riprovato nella grid search del 2.2c.

**Risultato.** 13,509 parole (16.9% del vocabolario) che conservano il
93.0% delle occorrenze; sparsità da 99.56% a
97.62%. Utenti con documento vuoto dopo le soglie: 14. Le stesse soglie valgono
per BoW e TF-IDF, che condividono il vocabolario. Esempi di parole tenute per fascia di diffusione:
`tables/attributi_mantenuti_esempi.csv`.

**Dichiarazione.** Le soglie sono state guardate su tutti gli utenti, compresi quelli che nella Sezione 2 diventano il
test: è una piccola fuga di informazione nella scelta dei valori di partenza, non nel modello (che ricalcola
vocabolario e idf sul solo training). L'effetto è limitato perché il 2.2c ri-sceglie min_df e max_df in
cross-validation sul solo training [S7, p. 34].
