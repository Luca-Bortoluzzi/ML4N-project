# ML4N Project 7 — Sezione 1.3c–d: TF-IDF e confronto con la BoW

Script: `s1_3_tfidf.py`. Analisi esplorativa su tutti i 5,000 utenti (nella Sezione 2 l'idf si calcola sul solo training).

## 1.3c — TF-IDF
Formula delle slide [S3, p. 81; 3_DataPreProcessing, slide 84]: tf-idf(t, d) = freq(t, d) · log(m / freq(t, D)), con
m = numero di documenti (utenti) e freq(t, D) = numero di documenti che contengono t. Si ottiene dalla BoW di
`s1_3_bow.py` moltiplicando ogni colonna per il suo idf (classe `TfidfSlide` di `comune.py`, la stessa della Sezione 2).
`TfidfVectorizer` di scikit-learn non è usato perché usa un idf diverso (ln((1+m)/(1+df)) + 1) e normalizza le righe.

L'idf va da 0.49 (`time`, la parola più diffusa rimasta, usata da 3,066 utenti)
a 6.21 (parole presenti in 10 utenti). Una parola presente in tutti i documenti
avrebbe idf = log 1 = 0.

## 1.3d — Differenze tra BoW e TF-IDF
La BoW descrive un utente con le parole che usa di più; la TF-IDF con le parole che lo distinguono dagli altri.
La correlazione di Spearman tra la frequenza totale di una parola e il suo idf è -0.97: più una parola è usata,
meno pesa nella TF-IDF.

**Utenti di esempio** (prime 10 parole per peso):

| utente | commenti | top-10 BoW (conteggio) | top-10 TF-IDF (peso) |
|---|---|---|---|
| maschile, n. commenti mediano | 16 | fuck (3.0), game (2.0), tho (2.0), album (1.0), built (1.0), contract (1.0), barbara (1.0), babi (1.0), day (1.0), damn (1.0) | tho (7.2), idgaf (6.0), rectangl (5.6), spotifi (5.6), barbara (5.5), beani (5.5), patio (5.4), inseam (5.4), jewel (4.9), stunt (4.5) |
| femminile, n. commenti mediano | 16 | doe (6.0), histori (6.0), high (5.0), look (5.0), wife (4.0), better (4.0), school (4.0), earli (4.0), book (4.0), calvin (4.0) | calvin (20.3), quarantin (18.4), violenc (12.7), histori (12.3), grace (11.7), deprav (11.0), insulin (10.7), tenur (10.7), sin (10.6), centuri (9.8) |
| utente molto attivo (p99) | 603 | fuck (88.0), say (68.0), peopl (61.0), make (61.0), shit (58.0), fan (58.0), game (49.0), team (48.0), realli (45.0), think (42.0) | oakland (102.3), raider (100.6), fan (94.8), fuck (90.4), team (83.9), bronco (79.3), shit (64.0), win (63.5), playoff (62.7), niner (61.0) |

Nella BoW in testa ci sono parole generiche; nella TF-IDF emergono argomenti e nomi propri specifici dell'utente
(la slide avverte che le parole più frequenti "are not always representative" [S3, p. 80]).

**Sull'intera collezione** le differenze sono minori:
- **stessa sparsità**: le celle non nulle sono le stesse (1,608,062 BoW, 1,608,062 TF-IDF); cambia il peso, non quali
  parole sono presenti;
- **classifica globale simile**: sommando su tutti gli utenti, la somma è dominata dalle parole frequenti e dagli utenti
  che scrivono molto (`tables/bow_vs_tfidf_top_globali.csv`):

| top BoW (somma conteggi) | top TF-IDF (somma pesi) |
|---|---|
| peopl | peopl |
| think | think |
| make | make |
| time | want |
| know | game |
| realli | thing |
| did | know |
| want | use |
| thing | time |
| use | realli |

- **nessuna normalizzazione per utente**: entrambe crescono con la quantità di testo. Spearman con il numero di token
  dell'utente: 0.999 per la somma della riga BoW, 0.988 per la norma
  della riga TF-IDF. Chi scrive molto ha vettori molto più grandi: l'effetto si vede nella PCA (1.4b) e nei modelli
  basati sulle distanze (kNN, 2.2).
