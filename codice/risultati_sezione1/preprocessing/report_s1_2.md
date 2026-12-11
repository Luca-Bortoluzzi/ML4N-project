# ML4N Project 7 — Sezione 1.2: pulizia e standardizzazione del testo

Script: `s1_2_preprocessing.py`, funzioni in `preprocessing.py`. Si leggono i CSV originali, si ripete la pulizia
del punto 1.1 (duplicati esatti, righe senza testo o autore), si tolgono i commenti `[deleted]` e `[removed]` (non
contengono testo dell'autore) e si applica a ogni commento la sequenza di passi delle slide [S3, p. 71].

## Passi (1.2a pulizia, 1.2b stopword, 1.2c stemming)
| Passo | Cosa fa | Perché |
|---|---|---|
| 0. rumore | decodifica le entità HTML, toglie le righe citate (`>`), gli URL e le menzioni `u/nome`; dei link markdown tiene il testo; uniforma gli apostrofi | le citazioni sono parole di un altro utente; URL e nomi utente non sono testo e creerebbero migliaia di token unici [S3, p. 18] |
| 1. document splitting | non applicato | ogni commento è già un documento breve [S3, p. 72] |
| 2–3. tokenizzazione e minuscolo | minuscolo, accenti rimossi, contrazioni con apostrofo espanse (don't → do not), poi solo sequenze di lettere | forme diverse della stessa parola finiscono sullo stesso token [S3, pp. 73–75]; numeri, punteggiatura ed emoji sono esclusi per avere un vocabolario di parole |
| 4. stopword | lista inglese di scikit-learn (318 parole, negazioni comprese), poi possessivo 's e token di una lettera | parole comuni con poco significato [S3, p. 76]; per la sentiment analysis (4.1a) le negazioni contano e VADER userà il testo originale |
| 5. stemming | PorterStemmer di nltk | la traccia ammette stemming o lemmatizzazione: lo stemming è il passo delle slide [S3, p. 71], basato su regole e veloce su più di un milione di commenti; il prezzo sono radici poco leggibili (peopl, realli) |

Limite: le contrazioni vengono espanse solo se scritte con l'apostrofo; "dont" o "isnt" restano token propri.

## Esempi
| testo originale | dopo il preprocessing |
|---|---|
| Haha you've got a legit source, no way I'm gonna argue with that. | haha got legit sourc way gonna argu |
| &gt; quoted line
Canadians being nice. We suck. [link](http://example.com/a.gif) u/someone | canadian nice suck link |
| I don't think the café's résumé is playing well... 10/10 :) | think cafe resum play |

Altri 30 esempi per dataset, da controllare a mano: `esempi_preprocessing_<dataset>.csv`.

## Risultati
| misura | supervised | unsupervised |
|---|---|---|
| commenti letti | 296042 | 1.10795e+06 |
| duplicati esatti rimossi | 7 | 256137 |
| righe senza testo o autore rimosse | 0 | 7 |
| commenti [deleted]/[removed] rimossi | 1 | 8 |
| commenti dopo la pulizia | 296034 | 851794 |
| commenti vuoti dopo il preprocessing | 5784 | 18409 |
| autori con soli commenti vuoti | 8 | 25 |
| token totali | 4.0116e+06 | 1.15301e+07 |
| radici distinte (vocabolario) | 79907 | 146152 |
| token per commento non vuoto: media | 13.82 | 13.84 |
| token per commento non vuoto: mediana | 7 | 7 |

I commenti rimasti senza token (solo stopword, link o simboli) non vengono eliminati: 8 utenti
supervised hanno solo commenti di questo tipo, e toglierli farebbe sparire la loro etichetta; nella Sezione 2 questi utenti
hanno un vettore nullo. Un commento non vuoto ha in mediana 7 token: troppo pochi per
classificare il genere da un solo commento, ed è il motivo dell'aggregazione per utente del punto 1.3a.
Tabella completa: `riepilogo_preprocessing.csv`.
