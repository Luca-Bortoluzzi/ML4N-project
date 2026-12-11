# ML4N Project 7 — Sezione 2.3a: feature dei subreddit

Feature: per ogni utente, la frazione dei suoi commenti scritta in ciascun subreddit. Subreddit tenuti: quelli
con almeno `min_utenti` utenti di training (scelto in CV). Subreddit distinti nel training: 3,329; colonne
del modello "solo subreddit": 1,300. Utenti di test senza nessun subreddit tenuto: 12.

Modello: lo stesso tipo della pipeline scelta nel punto 2.2c (LogisticRegression, class_weight = balanced). Per "solo testo, standardizzato",
"solo subreddit" e "testo + subreddit" l'iperparametro di regolarizzazione e min_utenti (e per "solo subreddit"
anche la standardizzazione) sono scelti con CV a 5 fold sul training (macro-F1, configurazione con la validazione
migliore). Dove testo e subreddit compaiono insieme tutte le colonne sono standardizzate (StandardScaler,
with_mean=False), perché TF-IDF e frazioni hanno scale diverse; "solo testo, standardizzato" fa lo stesso senza
i subreddit ed è il controllo di "testo + subreddit". Il test è usato una sola volta per pipeline.

## Risposta
- **Solo subreddit contro solo testo**: macro-F1 test 0.788 contro 0.807; CV -0.002, test -0.019 (entro la dev. std tra i fold: non distinguibili, dev. std fino a 0.017). I subreddit da soli sono quindi quasi altrettanto informativi del testo: dove un utente scrive dice molto sul suo genere.
- **Testo + subreddit contro solo testo standardizzato** (stessa scala e stesso tuning, cambia solo l'aggiunta dei subreddit): CV +0.053, test +0.029 (oltre la dev. std tra i fold, dev. std fino a 0.018). Aggiungere i subreddit **migliora** il modello.
- Rispetto alla pipeline del 2.2c invariata (solo testo): CV +0.023, test +0.010 (oltre la dev. std tra i fold, dev. std fino a 0.009). Questa differenza mescola l'effetto dei subreddit con quello della standardizzazione e del nuovo tuning, per questo il confronto principale è il precedente.
- Con pochi commenti (1-5) i subreddit da soli danno 0.684 contro 0.669 del testo (80 utenti femminili nella fascia): quando il testo è poco, anche un solo subreddit porta informazione.
- I subreddit con il peso maggiore (tabella sotto) descrivono la popolazione di questo campione di Reddit, non regole generali: un subreddit tematico (tecnologia, sport, un paese) pesa verso un genere solo perché nel training è frequentato soprattutto da quel genere. È la scorciatoia che il punto 2.3b prova a togliere.

## Confronto
| feature | iperparametri | macro-F1 CV | dev. std CV | macro-F1 training | macro-F1 test | accuracy test | F1 femminile test | tempo training [s] | converge |
|---|---|---|---|---|---|---|---|---|---|
| solo testo | come nel 2.2c | 0.774 | 0.0087 | 0.8502 | 0.8067 | 0.852 | 0.7132 | 3.08 | si' |
| solo testo, standardizzato | C = 0.0001 | 0.7447 | 0.018 | 0.853 | 0.7878 | 0.84 | 0.6825 | 2.96 | si' |
| solo subreddit | C = 1e-06, scala = standardizzate, min_utenti = 5 | 0.7723 | 0.0165 | 0.8618 | 0.788 | 0.835 | 0.6881 | 0.42 | si' |
| testo + subreddit | min_utenti = 10, C = 0.0001 | 0.7974 | 0.0085 | 0.9035 | 0.8167 | 0.857 | 0.7307 | 3.4 | si' |

## Per numero di commenti (test)
| fascia | utenti | femminile | macro-F1 solo testo | macro-F1 solo testo, standardizzato | macro-F1 solo subreddit | macro-F1 testo + subreddit |
|---|---|---|---|---|---|---|
| 1-5 | 291 | 80 | 0.669 | 0.635 | 0.684 | 0.688 |
| 6-20 | 270 | 83 | 0.811 | 0.764 | 0.791 | 0.833 |
| 21-100 | 316 | 72 | 0.878 | 0.865 | 0.856 | 0.883 |
| >100 | 123 | 35 | 0.891 | 0.92 | 0.867 | 0.92 |
| tutti | 1000 | 270 | 0.807 | 0.788 | 0.788 | 0.817 |

Grafico: `figures/subreddit_confronto.png`.

## Subreddit con il peso maggiore (modello "solo subreddit")
"peso" = coefficiente del modello (4 cifre significative; iperparametri: C = 1e-06, scala = standardizzate, min_utenti = 5; con C piccoli i pesi
sono piccoli per effetto della regolarizzazione); "peso relativo" = peso / max |peso| su tutti i subreddit, tra -1 e 1:
è la colonna da leggere per confrontare i subreddit tra loro. Positivo = verso femminile, negativo = verso maschile.

| verso | subreddit | peso | peso relativo |
|---|---|---|---|
| femminile | AskWomen | 0.0005335 | 1 |
| femminile | MakeupAddiction | 0.000459 | 0.86 |
| femminile | TwoXChromosomes | 0.0003254 | 0.61 |
| femminile | TrollXChromosomes | 0.0003149 | 0.59 |
| femminile | TheGirlSurvivalGuide | 0.0002367 | 0.444 |
| femminile | relationships | 0.0002354 | 0.441 |
| femminile | AskReddit | 0.0002209 | 0.414 |
| femminile | Parenting | 0.0002158 | 0.405 |
| femminile | femalefashionadvice | 0.0002101 | 0.394 |
| femminile | xxfitness | 0.0001912 | 0.358 |
| femminile | creepyPMs | 0.0001901 | 0.356 |
| femminile | LadyBoners | 0.0001896 | 0.355 |
| femminile | BabyBumps | 0.0001876 | 0.352 |
| femminile | childfree | 0.0001836 | 0.344 |
| femminile | RedditLaqueristas | 0.0001772 | 0.332 |
| maschile | videos | -0.0002039 | -0.382 |
| maschile | nfl | -0.0002037 | -0.382 |
| maschile | gaming | -0.0001955 | -0.366 |
| maschile | leagueoflegends | -0.0001749 | -0.328 |
| maschile | AskMen | -0.0001381 | -0.259 |
| maschile | technology | -0.0001361 | -0.255 |
| maschile | malefashionadvice | -0.0001297 | -0.243 |
| maschile | worldnews | -0.0001262 | -0.237 |
| maschile | pcmasterrace | -0.0001238 | -0.232 |
| maschile | movies | -0.0001237 | -0.232 |
| maschile | DotA2 | -0.0001229 | -0.23 |
| maschile | soccer | -0.00012 | -0.225 |
| maschile | nba | -0.0001187 | -0.222 |
| maschile | 4chan | -0.0001159 | -0.217 |
| maschile | hockey | -0.0001157 | -0.217 |

Tabelle: `tables/subreddit_confronto.csv`, `tables/subreddit_per_fascia.csv`, `tables/subreddit_pesi.csv`; griglie
complete: `tables/subreddit_cv_solo_testo_standardizzato.csv`, `tables/subreddit_cv_solo_subreddit.csv`,
`tables/subreddit_cv_testo_e_subreddit.csv`.
