# ML4N Project 7 — Sezione 2.2d: prestazioni per numero di commenti

Pipeline valutata: quella scelta nel punto 2.2c (`pipeline_migliore.joblib`), addestrata sugli utenti di
training. Gruppi formati dai 1,000 utenti di test in base al numero di commenti. IC95: intervallo bootstrap
al 95% della macro-F1 nella fascia (da verificare con il materiale del corso).

## Quanti commenti servono?
- Le prestazioni crescono con il numero di commenti: macro-F1 0.526 con 1 commento (baseline della fascia 0.441), 0.905 oltre 300.
- **Da 11-20 commenti in su** la macro-F1 è almeno quella complessiva della pipeline (0.807): in questo senso "affidabile" vuol dire "al livello medio della pipeline".
- Da 6-10 commenti in su la macro-F1 resta sopra 0,80.
- La soglia dipende da quanto errore si accetta, e le fasce con pochi utenti femminili hanno intervalli larghi (colonne IC95): le differenze tra fasce vicine spesso non sono distinguibili.
- **Troncamento** (stessi utenti, meno commenti): la macro-F1 scende da 0.891 con tutti i commenti a 0.550 con 1 commento. La quantità di testo conta di per sé, non solo il tipo di utente. Limiti: la pipeline è addestrata su documenti completi e qui vede documenti corti (con la TF-IDF non normalizzata cambia anche la scala dei vettori), quindi il calo può sovrastimare quello di un modello addestrato su utenti con pochi commenti; e il gruppo ha pochi utenti femminili.

## Fasce della traccia
| fascia | utenti | maschile | femminile | accuracy | macro-F1 | macro-F1 IC95 basso | macro-F1 IC95 alto | F1 femminile | recall femminile | macro-F1 baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| 1-5 | 291 | 211 | 80 | 0.777 | 0.669 | 0.608 | 0.727 | 0.48 | 0.375 | 0.42 |
| 6-20 | 270 | 187 | 83 | 0.837 | 0.811 | 0.76 | 0.858 | 0.741 | 0.759 | 0.409 |
| 21-100 | 316 | 244 | 72 | 0.911 | 0.878 | 0.831 | 0.918 | 0.813 | 0.847 | 0.436 |
| >100 | 123 | 88 | 35 | 0.911 | 0.891 | 0.831 | 0.948 | 0.845 | 0.857 | 0.417 |
| tutti | 1000 | 730 | 270 | 0.852 | 0.807 | 0.779 | 0.834 | 0.713 | 0.681 | 0.422 |

## Fasce più fini
| fascia | utenti | maschile | femminile | accuracy | macro-F1 | macro-F1 IC95 basso | macro-F1 IC95 alto | F1 femminile | recall femminile | macro-F1 baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 90 | 71 | 19 | 0.789 | 0.526 | 0.427 | 0.652 | 0.174 | 0.105 | 0.441 |
| 2-3 | 116 | 86 | 30 | 0.767 | 0.64 | 0.529 | 0.737 | 0.426 | 0.333 | 0.426 |
| 4-5 | 85 | 54 | 31 | 0.776 | 0.745 | 0.64 | 0.837 | 0.655 | 0.581 | 0.388 |
| 6-10 | 124 | 88 | 36 | 0.839 | 0.804 | 0.716 | 0.876 | 0.722 | 0.722 | 0.415 |
| 11-20 | 146 | 99 | 47 | 0.836 | 0.816 | 0.745 | 0.882 | 0.755 | 0.787 | 0.404 |
| 21-50 | 187 | 142 | 45 | 0.893 | 0.858 | 0.789 | 0.912 | 0.787 | 0.822 | 0.432 |
| 51-100 | 129 | 102 | 27 | 0.938 | 0.909 | 0.841 | 0.966 | 0.857 | 0.889 | 0.442 |
| 101-300 | 95 | 68 | 27 | 0.905 | 0.887 | 0.815 | 0.955 | 0.842 | 0.889 | 0.417 |
| >300 | 28 | 20 | 8 | 0.929 | 0.905 | 0.717 | 1 | 0.857 | 0.75 | 0.417 |
| tutti | 1000 | 730 | 270 | 0.852 | 0.807 | 0.779 | 0.834 | 0.713 | 0.681 | 0.422 |

## Dove cadono gli errori
| fascia | utenti sbagliati | quota sbagliata | quota sul totale degli errori |
|---|---|---|---|
| 1-5 | 65 | 0.223 | 0.439 |
| 6-20 | 44 | 0.163 | 0.297 |
| 21-100 | 28 | 0.089 | 0.189 |
| >100 | 11 | 0.089 | 0.074 |

Confusion matrix per fascia (VN, FP, FN, VP): `tables/prestazioni_per_fascia.csv`. Grafico: `figures/prestazioni_per_fascia.png`.

Attenzione: nelle fasce con pochi utenti (in particolare la classe femminile) le metriche variano molto
cambiando anche pochi utenti; vanno lette insieme al numero di utenti indicato. Le fasce contengono anche
utenti diversi: il confronto tra fasce da solo non dimostra che la causa sia il numero di commenti.

## Esperimento di troncamento (stessi utenti, meno commenti)
123 utenti di test con più di 100 commenti (35 femminili); per ogni k, 10 sorteggi
di k commenti per utente. La pipeline non viene riaddestrata.

| commenti tenuti | macro-F1 media | dev. std tra i sorteggi |
|---|---|---|
| 1 | 0.55 | 0.039 |
| 2 | 0.669 | 0.042 |
| 5 | 0.744 | 0.038 |
| 10 | 0.803 | 0.028 |
| 20 | 0.841 | 0.038 |
| 50 | 0.864 | 0.013 |
| 100 | 0.87 | 0.01 |
| tutti | 0.891 | 0 |

Gli utenti restano gli stessi e cambia solo quanto testo si vede: il calo della macro-F1 misura l'effetto della
quantità di testo (vedi "Quanti commenti servono?" per i limiti). Grafico: `figures/troncamento_commenti.png`.
