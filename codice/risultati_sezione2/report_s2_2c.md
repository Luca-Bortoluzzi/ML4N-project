# ML4N Project 7 — Sezione 2.2c: tuning con cross-validation

Griglia: completa. CV stratificata a 5 fold sui 4,000 utenti di training,
metrica macro-F1 [S8, pp. 35–38; S7, pp. 37–41]. Griglie complete: `tables/tuning_cv_*.csv`.

## Migliore configurazione di ogni modello (validazione)
| modello | rappresentazione | max_df | min_df | C | class_weight | macro-F1 validazione | dev. std validazione | macro-F1 training | accuracy validazione | tempo training [s] | metric | n_neighbors | weights |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | TF-IDF | 0.7 | 5 | 0.0001 | balanced | 0.7782 | 0.0131 | 0.8694 | 0.8317 | 2.71 | — | — | — |
| Linear SVM | TF-IDF | 0.7 | 10 | 1e-05 | balanced | 0.7767 | 0.0103 | 0.8541 | 0.8125 | 2.45 | — | — | — |
| kNN | TF-IDF | 0.7 | 5 | — | — | 0.7462 | 0.0073 | 0.7611 | 0.8108 | 2.54 | cosine | 51 | uniform |

## Come varia la prestazione
Per ogni iperparametro, la migliore macro-F1 di CV ottenibile con ciascun suo valore (gli altri iperparametri al
loro valore migliore); "ampiezza" = differenza tra il valore migliore e il peggiore, confrontata con la dev. std
tra i fold.

- **Logistic Regression**: contano C (ampiezza 0.058), class_weight (ampiezza 0.035), rappresentazione (ampiezza 0.028); entro il rumore min_df (0.004), max_df (0.001) (dev. std tra i fold della migliore: 0.013).
- **Linear SVM**: contano C (ampiezza 0.089), class_weight (ampiezza 0.046), rappresentazione (ampiezza 0.035); entro il rumore min_df (0.004), max_df (0.002) (dev. std tra i fold della migliore: 0.010).
- **kNN**: contano n_neighbors (ampiezza 0.164), metric (ampiezza 0.162), rappresentazione (ampiezza 0.038); entro il rumore min_df (0.006), weights (0.000) (dev. std tra i fold della migliore: 0.007).

| modello | iperparametro | migliore macro-F1 CV per valore | ampiezza | dev. std della migliore | conta? |
|---|---|---|---|---|---|
| Logistic Regression | rappresentazione | BoW: 0.7505, TF-IDF: 0.7782 | 0.0277 | 0.0129 | si' |
| Logistic Regression | min_df | 5: 0.7782, 10: 0.7772, 20: 0.7740 | 0.0042 | 0.0129 | entro il rumore |
| Logistic Regression | max_df | 0.5: 0.7774, 0.7: 0.7782, 1.0: 0.7782 | 0.0008 | 0.0129 | entro il rumore |
| Logistic Regression | C | 1e-05: 0.7455, 0.0001: 0.7782, 0.001: 0.7743, 0.01: 0.7614, 0.1: 0.7375, 1.0: 0.7206, 10.0: 0.7240, 100.0: 0.7432 | 0.0576 | 0.0129 | si' |
| Logistic Regression | class_weight | balanced: 0.7782, nessuno: 0.7432 | 0.035 | 0.0129 | si' |
| Linear SVM | rappresentazione | BoW: 0.7415, TF-IDF: 0.7767 | 0.0352 | 0.0103 | si' |
| Linear SVM | min_df | 5: 0.7762, 10: 0.7767, 20: 0.7722 | 0.0045 | 0.0103 | entro il rumore |
| Linear SVM | max_df | 0.5: 0.7745, 0.7: 0.7767, 1.0: 0.7762 | 0.0022 | 0.0103 | entro il rumore |
| Linear SVM | C | 1e-06: 0.7543, 1e-05: 0.7767, 0.0001: 0.7681, 0.001: 0.7470, 0.01: 0.7223, 0.1: 0.7023, 1.0: 0.6874 | 0.0893 | 0.0103 | si' |
| Linear SVM | class_weight | balanced: 0.7767, nessuno: 0.7303 | 0.0464 | 0.0103 | si' |
| kNN | rappresentazione | BoW: 0.7083, TF-IDF: 0.7462 | 0.0379 | 0.0073 | si' |
| kNN | min_df | 5: 0.7462, 10: 0.7459, 20: 0.7404 | 0.0058 | 0.0073 | entro il rumore |
| kNN | n_neighbors | 11: 0.7089, 21: 0.7200, 51: 0.7462, 101: 0.7243, 201: 0.5823 | 0.1639 | 0.0073 | si' |
| kNN | metric | cosine: 0.7462, euclidean: 0.5841 | 0.1621 | 0.0073 | si' |
| kNN | weights | distance: 0.7459, uniform: 0.7462 | 0.0003 | 0.0073 | entro il rumore |

Peso delle classi (migliore macro-F1 CV con e senza `class_weight = balanced`):

| modello | balanced | nessuno |
|---|---|---|
| Linear SVM | 0.7767 | 0.7303 |
| Logistic Regression | 0.7782 | 0.7432 |

Heatmap: `figures/tuning_heatmap_logistic_regression.png`, `figures/tuning_heatmap_linear_svm.png`,
`figures/tuning_heatmap_knn.png` (macro-F1 per due iperparametri, gli altri fissati al valore migliore).

## Scelta
Regola: tra le configurazioni con macro-F1 di validazione entro una deviazione standard dalla migliore
(da questa non si distinguono [S7, p. 41]), per ogni modello la più semplice (C più piccolo, k più grande, poi
vocabolario più piccolo); tra queste, quella con la macro-F1 di validazione più alta. Il tempo di training non
entra nella scelta; il costo delle candidate, misurato a parte senza concorrenza, è in `report_s2_2_verifiche.md`
(sezione B). La dev. std tra i fold, e quindi la soglia, dipende dalla partizione in fold: la sezione C dello stesso
report ripete la CV con altre partizioni e dice se la scelta regge. Candidate:
`tables/tuning_candidate_entro_1std.csv` (32 configurazioni).

**Pipeline scelta: Logistic Regression con TF-IDF** — macro-F1 CV 0.7740 ± 0.0087.
Parametri: `{'bow__max_df': 0.5, 'bow__min_df': 20, 'modello__C': 0.0001, 'modello__class_weight': 'balanced', 'tfidf': 'TF-IDF'}`

## Valutazione finale sul test
| pipeline | macro-F1 training | macro-F1 test | macro-F1 test IC95 | accuracy test | F1 femminile test | tempo training [s] | converge |
|---|---|---|---|---|---|---|---|
| Logistic Regression (TF-IDF) — SCELTA | 0.8502 | 0.8067 | 0.779–0.834 | 0.852 | 0.7132 | 3.05 | si' |
| Linear SVM (TF-IDF) — informativo | 0.8535 | 0.78 | 0.751–0.807 | 0.815 | 0.6922 | 2.97 | si' |
| kNN (TF-IDF) — informativo | 0.7612 | 0.7743 | 0.745–0.804 | 0.82 | 0.6727 | 2.93 | — |

IC95: intervallo bootstrap al 95% della macro-F1, ricampionando gli utenti di test (da verificare con il materiale
del corso). Le righe "informativo" sono state valutate dopo la scelta (modelli già riaddestrati dalla grid
search: il loro tempo di training è quello del riaddestramento finale della grid search, `refit_time_`).


Con i parametri di default la stessa combinazione aveva macro-F1 test 0.740 (punto 2.2a). Il guadagno rispetto ai default combina più fattori scelti insieme (C, peso delle classi, soglie del
vocabolario): la tabella "Come varia la prestazione" dice quali contano davvero.

Confusion matrix della pipeline scelta (test):

|  | pred. maschile | pred. femminile |
|---|---|---|
| vero maschile | 668 | 62 |
| vero femminile | 86 | 184 |

```
              precision    recall  f1-score   support

    maschile      0.886     0.915     0.900       730
   femminile      0.748     0.681     0.713       270

    accuracy                          0.852      1000
   macro avg      0.817     0.798     0.807      1000
weighted avg      0.849     0.852     0.850      1000

```
