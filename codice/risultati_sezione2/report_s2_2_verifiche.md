# ML4N Project 7 — Sezione 2.2: verifiche di convergenza e tempi (punti 2.2a e 2.2c)

Queste verifiche non cambiano la pipeline scelta nel 2.2c.

## A. Logistic Regression di default: convergenza
Il risultato richiesto dal punto 2.2a resta quello con i default (max_iter = 100). Qui la stessa
configurazione con max_iter = 10,000 [S9, p. 22: criterio di arresto].

| rappresentazione | max_iter | iterazioni usate | converge | macro-F1 training | macro-F1 test | tempo training [s] |
|---|---|---|---|---|---|---|
| BoW | 100 | 100 | no | 0.9684 | 0.7372 | 35.19 |
| BoW | 10000 | 225 | si' | 0.9823 | 0.7407 | 76.92 |
| TF-IDF | 100 | 100 | no | 0.9965 | 0.74 | 35.66 |
| TF-IDF | 10000 | 141 | si' | 0.9968 | 0.7311 | 50.52 |

**Conclusione.** Con max_iter = 100 sul test: BoW 0.7372, TF-IDF 0.7400; a convergenza: BoW 0.7407, TF-IDF 0.7311. La classifica delle rappresentazioni si inverte (TF-IDF prima, BoW dopo): il confronto BoW / TF-IDF della Logistic Regression di default nel 2.2a dipende da dove si ferma l'ottimizzatore e non va letto come un risultato sulle rappresentazioni.

## B. Configurazioni candidate: costo misurato da sole e convergenza
Configurazioni entro una deviazione standard dalla migliore, più la migliore di ogni modello (pipeline salvate dal
2.2c). Ognuna è riaddestrata 5 volte da sola sui 4,000 utenti di training, con un solo thread
BLAS/OpenMP; vettorizzazione e modello misurati separatamente. I tempi riportati sono il minimo sulle ripetizioni
(il rumore del cluster condiviso può solo allungare una misura); per il modello ci sono anche mediana e dev. std,
e "misura stabile" = NO se la dev. std supera il 25% della mediana. La predizione è misurata
sugli stessi utenti di training.

| ruolo | modello | rappresentazione | min_df | max_df | C | class_weight | n_neighbors | metric | weights | macro-F1 validazione | dev. std validazione | vettorizzazione [s] | solo modello [s] | solo modello, mediana [s] | solo modello, dev. std [s] | misura stabile | predizione 4.000 utenti [s] | iterazioni | converge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| piu' semplice del modello | Linear SVM | TF-IDF | 20 | 0.5 | 1e-05 | balanced | — | — | — | 0.771 | 0.0099 | 2.796 | 0.063 | 0.071 | 0.007 | si' | 2.35 | 20 | si' |
| candidata | Linear SVM | TF-IDF | 20 | 0.7 | 1e-05 | balanced | — | — | — | 0.7722 | 0.0103 | 2.8 | 0.073 | 0.074 | 0.002 | si' | 2.352 | 23 | si' |
| candidata | Linear SVM | TF-IDF | 20 | 1.0 | 1e-05 | balanced | — | — | — | 0.7718 | 0.0104 | 2.796 | 0.074 | 0.077 | 0.006 | si' | 2.334 | 23 | si' |
| candidata | Linear SVM | TF-IDF | 10 | 0.5 | 1e-05 | balanced | — | — | — | 0.7731 | 0.0131 | 2.799 | 0.063 | 0.065 | 0.006 | si' | 2.37 | 19 | si' |
| candidata + migliore del modello | Linear SVM | TF-IDF | 10 | 0.7 | 1e-05 | balanced | — | — | — | 0.7767 | 0.0103 | 2.799 | 0.073 | 0.076 | 0.005 | si' | 2.358 | 21 | si' |
| candidata | Linear SVM | TF-IDF | 10 | 1.0 | 1e-05 | balanced | — | — | — | 0.7751 | 0.0118 | 2.815 | 0.075 | 0.077 | 0.007 | si' | 2.365 | 22 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 0.5 | 1e-05 | balanced | — | — | — | 0.7745 | 0.0128 | 2.812 | 0.065 | 0.066 | 0.001 | si' | 2.395 | 19 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 0.7 | 1e-05 | balanced | — | — | — | 0.7755 | 0.0113 | 2.827 | 0.07 | 0.072 | 0.007 | si' | 2.392 | 20 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 1.0 | 1e-05 | balanced | — | — | — | 0.7762 | 0.0111 | 2.828 | 0.071 | 0.072 | 0.008 | si' | 2.369 | 20 | si' |
| candidata | Linear SVM | TF-IDF | 10 | 0.5 | 0.0001 | balanced | — | — | — | 0.7653 | 0.009 | 2.792 | 0.062 | 0.063 | 0.006 | si' | 2.369 | 26 | si' |
| candidata | Linear SVM | TF-IDF | 10 | 0.7 | 0.0001 | balanced | — | — | — | 0.7656 | 0.0087 | 2.799 | 0.067 | 0.067 | 0.006 | si' | 2.358 | 28 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 0.5 | 0.0001 | balanced | — | — | — | 0.7681 | 0.0115 | 2.814 | 0.062 | 0.063 | 0.001 | si' | 2.395 | 25 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 0.7 | 0.0001 | balanced | — | — | — | 0.7676 | 0.0073 | 2.825 | 0.067 | 0.069 | 0.006 | si' | 2.382 | 27 | si' |
| candidata | Linear SVM | TF-IDF | 5 | 1.0 | 0.0001 | balanced | — | — | — | 0.7666 | 0.0071 | 2.822 | 0.067 | 0.069 | 0.006 | si' | 2.371 | 27 | si' |
| scelta nel 2.2c | Logistic Regression | TF-IDF | 20 | 0.5 | 0.0001 | balanced | — | — | — | 0.774 | 0.0087 | 2.773 | 0.23 | 0.232 | 0.001 | si' | 2.347 | 36 | si' |
| candidata | Logistic Regression | TF-IDF | 20 | 0.7 | 0.0001 | balanced | — | — | — | 0.7717 | 0.0081 | 2.789 | 0.276 | 0.279 | 0.002 | si' | 2.337 | 44 | si' |
| candidata | Logistic Regression | TF-IDF | 20 | 1.0 | 0.0001 | balanced | — | — | — | 0.7727 | 0.0084 | 2.779 | 0.262 | 0.263 | 0.001 | si' | 2.326 | 40 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 0.5 | 0.0001 | balanced | — | — | — | 0.7762 | 0.0098 | 2.792 | 0.274 | 0.275 | 0.002 | si' | 2.371 | 37 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 0.7 | 0.0001 | balanced | — | — | — | 0.7772 | 0.0108 | 2.803 | 0.312 | 0.314 | 0.002 | si' | 2.358 | 44 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 1.0 | 0.0001 | balanced | — | — | — | 0.7763 | 0.0111 | 2.792 | 0.31 | 0.311 | 0.002 | si' | 2.351 | 43 | si' |
| candidata | Logistic Regression | TF-IDF | 5 | 0.5 | 0.0001 | balanced | — | — | — | 0.7774 | 0.012 | 2.89 | 0.329 | 0.333 | 0.003 | si' | 2.407 | 39 | si' |
| candidata + migliore del modello | Logistic Regression | TF-IDF | 5 | 0.7 | 0.0001 | balanced | — | — | — | 0.7782 | 0.0131 | 2.846 | 0.348 | 0.356 | 0.004 | si' | 2.416 | 44 | si' |
| candidata | Logistic Regression | TF-IDF | 5 | 1.0 | 0.0001 | balanced | — | — | — | 0.7782 | 0.0129 | 2.911 | 0.371 | 0.373 | 0.002 | si' | 2.434 | 45 | si' |
| candidata | Logistic Regression | TF-IDF | 20 | 0.5 | 0.001 | balanced | — | — | — | 0.767 | 0.0073 | 2.806 | 0.424 | 0.432 | 0.005 | si' | 2.352 | 55 | si' |
| candidata | Logistic Regression | TF-IDF | 20 | 0.7 | 0.001 | balanced | — | — | — | 0.7652 | 0.0088 | 2.798 | 0.396 | 0.403 | 0.005 | si' | 2.35 | 58 | si' |
| candidata | Logistic Regression | TF-IDF | 20 | 1.0 | 0.001 | balanced | — | — | — | 0.7657 | 0.0081 | 2.795 | 0.391 | 0.396 | 0.007 | si' | 2.343 | 64 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 0.5 | 0.001 | balanced | — | — | — | 0.7715 | 0.0089 | 2.805 | 0.505 | 0.517 | 0.006 | si' | 2.383 | 62 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 0.7 | 0.001 | balanced | — | — | — | 0.7738 | 0.011 | 2.812 | 0.46 | 0.471 | 0.007 | si' | 2.374 | 65 | si' |
| candidata | Logistic Regression | TF-IDF | 10 | 1.0 | 0.001 | balanced | — | — | — | 0.7733 | 0.01 | 2.818 | 0.454 | 0.46 | 0.003 | si' | 2.413 | 59 | si' |
| candidata | Logistic Regression | TF-IDF | 5 | 0.5 | 0.001 | balanced | — | — | — | 0.7742 | 0.01 | 2.819 | 0.46 | 0.462 | 0.003 | si' | 2.448 | 54 | si' |
| candidata | Logistic Regression | TF-IDF | 5 | 0.7 | 0.001 | balanced | — | — | — | 0.7736 | 0.0101 | 2.832 | 0.533 | 0.542 | 0.008 | si' | 2.395 | 61 | si' |
| candidata | Logistic Regression | TF-IDF | 5 | 1.0 | 0.001 | balanced | — | — | — | 0.7743 | 0.011 | 2.862 | 0.526 | 0.534 | 0.004 | si' | 2.386 | 65 | si' |
| migliore del modello | kNN | TF-IDF | 5 | 0.7 | — | — | 51 | cosine | uniform | 0.7462 | 0.0073 | 2.854 | 0.006 | 0.008 | 0.002 | si' | 3.566 | — | — |

**Conclusione.** Tra le candidate lineari il solo addestramento del modello (tempo minimo su 5 ripetizioni) va da 0.062 a 0.533 s (dev. std tra le ripetizioni fino a 0.008 s), mentre la vettorizzazione, comune a tutte, richiede 2.81 s. Le differenze di costo sono piccole rispetto al totale e alla variabilità di misura: il tempo non distingue le candidate, ed è giusto che non entri nella scelta del 2.2c. Il kNN non addestra quasi nulla (0.006 s) ma paga in predizione (3.57 s per 4.000 utenti, contro 2.37 s dei modelli lineari).

Configurazioni che non convergono: 0.

## C. Stabilità della cross-validation rispetto alla partizione in fold
La configurazione scelta nel 2.2c e la migliore di ogni modello, rivalutate con la stessa 5-fold stratificata
(7_ModelValidationSelection) su 5 partizioni diverse dei soli utenti di training (semi
42–46; 42 è la partizione del 2.2c). Ripetere la k-fold con partizioni diverse:
da verificare con il materiale del corso.

| ruolo | modello | rappresentazione | macro-F1 CV media | dev. std della media tra le partizioni | macro-F1 CV min | macro-F1 CV max | dev. std tra i fold, min | dev. std tra i fold, max |
|---|---|---|---|---|---|---|---|---|
| scelta nel 2.2c | Logistic Regression | TF-IDF | 0.7745 | 0.0054 | 0.769 | 0.7826 | 0.0087 | 0.0198 |
| migliore del modello | Logistic Regression | TF-IDF | 0.7781 | 0.0059 | 0.7713 | 0.7873 | 0.0116 | 0.0222 |
| migliore del modello | Linear SVM | TF-IDF | 0.7723 | 0.0055 | 0.7669 | 0.7792 | 0.0101 | 0.015 |
| migliore del modello | kNN | TF-IDF | 0.7465 | 0.0026 | 0.7427 | 0.7499 | 0.0038 | 0.0144 |

Per ogni partizione, la scelta del 2.2c rispetto alla migliore assoluta del 2.2c (stessi fold):

| seme partizione | migliore del 2.2c | dev. std della migliore | soglia (migliore - 1 dev. std) | scelta del 2.2c | scelta - migliore | scelta entro la soglia |
|---|---|---|---|---|---|---|
| 42 | 0.7782 | 0.0131 | 0.7651 | 0.774 | -0.0042 | si' |
| 43 | 0.778 | 0.0222 | 0.7558 | 0.7767 | -0.0013 | si' |
| 44 | 0.7713 | 0.0158 | 0.7555 | 0.769 | -0.0023 | si' |
| 45 | 0.7756 | 0.0116 | 0.764 | 0.7704 | -0.0052 | si' |
| 46 | 0.7873 | 0.0123 | 0.775 | 0.7826 | -0.0047 | si' |

**Conclusione.** Cambiando solo la partizione in fold, la dev. std tra i fold delle stesse configurazioni va da 0.0038 a 0.0222, e la macro-F1 CV media di una configurazione si sposta fino a 0.0059 (dev. std tra le 5 partizioni). La soglia "entro 1 dev. std" del 2.2c e i giudizi "entro il rumore" dipendono quindi dalla partizione: differenze di qualche millesimo tra configurazioni non sono una classifica. Sulla stessa partizione la scelta del 2.2c dista dalla migliore -0.0035 in media (da -0.0052 a -0.0013) ed è entro la soglia in 5 partizioni su 5. La scelta della configurazione più semplice regge al cambio di partizione.

Tabelle: `tables/verifica_partizioni_cv.csv` (ogni partizione), `tables/verifica_partizioni_riassunto.csv`,
`tables/verifica_partizioni_soglia.csv`.
