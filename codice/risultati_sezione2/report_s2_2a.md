# ML4N Project 7 — Sezione 2.2a: modelli con parametri di default

Training sui 4,000 utenti di training, valutazione su training e test (1,000 utenti). Baseline (sempre
"maschile") sul test: macro-F1 0.422, accuracy 0.730.
Modelli: Logistic Regression (loss logistica), Linear SVM (squared hinge loss) e kNN [S6; S10, pp. 25, 63–64; lab_5, lab_6].

## Sintesi
| modello | rappresentazione | accuracy training | accuracy test | macro-F1 training | macro-F1 test | macro-F1 IC95 basso | macro-F1 IC95 alto |
|---|---|---|---|---|---|---|---|
| Logistic Regression | BoW | 0.976 | 0.797 | 0.968 | 0.737 | 0.704 | 0.768 |
| Logistic Regression | TF-IDF | 0.997 | 0.796 | 0.996 | 0.74 | 0.71 | 0.77 |
| Linear SVM | BoW | 0.998 | 0.766 | 0.998 | 0.715 | 0.683 | 0.745 |
| Linear SVM | TF-IDF | 0.999 | 0.747 | 0.999 | 0.697 | 0.667 | 0.729 |
| kNN | BoW | 0.801 | 0.713 | 0.709 | 0.589 | 0.556 | 0.621 |
| kNN | TF-IDF | 0.799 | 0.73 | 0.704 | 0.608 | 0.573 | 0.64 |

IC95: intervallo bootstrap al 95% della macro-F1 sul test (1.000 ricampionamenti degli utenti di test;
da verificare con il materiale del corso). Grafico: `figures/macro_f1_default_train_test.png`.

## Conclusioni
- **Migliore sul test: Logistic Regression con TF-IDF**, macro-F1 0.740 (IC95 0.710–0.770), contro 0.422 della baseline.
- La differenza con Logistic Regression BoW (0.737), Linear SVM BoW (0.715) è dentro l'intervallo bootstrap della migliore: con 1.000 utenti di test queste combinazioni non sono distinguibili, e la classifica tra loro non va letta come un risultato.
- Logistic Regression: TF-IDF 0.740, BoW 0.737 sul test; macro-F1 di training 0.997 / 0.968.
- Linear SVM: TF-IDF 0.697, BoW 0.715 sul test; macro-F1 di training 0.999 / 0.998.
- kNN: TF-IDF 0.608, BoW 0.589 sul test; macro-F1 di training 0.704 / 0.709.
- Non convergono con i default: Logistic Regression BoW, Logistic Regression TF-IDF. Il loro risultato dipende da dove si è fermato l'ottimizzatore: `report_s2_2_verifiche.md` ripete la stessa configurazione fino a convergenza e mostra se la classifica cambia.
- I modelli lineari arrivano quasi a 1 sul training (almeno 0.968) e perdono molto sul test: overfitting. Il kNN resta basso già sul training (al più 0.709): underfitting, perché con vettori non normalizzati la distanza euclidea misura soprattutto quanto scrive un utente. Diagnosi e prove nel punto 2.2b; i rimedi (regolarizzazione, peso delle classi, distanza coseno) nel 2.2c.
- Con i default la TF-IDF delle slide, non normalizzata, ha valori più grandi della BoW: a parità di C la regolarizzazione pesa meno, e per la Linear SVM questo può peggiorare il test. Il confronto tra rappresentazioni va fatto dopo il tuning (2.2c), non con i default.

## Metriche complete
| modello | rappresentazione | insieme | accuracy | precision femminile | recall femminile | F1 maschile | F1 femminile | macro-F1 | macro-F1 IC95 basso | macro-F1 IC95 alto | convergenza |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | BoW | training | 0.9758 | 0.997 | 0.9129 | 0.9837 | 0.9531 | 0.9684 | — | — | NO (ConvergenceWarning) |
| Logistic Regression | BoW | test | 0.797 | 0.6324 | 0.5926 | 0.8626 | 0.6119 | 0.7372 | 0.704 | 0.768 | NO (ConvergenceWarning) |
| Logistic Regression | TF-IDF | training | 0.9972 | 1 | 0.9898 | 0.9981 | 0.9949 | 0.9965 | — | — | NO (ConvergenceWarning) |
| Logistic Regression | TF-IDF | test | 0.796 | 0.6241 | 0.6148 | 0.8607 | 0.6194 | 0.74 | 0.71 | 0.77 | NO (ConvergenceWarning) |
| Linear SVM | BoW | training | 0.9982 | 1 | 0.9935 | 0.9988 | 0.9967 | 0.9978 | — | — | si |
| Linear SVM | BoW | test | 0.766 | 0.5588 | 0.6333 | 0.8357 | 0.5938 | 0.7147 | 0.683 | 0.745 | si |
| Linear SVM | TF-IDF | training | 0.999 | 1 | 0.9963 | 0.9993 | 0.9981 | 0.9987 | — | — | si |
| Linear SVM | TF-IDF | test | 0.747 | 0.5262 | 0.6333 | 0.8199 | 0.5748 | 0.6974 | 0.667 | 0.729 | si |
| kNN | BoW | training | 0.8007 | 0.7092 | 0.443 | 0.8724 | 0.5454 | 0.7089 | — | — | si |
| kNN | BoW | test | 0.713 | 0.453 | 0.3037 | 0.8147 | 0.3636 | 0.5892 | 0.556 | 0.621 | si |
| kNN | TF-IDF | training | 0.799 | 0.7106 | 0.43 | 0.8717 | 0.5358 | 0.7038 | — | — | si |
| kNN | TF-IDF | test | 0.73 | 0.5 | 0.3185 | 0.8267 | 0.3891 | 0.6079 | 0.573 | 0.64 | si |

## Tempi di training e convergenza
| modello | rappresentazione | tempo training [s] | convergenza |
|---|---|---|---|
| Logistic Regression | BoW | 46.53 | NO (ConvergenceWarning) |
| Logistic Regression | TF-IDF | 60.76 | NO (ConvergenceWarning) |
| Linear SVM | BoW | 3.48 | si |
| Linear SVM | TF-IDF | 3.07 | si |
| kNN | BoW | 10.15 | si |
| kNN | TF-IDF | 3.08 | si |

Il tempo è quello dell'addestramento sul training (vettorizzazione compresa), misurato una volta in questo script:
`report_s2_2_verifiche.md` lo rimisura in condizioni controllate.

Confusion matrix e classification report di ogni combinazione: `classification_reports_default.txt` e
`figures/confusion_default_training.png`, `figures/confusion_default_test.png`.
