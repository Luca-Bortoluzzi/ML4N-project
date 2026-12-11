# ML4N Project 7 — Sezione 2.2b: overfitting e underfitting

## Risposta
- **Logistic Regression** (TF-IDF): **overfitting** (varianza): con tutti gli utenti di training la macro-F1 è 0.997 sul training e 0.716 in validazione (divario 0.280).
  - Learning curve: la validazione passa da 0.641 con 320 utenti a 0.716 con 3,200; l'ultimo passo aggiunge +0.004 (dev. std tra i fold 0.025). La crescita è ormai dentro la variabilità tra i fold: più dati aiuterebbero poco.
  - Validation curve: al default (C = 1) training 0.997, validazione 0.717; il massimo della validazione è 0.739 a 100 (sul bordo della griglia). Valori entro una dev. std dal massimo: 0.01, 0.1, 10, 100: tra questi la differenza non è distinguibile dal rumore.
- **Linear SVM** (BoW): **overfitting** (varianza): con tutti gli utenti di training la macro-F1 è 0.998 sul training e 0.677 in validazione (divario 0.321).
  - Learning curve: la validazione passa da 0.602 con 320 utenti a 0.677 con 3,200; l'ultimo passo aggiunge +0.002 (dev. std tra i fold 0.018). La crescita è ormai dentro la variabilità tra i fold: più dati aiuterebbero poco.
  - Validation curve: al default (C = 1) training 0.998, validazione 0.677; il massimo della validazione è 0.711 a 0.01. Valori entro una dev. std dal massimo: 0.01: tra questi la differenza non è distinguibile dal rumore.
- **kNN** (BoW): **underfitting** (bias): training 0.706 e validazione 0.597 sono bassi e vicini (divario 0.109).
  - Learning curve: la validazione passa da 0.535 con 320 utenti a 0.597 con 3,200; l'ultimo passo aggiunge +0.002 (dev. std tra i fold 0.010). La crescita è ormai dentro la variabilità tra i fold: più dati aiuterebbero poco.
  - Validation curve: al default (n_neighbors = 5) training 0.707, validazione 0.592; il massimo della validazione è 0.592 a 5. Valori entro una dev. std dal massimo: 21, 11, 5, 3: tra questi la differenza non è distinguibile dal rumore.

**Perché.** Con circa 12.000 parole per 4.000 utenti un modello lineare ha abbastanza parametri per separare perfettamente il training (divario training–test dei default fino a 0.301), imparando anche parole di singoli utenti: è varianza dovuta a un modello grande rispetto ai dati [S7, pp. 31–32]. Riducendo C (più regolarizzazione) il training scende e il divario si chiude; con C troppo piccolo scendono entrambi (underfitting). Il kNN invece resta basso anche sul training: in migliaia di dimensioni, con vettori non normalizzati, la distanza euclidea misura soprattutto quanto scrive un utente (maledizione della dimensionalità [S3, p. 46]), e più vicini o più dati non bastano.

**Come intervenire** (applicato nel 2.2c, scegliendo in cross-validation): più regolarizzazione (C piccolo) per i modelli lineari; meno feature (min_df più alto, max_df più basso); peso bilanciato delle classi, per non sacrificare la classe minoritaria (le curve qui usano i default, class_weight = None); per il kNN una distanza che ignori la lunghezza dei vettori (coseno). Più dati aiuterebbero dove la learning curve sale ancora, ma il dataset è fisso.

## 1. Divario tra training e test (parametri di default, punto 2.2a)
| modello | rappresentazione | training | test | divario (training - test) |
|---|---|---|---|---|
| Logistic Regression | BoW | 0.968 | 0.737 | 0.231 |
| Logistic Regression | TF-IDF | 0.996 | 0.74 | 0.257 |
| Linear SVM | BoW | 0.998 | 0.715 | 0.283 |
| Linear SVM | TF-IDF | 0.999 | 0.697 | 0.301 |
| kNN | BoW | 0.709 | 0.589 | 0.12 |
| kNN | TF-IDF | 0.704 | 0.608 | 0.096 |

## 2. Rappresentazione usata nelle curve (scelta in CV sul training)
| modello | rappresentazione | macro-F1 CV | dev. std CV | usata per le curve |
|---|---|---|---|---|
| Logistic Regression | BoW | 0.7132 | 0.0133 |  |
| Logistic Regression | TF-IDF | 0.717 | 0.0244 | si' |
| Linear SVM | BoW | 0.6772 | 0.0181 | si' |
| Linear SVM | TF-IDF | 0.6662 | 0.0123 |  |
| kNN | BoW | 0.5923 | 0.0146 | si' |
| kNN | TF-IDF | 0.572 | 0.0091 |  |

## 3. Learning curve (CV a 5 fold sui 4.000 utenti di training)
| modello | rappresentazione | utenti (min) | macro-F1 val. (min) | utenti (max) | macro-F1 val. (max) | macro-F1 training (max) |
|---|---|---|---|---|---|---|
| Logistic Regression | TF-IDF | 320 | 0.6414 | 3200 | 0.7164 | 0.9967 |
| Linear SVM | BoW | 320 | 0.602 | 3200 | 0.6772 | 0.998 |
| kNN | BoW | 320 | 0.5347 | 3200 | 0.5971 | 0.7063 |

Tabella completa: `tables/learning_curve.csv`; grafico: `figures/learning_curve.png` (bande: ±1 dev. std tra i fold).

## 4. Validation curve
Modelli di default (class_weight = None), con max_iter alto: i valori ottimi di C qui non coincidono con quelli del
2.2c, dove la griglia include anche class_weight = balanced e le soglie del vocabolario.

| modello | rappresentazione | parametro | valore | macro-F1 training | macro-F1 validazione | dev. std validazione | divario |
|---|---|---|---|---|---|---|---|
| Logistic Regression | TF-IDF | C | 0.0001 | 0.6311 | 0.5708 | 0.0091 | 0.0604 |
| Logistic Regression | TF-IDF | C | 0.001 | 0.7974 | 0.6669 | 0.0136 | 0.1305 |
| Logistic Regression | TF-IDF | C | 0.01 | 0.921 | 0.7294 | 0.0075 | 0.1916 |
| Logistic Regression | TF-IDF | C | 0.1 | 0.9837 | 0.7295 | 0.022 | 0.2542 |
| Logistic Regression | TF-IDF | C | 1 | 0.9967 | 0.717 | 0.0244 | 0.2796 |
| Logistic Regression | TF-IDF | C | 10 | 0.9983 | 0.7233 | 0.0173 | 0.2751 |
| Logistic Regression | TF-IDF | C | 100 | 0.9988 | 0.739 | 0.0185 | 0.2598 |
| Linear SVM | BoW | C | 1e-05 | 0.6816 | 0.6494 | 0.0236 | 0.0323 |
| Linear SVM | BoW | C | 0.0001 | 0.7333 | 0.6632 | 0.0176 | 0.0701 |
| Linear SVM | BoW | C | 0.001 | 0.8224 | 0.6945 | 0.0174 | 0.1279 |
| Linear SVM | BoW | C | 0.01 | 0.9247 | 0.7111 | 0.0077 | 0.2137 |
| Linear SVM | BoW | C | 0.1 | 0.9846 | 0.7013 | 0.0171 | 0.2833 |
| Linear SVM | BoW | C | 1 | 0.998 | 0.6772 | 0.0181 | 0.3208 |
| Linear SVM | BoW | C | 10 | 0.9992 | 0.6732 | 0.0179 | 0.326 |
| kNN | BoW | n_neighbors | 201 | 0.4223 | 0.422 | 0.0002 | 0.0002 |
| kNN | BoW | n_neighbors | 101 | 0.4626 | 0.4624 | 0.0167 | 0.0002 |
| kNN | BoW | n_neighbors | 51 | 0.5302 | 0.5239 | 0.0262 | 0.0063 |
| kNN | BoW | n_neighbors | 21 | 0.608 | 0.5787 | 0.0185 | 0.0292 |
| kNN | BoW | n_neighbors | 11 | 0.6419 | 0.5829 | 0.0174 | 0.059 |
| kNN | BoW | n_neighbors | 5 | 0.7073 | 0.5923 | 0.0146 | 0.115 |
| kNN | BoW | n_neighbors | 3 | 0.7766 | 0.592 | 0.009 | 0.1846 |
| kNN | BoW | n_neighbors | 1 | 0.9975 | 0.558 | 0.0029 | 0.4395 |

Grafico: `figures/validation_curve.png`.

Convergenza al valore più complesso della griglia (il caso più lento):

| modello | valore piu' complesso | max_iter | iterazioni | converge |
|---|---|---|---|---|
| Logistic Regression | 100 | 3000 | 113 | si' |
| Linear SVM | 10 | 5000 | 647 | si' |
