# ML4N Project 7 — Sezione 2.1: preparazione del dataset

## Dati
- Utenti: 5,000; autori duplicati: 0; etichette non valide: 0.
- Utenti con documento vuoto dopo il preprocessing: 8 (avevano solo commenti senza token, report 1.2).
- Feature usata: solo il testo aggregato per utente (`doc`). `author` è usato solo come chiave, come richiesto dalla traccia.

## Split stratificato (80% / 20%, random_state = 42)
Lo split è per **utente** (un utente sta tutto in training o tutto nel test) e **stratificato** per genere, così le
due classi (sbilanciate) hanno la stessa proporzione nei due insiemi ("class-ratio preserving splitting",
7_ModelValidationSelection [S7, p. 47]). Il 20% di test è la quota usuale del corso; il seme fisso rende lo split
riproducibile. Il test set non entra in nessuna scelta dei punti 2.2–2.3: si usa solo per la valutazione finale.

| insieme | utenti | maschile (0) | femminile (1) | quota femminile [%] | commenti (mediana) | token (mediana) | documenti vuoti |
|---|---|---|---|---|---|---|---|
| training | 4000 | 2921 | 1079 | 26.98 | 16 | 194 | 6 |
| test | 1000 | 730 | 270 | 27 | 16 | 197 | 2 |

Grafico: `figures/composizione_train_test.png`. Tabella: `tables/composizione_train_test.csv`.

Utenti per fascia di commenti (servirà al punto 2.2d):

| fascia_commenti | training - maschile | training - femminile | test - maschile | test - femminile | test - totale |
|---|---|---|---|---|---|
| 1-5 | 767 | 348 | 211 | 80 | 291 |
| 6-20 | 786 | 298 | 187 | 83 | 270 |
| 21-100 | 922 | 286 | 244 | 72 | 316 |
| >100 | 446 | 147 | 88 | 35 | 123 |

## Baseline: predice sempre la classe maggioritaria
| insieme | accuracy | F1 maschile | F1 femminile | macro-F1 |
|---|---|---|---|---|
| training | 0.7302 | 0.8441 | 0 | 0.422 |
| test | 0.73 | 0.8439 | 0 | 0.422 |

È il riferimento minimo per tutti i modelli [S8]: con le classi sbilanciate l'accuracy della baseline è alta, ma la
macro-F1 (media delle F1 delle due classi) è bassa, perché la classe femminile non viene mai predetta. Per questo
nella Sezione 2 si confronta la macro-F1. Tabelle: `tables/baseline_metriche.csv`, `tables/baseline_confusion_*.csv`.

## Vettorizzazione addestrata solo sul training (MIN_DF = 10, MAX_DF = 0.7)
Vocabolario, soglie e idf sono stimati sui soli utenti di training, dentro una Pipeline (`comune.crea_pipeline`):
con le soglie calcolate su tutti gli utenti, il vocabolario conterrebbe parole scelte anche guardando il test
("Never train on validation", [S7, p. 34]).

| misura | valore |
|---|---|
| parole nel vocabolario (fit sul training) | 12,272 |
| parole nel vocabolario se fit su tutti i 5.000 utenti | 13,509 |
| parole che entrerebbero nel vocabolario solo grazie agli utenti di test (leakage evitato) | 1,237 |
| parole del vocabolario di training assenti nel fit su tutti | 0 |
| token del test esclusi perche' troppo comuni (just, like) [%] | 2.5 |
| token del test fuori vocabolario perche' rari o mai visti nel training [%] | 5.0 |
| matrice di training (utenti x parole) | 4,000 x 12,272 |
| matrice di test (utenti x parole) | 1,000 x 12,272 |
| sparsita' training / test [%] | 97.34 / 97.64 |
| utenti con vettore vuoto dopo le soglie, training / test | 14 / 2 |
| idf calcolato su (utenti di training) | 4,000 |
| idf min / max | 0.48 / 5.99 |

Gli utenti con vettore vuoto (14 / 2) sono più dei documenti vuoti: oltre a chi non ha token, ci sono utenti che
usano solo parole tolte dalle soglie (troppo rare o troppo comuni). Un modello lineare li classifica con la sola
intercetta, cioè di solito come classe maggioritaria. Tabella: `tables/vettorizzazione_solo_training.csv`.
