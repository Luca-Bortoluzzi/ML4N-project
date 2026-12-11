# ML4N Project 7 — Sezione 2.3b: rimozione delle scorciatoie

## Cosa impara davvero il modello?
- **senza subreddit sbilanciati**: macro-F1 test (utenti comuni) 0.721, calo 0.090 rispetto a nessuna rimozione; in CV 0.697 ± 0.024 contro 0.774 ± 0.009.
- **senza commenti espliciti**: macro-F1 test (utenti comuni) 0.798, calo 0.013 rispetto a nessuna rimozione; in CV 0.769 ± 0.020 contro 0.774 ± 0.009.
- **senza entrambi**: macro-F1 test (utenti comuni) 0.694, calo 0.117 rispetto a nessuna rimozione; in CV 0.683 ± 0.024 contro 0.774 ± 0.009.
- Il controllo di **senza entrambi** (stessi commenti per utente tolti a caso, 10 sorteggi) dà 0.764 ± 0.007: la differenza con lo scenario, 0.070, supera la variabilità tra i sorteggi: è l'effetto delle scorciatoie, al netto della quantità di testo.
- Il controllo di **senza commenti espliciti** (stessi commenti per utente tolti a caso, 10 sorteggi) dà 0.811 ± 0.004: la differenza con lo scenario, 0.013, supera la variabilità tra i sorteggi: è l'effetto delle scorciatoie, al netto della quantità di testo.
- Senza entrambe le scorciatoie la macro-F1 resta 0.694, molto sopra la baseline (0.422): il modello usa le scorciatoie, ma impara anche altro dal modo di scrivere e dagli argomenti.
- nessuna rimozione: tra le 20 parole più pesanti per verso, `jon` (0.92) hanno metà o più delle occorrenze da **un solo utente** (colonna "quota 1 utente"): il modello impara anche singoli utenti molto attivi, non solo abitudini di genere.
- nessuna rimozione: restano tra le più pesanti parole che dichiarano un genere (`boyfriend`, `femal`, `guy`, `husband`, `man`, `woman`): le regole sui commenti espliciti le colgono solo in certe frasi, quindi la rimozione è parziale.
- senza entrambi: tra le 20 parole più pesanti per verso, `smile` (0.50), `jon` (0.93), `transmiss` (0.89) hanno metà o più delle occorrenze da **un solo utente** (colonna "quota 1 utente"): il modello impara anche singoli utenti molto attivi, non solo abitudini di genere.
- senza entrambi: restano tra le più pesanti parole che dichiarano un genere (`femal`, `gender`, `guy`, `man`, `woman`, `women`): le regole sui commenti espliciti le colgono solo in certe frasi, quindi la rimozione è parziale.

## 1. Subreddit sbilanciati (stimati sui soli utenti di training)
Due condizioni (dettagli e fonti nel docstring dello script):
- **effetto**, regola di Bayes con smoothing di Laplace: verso F se il subreddit da solo porta P(F|s) sopra 1/2,
  cioè LR = P(s|F)/P(s|M) > P(M)/P(F) = 2.707; verso M con la soglia simmetrica sugli odds, LR < 0.369;
- **evidenza**: l'intervallo di Wilson al 95% della quota di donne tra gli utenti del subreddit esclude la quota
  della popolazione di training (0.270), cioè la differenza non è spiegabile dal caso (da verificare con il
  materiale del corso);
- almeno 10 utenti di training.

Subreddit sbilanciati: 243 (65 verso F,
178 verso M); i loro commenti sono il 30.0% del totale.
Quanto toglierebbero criteri diversi (solo descrittivo):

| criterio | subreddit | verso F | verso M | quota commenti tolti [%] |
|---|---|---|---|---|
| solo regola di Bayes (criterio della prima versione) | 276 | 65 | 211 | 30.93 |
| regola di Bayes + intervallo di Wilson (usato) | 243 | 65 | 178 | 30.05 |
| estremi: P(F|s) < 0,05 o > 0,85, almeno 10 utenti | 52 | 17 | 35 | 7.19 |

Verso F (primi 15):
| subreddit | verso | utenti | femminili | quota F | Wilson basso | Wilson alto | LR | P(F|s) |
|---|---|---|---|---|---|---|---|---|
| TheGirlSurvivalGuide | femminile | 35 | 34 | 0.9714 | 0.8547 | 0.9949 | 47.3196 | 0.9459 |
| RedditLaqueristas | femminile | 33 | 32 | 0.9697 | 0.8468 | 0.9946 | 44.6156 | 0.9428 |
| ABraThatFits | femminile | 15 | 15 | 1 | 0.7961 | 1 | 43.2636 | 0.9411 |
| weddingplanning | femminile | 14 | 14 | 1 | 0.7847 | 1 | 40.5597 | 0.9374 |
| makeupexchange | femminile | 14 | 14 | 1 | 0.7847 | 1 | 40.5597 | 0.9374 |
| RandomActsofMakeup | femminile | 14 | 14 | 1 | 0.7847 | 1 | 40.5597 | 0.9374 |
| MakeupAddiction | femminile | 156 | 146 | 0.9359 | 0.886 | 0.9648 | 36.135 | 0.9303 |
| femalefashionadvice | femminile | 41 | 39 | 0.9512 | 0.8386 | 0.9865 | 36.053 | 0.9302 |
| xxketo | femminile | 12 | 12 | 1 | 0.7575 | 1 | 35.1517 | 0.9285 |
| MakeupAddicts | femminile | 12 | 12 | 1 | 0.7575 | 1 | 35.1517 | 0.9285 |
| curlyhair | femminile | 11 | 11 | 1 | 0.7412 | 1 | 32.4477 | 0.923 |
| BeautyDiagrams | femminile | 11 | 11 | 1 | 0.7412 | 1 | 32.4477 | 0.923 |
| FancyFollicles | femminile | 35 | 33 | 0.9429 | 0.8139 | 0.9842 | 30.6451 | 0.9188 |
| xxfitness | femminile | 34 | 32 | 0.9412 | 0.8091 | 0.9837 | 29.7438 | 0.9166 |
| BabyBumps | femminile | 22 | 20 | 0.9091 | 0.7218 | 0.9747 | 18.9278 | 0.8749 |

Verso M (primi 15):
| subreddit | verso | utenti | femminili | quota F | Wilson basso | Wilson alto | LR | P(F|s) |
|---|---|---|---|---|---|---|---|---|
| dayz | maschile | 57 | 0 | 0 | 0 | 0.0631 | 0.0466 | 0.0169 |
| cars | maschile | 52 | 0 | 0 | 0 | 0.0688 | 0.051 | 0.0185 |
| guns | maschile | 39 | 0 | 0 | 0 | 0.0897 | 0.0676 | 0.0244 |
| malefashionadvice | maschile | 117 | 2 | 0.0171 | 0.0047 | 0.0602 | 0.0699 | 0.0252 |
| NoFap | maschile | 37 | 0 | 0 | 0 | 0.0941 | 0.0712 | 0.0256 |
| frugalmalefashion | maschile | 36 | 0 | 0 | 0 | 0.0964 | 0.0731 | 0.0263 |
| battlefield_4 | maschile | 32 | 0 | 0 | 0 | 0.1072 | 0.0819 | 0.0294 |
| Autos | maschile | 31 | 0 | 0 | -0 | 0.1103 | 0.0845 | 0.0303 |
| space | maschile | 31 | 0 | 0 | -0 | 0.1103 | 0.0845 | 0.0303 |
| bodybuilding | maschile | 30 | 0 | 0 | -0 | 0.1135 | 0.0872 | 0.0312 |
| seduction | maschile | 30 | 0 | 0 | -0 | 0.1135 | 0.0872 | 0.0312 |
| nfl | maschile | 217 | 6 | 0.0276 | 0.0127 | 0.059 | 0.0893 | 0.0319 |
| Guitar | maschile | 29 | 0 | 0 | 0 | 0.117 | 0.0901 | 0.0322 |
| KerbalSpaceProgram | maschile | 28 | 0 | 0 | 0 | 0.1206 | 0.0932 | 0.0333 |
| pcgaming | maschile | 27 | 0 | 0 | 0 | 0.1246 | 0.0966 | 0.0344 |

Elenco completo: `tables/subreddit_sbilanciati.csv`; tutti i subreddit: `tables/subreddit_sbilanciati_tutti.csv`.
Nella CV di ogni scenario l'elenco dei subreddit resta quello stimato sull'intero training (fold di validazione
compresi): l'effetto sulla CV è modesto, ma le colonne "macro-F1 CV" degli scenari non sono del tutto indipendenti
da quella scelta. Il test non entra mai nella scelta.

## 2. Commenti in cui l'autore rivela il genere
Espressioni regolari sul testo originale (maiuscole e minuscole indifferenti):
- **dichiarazione**: `\b(?:i\s*'?\s*m|i\s+am)\s+an?\s+(?:(?:straight|gay|single|young|old|married|tall|short|black|white|bi|trans|grown|middle-aged)\s+)?(?:man|woman|guy|girl|dude|lady|gal|male|female|mom|mum|mother|dad|father|wife|husband|boyfriend|girlfriend)\b|\bi\s*'?\s*m\s+(?:fe)?male\b|\bi\s+am\s+(?:fe)?male\b|\bas\s+an?\s+(?:(?:straight|gay|single|young|old|married|tall|short|black|white|bi|trans|grown|middle-aged)\s+)?(?:man|woman|guy|girl|dude|lady|gal|male|female|mom|mum|mother|dad|father|wife|husband|boyfriend|girlfriend)(?:\s*,\s*(?:i|i'm|i've|i'd|im|my|me|we)\b|\s+(?:who|myself|i|am|here)\b|\s*\.\.\.)`
- **partner**: `\bmy\s+(?:husband|wife|hubby|boyfriend|girlfriend|gf|fianc[eé]e?|bf(?!\s+(?:at|around|of)\b)(?!\s*~?\d))\b`
- **tag eta-genere**: `(?<![-\d])[\(\[]\s*(?:1[3-9]|[2-6]\d)\s*/?\s*[mf]\s*[\)\]]|[\(\[]\s*[mf]\s*/?\s*(?:1[3-9]|[2-6]\d)\s*[\)\]]`

| regola | commenti | quota commenti [%] | utenti |
|---|---|---|---|
| dichiarazione | 491 | 0.166 | 346 |
| partner | 1880 | 0.635 | 658 |
| tag eta-genere | 8 | 0.003 | 8 |
| almeno una regola | 2362 | 0.798 | 871 |

Precisione **non ancora stimata**: compilare la colonna "corretto" di `tables/commenti_espliciti_campione.csv` con si/no (il commento rivela il genere dell'autore?) e rieseguire lo script. Le regole sono state rifinite guardando un primo campione di commenti di tutti gli utenti, test
compreso: il campione per la precisione è nuovo (seme 43).

## 3. Scenari (pipeline del 2.2c, iperparametri invariati)
| scenario | commenti tolti | quota commenti tolti [%] | utenti training | utenti test | macro-F1 CV | dev. std CV | macro-F1 test | accuracy test | F1 femminile test | tempo training [s] | converge | macro-F1 test (utenti comuni) | differenza test (utenti comuni) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nessuna rimozione | 0 | 0 | 4000 | 1000 | 0.774 | 0.0087 | 0.8067 | 0.852 | 0.7132 | 3.07 | si' | 0.8109 | 0 |
| senza subreddit sbilanciati | 88947 | 30.046 | 3800 | 951 | 0.6972 | 0.0243 | 0.7205 | 0.7539 | 0.6238 | 2.14 | si' | 0.7205 | -0.0904 |
| senza commenti espliciti | 2362 | 0.798 | 3996 | 999 | 0.7691 | 0.0198 | 0.7961 | 0.8408 | 0.7006 | 3.08 | si' | 0.7981 | -0.0128 |
| senza entrambi | 90486 | 30.566 | 3793 | 951 | 0.6829 | 0.0238 | 0.6941 | 0.7213 | 0.6027 | 2.14 | si' | 0.6941 | -0.1168 |

"utenti comuni": utenti di test presenti in tutti gli scenari e in tutti i sorteggi dei controlli (951): il
confronto principale è su di loro, perché togliendo commenti alcuni utenti restano senza testo.

## 4. Controlli casuali
Ogni utente perde lo stesso numero di commenti dello scenario, scelti a caso; 10 sorteggi con semi
diversi. La differenza tra lo scenario e il suo controllo è l'effetto delle scorciatoie, al netto della quantità di testo.

| controllo | sorteggi | semi | macro-F1 CV media | dev. std tra i sorteggi (CV) | macro-F1 test media | dev. std tra i sorteggi (test) | macro-F1 test (utenti comuni) media |
|---|---|---|---|---|---|---|---|
| controllo di 'senza entrambi' | 10 | 42–51 | 0.7426 | 0.0066 | 0.7638 | 0.0075 | 0.7638 |
| controllo di 'senza commenti espliciti' | 10 | 42–51 | 0.7749 | 0.0016 | 0.8082 | 0.0043 | 0.811 |

## Per numero di commenti (utenti di test comuni, fascia dal numero originale di commenti)
La tabella usa solo i 951 utenti di test presenti in tutti gli scenari e in tutti i controlli (su 1000):
la riga "tutti" è quindi la macro-F1 su questi utenti, non sull'intero test, e per "nessuna rimozione" vale
0.8109 invece di 0.8067 (punto 2.2c).

| fascia | nessuna rimozione | senza subreddit sbilanciati | senza commenti espliciti | senza entrambi |
|---|---|---|---|---|
| 1-5 | 0.665 | 0.539 | 0.644 | 0.503 |
| 6-20 | 0.811 | 0.728 | 0.812 | 0.7 |
| 21-100 | 0.878 | 0.809 | 0.859 | 0.773 |
| >100 | 0.891 | 0.882 | 0.882 | 0.893 |
| tutti (951 utenti comuni) | 0.811 | 0.72 | 0.798 | 0.694 |

## 5. Parole con il peso maggiore (peso x dev. std della feature)
"quota 1 utente": quota delle occorrenze della parola nel training dovuta al solo utente che la usa di più. Vicina a 1
= la parola è di fatto di un solo utente, e il suo peso descrive quell'utente, non un'abitudine di genere.

Nessuna rimozione:
| verso femminile | peso F | quota 1 utente F | verso maschile | peso M | quota 1 utente M |
|---|---|---|---|---|---|
| femal | 0.1219 | 0.09 | jon | -0.4629 | 0.92 |
| okay | 0.1209 | 0.15 | fuck | -0.1623 | 0.05 |
| love | 0.1196 | 0.06 | team | -0.1165 | 0.04 |
| babi | 0.1111 | 0.12 | car | -0.1074 | 0.1 |
| smile | 0.102 | 0.43 | game | -0.095 | 0.07 |
| makeup | 0.1008 | 0.12 | man | -0.0845 | 0.04 |
| feel | 0.0922 | 0.02 | doge | -0.0723 | 0.25 |
| husband | 0.0891 | 0.07 | shit | -0.0716 | 0.02 |
| doctor | 0.0848 | 0.21 | play | -0.0704 | 0.02 |
| boyfriend | 0.0827 | 0.02 | govern | -0.0605 | 0.12 |
| color | 0.0693 | 0.14 | guy | -0.0584 | 0.01 |
| oh | 0.0689 | 0.13 | att | -0.0581 | 0.35 |
| foundat | 0.0686 | 0.35 | yea | -0.0577 | 0.17 |
| woman | 0.0624 | 0.05 | gun | -0.0557 | 0.07 |
| dog | 0.0598 | 0.1 | war | -0.0532 | 0.05 |
| hair | 0.0595 | 0.05 | ass | -0.0498 | 0.12 |
| cute | 0.0592 | 0.11 | deck | -0.0495 | 0.12 |
| thank | 0.0563 | 0.04 | point | -0.046 | 0.01 |
| skin | 0.0546 | 0.12 | player | -0.0457 | 0.04 |
| help | 0.0523 | 0.03 | countri | -0.0448 | 0.05 |

Senza entrambi:
| verso femminile | peso F | quota 1 utente F | verso maschile | peso M | quota 1 utente M |
|---|---|---|---|---|---|
| okay | 0.1606 | 0.21 | jon | -0.3638 | 0.93 |
| smile | 0.1363 | 0.5 | fuck | -0.1525 | 0.07 |
| love | 0.1177 | 0.09 | man | -0.0825 | 0.05 |
| oh | 0.1162 | 0.19 | govern | -0.0625 | 0.13 |
| femal | 0.0642 | 0.1 | shit | -0.0594 | 0.03 |
| dog | 0.0637 | 0.13 | gun | -0.0582 | 0.09 |
| doctor | 0.0605 | 0.28 | ass | -0.0578 | 0.16 |
| thank | 0.0584 | 0.05 | car | -0.0573 | 0.14 |
| cute | 0.0557 | 0.15 | im | -0.0566 | 0.18 |
| woman | 0.0524 | 0.08 | transmiss | -0.0559 | 0.89 |
| lot | 0.0497 | 0.02 | yea | -0.0543 | 0.21 |
| feel | 0.048 | 0.03 | team | -0.0495 | 0.04 |
| women | 0.0472 | 0.03 | world | -0.0473 | 0.08 |
| ask | 0.0447 | 0.08 | countri | -0.0436 | 0.06 |
| help | 0.0432 | 0.04 | form | -0.0417 | 0.16 |
| gender | 0.0396 | 0.06 | deck | -0.0415 | 0.15 |
| sorri | 0.0388 | 0.07 | war | -0.0404 | 0.07 |
| food | 0.0385 | 0.03 | player | -0.0386 | 0.05 |
| tran | 0.0371 | 0.19 | guy | -0.0372 | 0.02 |
| ye | 0.0367 | 0.14 | vs | -0.0371 | 0.33 |

Grafico: `figures/shortcut_scenari.png`. Tutte le tabelle dei pesi: `tables/shortcut_pesi_*.csv`.
