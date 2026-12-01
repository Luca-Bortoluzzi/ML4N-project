# ML4N-project

Project of the group I related to the course Machine Learning for Networking.
Progetto 7: *Patterns in comments from Reddit* (traccia in `docs/traccia_progetto7.pdf`).

## Struttura

```
ML4N-project/
├── README.md, requirements.txt, .gitignore
├── migra_layout.sh                  da eseguire una volta dopo il pull del cambio di layout (cluster/ -> codice/)
├── docs/
│   ├── traccia_progetto7.pdf        traccia del progetto
│   ├── scaletta_operazioni.docx     scaletta delle operazioni
│   ├── revisione_tecnica.pdf        revisione tecnica del 24 novembre
│   └── report_avanzamento.pdf       report di avanzamento (teoria, scelte, risultati)
└── codice/
    ├── run_all.sh                   esegue tutti gli script in ordine
    ├── comune.py                    percorsi, parametri, pipeline e funzioni condivise da tutti gli script
    ├── preprocessing.py             funzioni di preprocessing del testo
    ├── s1_*.py, s2_*.py             uno script per punto della traccia (tabella sotto)
    ├── risultati_sezione1/
    │   ├── esplorazione/            1.1: report_s1_1.md, tabelle, figure
    │   ├── preprocessing/           1.2: report_s1_2.md, commenti preprocessati, riepilogo, esempi
    │   └── vettorizzazione/         1.3–1.4: report_s1_3_bow.md, report_s1_3_tfidf.md, report_s1_4_pca.md
    └── risultati_sezione2/          2.1–2.3: report_s2_*.md, tabelle, figure, pipeline scelta
```

Il nome di ogni script dice il punto della traccia (`s2_2c_tuning.py` = Sezione 2, punto 2.2c) e il suo
report si chiama allo stesso modo (`report_s2_2c.md`, `report_s1_3_bow.md`). Ogni report è scritto dallo script:
le conclusioni sono calcolate dai numeri, quindi si aggiornano da sole a ogni esecuzione.

| Script | Punto | Cosa fa |
| --- | --- | --- |
| `s1_1_esplorazione.py` | 1.1 | esplorazione, duplicati, valori mancanti, controlli sulle etichette |
| `s1_2_preprocessing.py` | 1.2 | pulizia e preprocessing di tutti i commenti (usa `preprocessing.py`) |
| `s1_3_bow.py` | 1.3a–b, 1.4a | aggregazione per utente, Bag of Words, soglie sul vocabolario |
| `s1_3_tfidf.py` | 1.3c–d | TF-IDF con la formula delle slide e confronto con la BoW |
| `s1_4_pca.py` | 1.4b | PCA, criteri per il numero di componenti, loading |
| `s2_1_dataset.py` | 2.1 | split stratificato 80/20, baseline, vettorizzazione sul solo training |
| `s2_2a_default.py` | 2.2a | Logistic Regression, Linear SVM e kNN con i parametri di default |
| `s2_2b_overfitting.py` | 2.2b | learning curve e validation curve |
| `s2_2c_tuning.py` | 2.2c | grid search con cross-validation, scelta della pipeline (entro 1 dev. std, la più semplice), test finale |
| `s2_2d_fasce.py` | 2.2d | prestazioni per numero di commenti, esperimento di troncamento |
| `s2_2_verifiche.py` | 2.2a, 2.2c | convergenza della Logistic Regression, costo delle candidate misurato da solo |
| `s2_3a_subreddit.py` | 2.3a | solo testo, solo subreddit, testo + subreddit, con il controllo "solo testo standardizzato" |
| `s2_3b_shortcut.py` | 2.3b | rimozione di subreddit sbilanciati e commenti espliciti, controlli casuali ripetuti |

`comune.py` contiene percorsi, parametri condivisi (semi, quota di test, soglie `MIN_DF` e `MAX_DF`, fasce, fold,
`max_iter`), le pipeline e le funzioni di servizio: tutti gli script li leggono da lì.

Metodi usati come supporto che il corso forse non tratta, segnalati nel codice e nei report come "da verificare con
il materiale del corso": intervalli bootstrap della macro-F1 sul test (2.2a, 2.2c, 2.2d) e intervallo di Wilson
per i subreddit sbilanciati (2.3b).

## Stato

| Sezione | Stato |
| --- | --- |
| 1. Esplorazione, preprocessing, vettorizzazione, PCA | completa; codice e report rivisti il 1° dicembre, da rieseguire sul cluster |
| 2. Classificazione del genere (2.1–2.3) | completa; regola di scelta del 2.2c e controlli del 2.3 rivisti il 1° dicembre, da rieseguire sul cluster |
| 3. Clustering dei commenti | da fare |
| 4. Sentiment | da fare |

## Come eseguire

1. Mettere in `codice/` i tre CSV del progetto: `data_supervised.csv`, `data_unsupervised.csv`,
   `target_supervised.csv` (non sono nel repository).
2. Creare l'ambiente e installare le librerie (sul cluster: `~/ml4n-env`, vedi la guida del cluster):

   ```bash
   python3 -m venv --system-site-packages ~/ml4n-env
   source ~/ml4n-env/bin/activate
   pip install -r requirements.txt
   ```

3. Eseguire tutto, dalla cartella `codice/` (lo script si ferma se manca `~/ml4n-env` o uno dei tre CSV):

   ```bash
   nohup ./run_all.sh > log_run_all.txt 2>&1 &
   tail -f log_run_all.txt
   ```

   Il log riporta all'inizio le versioni delle librerie. Per registrare l'ambiente esatto:
   `pip freeze > requirements-cluster.txt`. Un singolo punto si riesegue con il suo script, per esempio
   `python3 s2_3b_shortcut.py`, purché i passi precedenti abbiano già prodotto i loro file. Prove veloci, mai con
   `run_all.sh`: `ML4N_RIGHE_TEST=5000 python3 s1_2_preprocessing.py`, `ML4N_GRIGLIA=ridotta python3 s2_2c_tuning.py`.
4. Precisione delle regole sui commenti espliciti (2.3b): compilare a mano la colonna "corretto" di
   `codice/risultati_sezione2/tables/commenti_espliciti_campione.csv` (si/no) e rieseguire `s2_3b_shortcut.py`.

Nel repository sono versionati i report, le tabelle e le figure; i file grandi (commenti preprocessati,
matrici, dataset puliti, split) si rigenerano con `run_all.sh`.

## Riproducibilità

- Tutti i passaggi casuali hanno un seme fisso (`comune.py`): 42 per split, cross-validation, campionamenti e
  `LinearSVC`/`LogisticRegression`, 42, 43, … per i controlli casuali ripetuti del 2.3b, 15 per la PCA.
- `codice/risultati_sezione2/pipeline_migliore.joblib` è la pipeline scelta nel punto 2.2c, addestrata sui
  4.000 utenti di training. Si rigenera con `s2_2c_tuning.py` e va riletta con la stessa versione di
  scikit-learn con cui è stata salvata.
- Lo stemming usa `PorterStemmer` di nltk: con un'altra versione alcune radici possono cambiare.
