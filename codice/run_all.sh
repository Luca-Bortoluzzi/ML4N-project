#!/bin/bash
# Esegue in ordine tutti gli script di codice/. Si ferma al primo errore e lo scrive nel log.
# Uso, dalla cartella codice/:
#   nohup ./run_all.sh > log_run_all.txt 2>&1 &
#   tail -f log_run_all.txt
# Senza venv (solo per prove su un PC con le librerie gia' installate): ML4N_SENZA_VENV=1 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1          # con nohup l'output arriva subito nel log (tail -f) e non si perde se il job muore

script_corrente="(preparazione)"
trap 'rc=$?; echo "===== $(date "+%H:%M:%S") FALLITO in $script_corrente (codice di uscita $rc)" >&2' ERR

# Ambiente con nltk e scikit-learn (vedi setup del cluster). Senza venv le versioni delle librerie
# potrebbero essere diverse e i risultati cambierebbero senza avvisi.
if [ -f "$HOME/ml4n-env/bin/activate" ]; then
    source "$HOME/ml4n-env/bin/activate"
elif [ "${ML4N_SENZA_VENV:-0}" != "1" ]; then
    echo "ERRORE: manca ~/ml4n-env (vedi README). Per usare il python di sistema: ML4N_SENZA_VENV=1 ./run_all.sh" >&2
    exit 1
fi

# Le modalita' di prova non devono finire nei risultati ufficiali
if [ -n "${ML4N_GRIGLIA:-}" ] || [ -n "${ML4N_RIGHE_TEST:-}" ]; then
    echo "ERRORE: ML4N_GRIGLIA o ML4N_RIGHE_TEST sono impostate: run_all.sh esegue solo i dati e la griglia completi" >&2
    exit 1
fi

for f in data_supervised.csv data_unsupervised.csv target_supervised.csv; do
    [ -f "$f" ] || { echo "ERRORE: manca codice/$f (vedi README, 'Come eseguire')" >&2; exit 1; }
done

# preprocessing.py e comune.py non si eseguono: contengono solo funzioni
# Versioni delle librerie nel log (riproducibilita')
python3 -c "import sys, numpy, pandas, scipy, sklearn, matplotlib, seaborn, joblib, nltk; print('Python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__, '| scikit-learn', sklearn.__version__, '| matplotlib', matplotlib.__version__, '| seaborn', seaborn.__version__, '| joblib', joblib.__version__, '| nltk', nltk.__version__)"

for script in s1_1_esplorazione.py s1_2_preprocessing.py s1_3_bow.py s1_3_tfidf.py s1_4_pca.py \
              s2_1_dataset.py s2_2a_default.py s2_2b_overfitting.py s2_2c_tuning.py s2_2d_fasce.py \
              s2_2_verifiche.py s2_3a_subreddit.py s2_3b_shortcut.py; do
    script_corrente=$script
    echo "===== $(date '+%H:%M:%S') $script"
    python3 "$script"
done
echo "===== $(date '+%H:%M:%S') completato"
