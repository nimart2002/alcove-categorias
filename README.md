# ALCOVE en el mundo de categorías

Línea base de ejemplares (Kruschke, 1992) para el TFM *Generative Schemas in LLMs?*.

Entrena ALCOVE sobre el mismo mundo sintético, los mismos registros y los mismos lotes
que el GPT del TFM, y lo compara con el observador bayesiano exacto.

## Estructura

    alcove/        mundo, registros y datos (copia del repo del GPT), modelo, entrenamiento, Bayes
    experiments/   compare_bayes.py: ALCOVE frente a Bayes, campo a campo
    tools/         huella.py: comprueba que el mundo es idéntico al del repo del GPT
    tests/         tests de cada módulo

## Uso (desde la raíz del repositorio)

    pip install -r requirements.txt
    python -m pytest -q                    # 37 tests
    python -m alcove.train                 # entrena ALCOVE y muestra la atención aprendida
    python -m experiments.compare_bayes    # tabla de KL por campo frente a Bayes
    python tools/huella.py alcove          # huella del mundo