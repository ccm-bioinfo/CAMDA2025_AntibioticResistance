# francisco-models results

`phenotype-results/<antibiotic>_<genus>/`: output of
`scripts/francisco-models/Model_maker.py` for each antibiotic/genus pair:
per-model reports, confusion matrices, CV scores, optimal parameters,
train/test sample lists and run logs. `resumen_resultados.ipynb` summarizes all runs.

Trained models (`.pkl`) are not included; they live on Alnitak under
`modelos_fenotipo/` and `data_models/`.
