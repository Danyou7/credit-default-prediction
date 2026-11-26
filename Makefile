.PHONY: data features train tune evaluate

# One-time setup: pip install -r requirements.txt && pip install -e .

data:        ## create hold-out split + CV fold indices (data/interim)
	python -m credit.data

features:    ## run sql/*.sql via DuckDB, build data/processed feature table
	python -m credit.features

train:       ## stage-1 screening, all models with defaults, logged to MLflow
	python -m credit.models

tune:        ## stage-2 Optuna tuning of the top models (resumes from data/interim/optuna.db)
	python -m credit.tuning

evaluate:    ## cross-fitted calibration, then cost-based threshold of the final model
	python -m credit.calibrate
	python -m credit.threshold
