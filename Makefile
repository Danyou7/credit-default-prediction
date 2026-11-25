.PHONY: data features train evaluate

# Targets are placeholders; each one will call a script in src/credit/ once it exists.

data:        ## load raw tables, create hold-out split + CV fold indices
	@echo "TODO: data"

features:    ## run sql/*.sql via DuckDB, build data/processed feature table
	python src/credit/features.py

train:       ## screening + Optuna tuning, logged to MLflow
	@echo "TODO: train"

evaluate:    ## metrics, calibration, cost-based threshold
	@echo "TODO: evaluate"
