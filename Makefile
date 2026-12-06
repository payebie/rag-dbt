.PHONY: install data test eval eval-full api ui

install:
	pip install -e ".[dev,api,ui]"

data:
	python -m ragdbt fetch
	python -m ragdbt index

test:
	pytest -q

eval: data
	python -m ragdbt eval-retrieval
	python -m ragdbt eval-retrieval --questions eval/questions_holdout.yaml

eval-full: data
	pip install -e ".[dense]"
	python -m ragdbt eval-retrieval --dense --rewrite
	python -m ragdbt eval-retrieval --dense --rewrite --questions eval/questions_holdout.yaml
	python -m ragdbt eval-generation --dense
	python -m ragdbt eval-generation --dense --questions eval/questions_holdout.yaml

api: data
	uvicorn ragdbt.api:app --reload

ui: data
	streamlit run app/streamlit_app.py
