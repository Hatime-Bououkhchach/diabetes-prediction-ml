PYTHON ?= python

.PHONY: install train notebook app test

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) scripts/train.py

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/diabete_ml_xai.ipynb

app:
	$(PYTHON) -m streamlit run app/app.py

test:
	$(PYTHON) -m pytest -v
