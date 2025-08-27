# investor_happy

- src-layout Python package
- Stacking & selective classification in `investor_happy/stacking.py`
- Feature pipelines & baselines in `investor_happy/basemodels.py`
- Utilities in `investor_happy/utils.py`
- Streamlit app in `streamlit_app/app.py`

## Dev
pip install -e ".[dev]"
# optional:
pip install -e ".[tabpfn]"

## Test
pytest

## Streamlit
streamlit run streamlit_app/app.py