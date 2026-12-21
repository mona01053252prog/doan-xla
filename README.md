# Doan XLA

## Project layout

- `app.py`: Streamlit application entry point.
- `ui/`: Streamlit data selection and shared rendering helpers.
- `retina/data/`: dataset loading and preprocessing.
- `retina/vessels/`: vessel segmentation, image quality, and reporting.
- `retina/optic_disc/`: optic-disc and cup segmentation.
- `retina/idrid/`: IDRiD grading, lesion models, and visualizations.
- `scripts/`: training and evaluation commands.
- `tests/`: automated tests.
- `archive/` and `output/`: local datasets and generated artifacts; not tracked by Git.

Install the dependencies once, then run the app from the project root:

```powershell
py -3.14 -m pip install -r requirements.txt
py -3.14 -m streamlit run app.py
```

The evaluation and training commands below are optional; you only need them to
generate an HRF evaluation or retrain the IDRiD2 models. Run from the project
root after installing the dependencies:

```powershell
py -3.14 -m scripts.evaluate_hrf
py -3.14 -m scripts.train_idrid_models --task all
```
