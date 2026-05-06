# Plant Disease Classification

End-to-end PyTorch pipeline for classifying plant leaf diseases on the
**PlantVillage** dataset (38 classes, ~54k images). The project compares a
classical baseline, a from-scratch CNN, and ResNet18 transfer learning, and
ships a Streamlit demo with Grad-CAM explanations.

---

## Project structure

```
.
├── configs/
│   └── default.yaml                 # training hyper-params
├── data/
│   ├── raw/                         # populated by src/data/download.py
│   └── processed/
├── notebooks/
│   └── 01_data_exploration.ipynb    # class distribution, sample grid, t-SNE
├── src/
│   ├── data/
│   │   ├── download.py              # kagglehub -> data/raw/
│   │   ├── dataset.py               # PyTorch Dataset + stratified splits
│   │   └── transforms.py            # train / eval transform pipelines
│   ├── models/
│   │   ├── baseline.py              # logistic regression on 32x32 grayscale
│   │   ├── cnn_scratch.py           # 4-block Conv-BN-ReLU-MaxPool + GAP + FC
│   │   └── transfer.py              # ResNet18 with new classifier head
│   ├── training/
│   │   ├── train.py                 # generic training loop driven by YAML
│   │   └── evaluate.py              # accuracy / macro-F1 / confusion matrix
│   ├── utils/
│   │   └── seed.py                  # reproducibility helpers
│   └── deploy/
│       └── app.py                   # Streamlit demo + Grad-CAM
├── tests/
│   └── test_dataset.py
├── checkpoints/                     # saved model weights (gitignored)
├── runs/                            # training history + eval artefacts (gitignored)
├── requirements.txt
└── .gitignore
```

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

If you have a CUDA GPU, install the matching PyTorch build first from
<https://pytorch.org/get-started/locally/>.

## Download the data

`src/data/download.py` pulls the
[PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
through `kagglehub` and copies the **color** variant into `data/raw/`. It needs
Kaggle credentials available — either log in through the `kagglehub` CLI or
place a `kaggle.json` token under `~/.kaggle/`.

```bash
python -m src.data.download
```

Result: `data/raw/<class_name>/<image>.jpg` for 38 classes.

## Explore the data

```bash
jupyter lab notebooks/01_data_exploration.ipynb
```

Renders the class distribution, a random sample grid, and a t-SNE projection of
ResNet18 features for 2000 random images.

## Train

The training loop is driven by a YAML config — switch `model.name` between
`cnn_scratch` and `transfer` to compare architectures.

```bash
# transfer learning (recommended starting point)
python -m src.training.train --config configs/default.yaml

# scratch CNN: edit configs/default.yaml to set model.name: cnn_scratch
python -m src.training.train --config configs/default.yaml

# classical baseline (sklearn, no GPU)
python -m src.models.baseline --data-root data/raw --out checkpoints/baseline.joblib
```

Features of the loop:

- class-weighted `CrossEntropyLoss` (toggle via `data.use_class_weights`)
- `AdamW` with cosine LR schedule and optional warmup
- early stopping on validation accuracy
- best checkpoint saved to `checkpoints/<experiment_name>_best.pt`
- per-epoch `train/val` loss + accuracy logged to `runs/<experiment_name>/history.json`

## Evaluate

```bash
python -m src.training.evaluate --checkpoint checkpoints/plant_disease_best.pt --out runs/eval
```

Writes `runs/eval/test_metrics.json` (accuracy, macro-F1, per-class precision /
recall / F1) and saves `runs/eval/confusion_matrix.png`.

## Streamlit demo

```bash
streamlit run src/deploy/app.py -- --checkpoint checkpoints/plant_disease_best.pt
```

Upload a leaf image and the app shows top-3 predictions with confidence and a
Grad-CAM heatmap overlay highlighting the regions the model attended to.

## Tests

```bash
pytest -q
```

Tests build a synthetic image folder in `tmp_path`, so they do not require the
real PlantVillage download.

## Reproducibility

`src/utils/seed.py` seeds Python, NumPy, and PyTorch (CPU + CUDA). The default
config uses `seed: 42`. For exact reproducibility (slower) call
`set_seed(42, deterministic=True)`.
