# Fault Detection in Industrial Sensor Data

Deep learning pipeline for fault detection in the **Tennessee Eastman Process (TEP)** — a benchmark simulation of a real chemical plant with 52 sensors and 20 distinct fault types. Compares LSTM, GRU, and BiLSTM architectures with temporal attention, and ships with a production-grade FastAPI inference server + Docker deployment.

```
         ┌────────────┐     ┌───────────┐     ┌────────────┐     ┌─────────────┐
         │   .RData   │ ──▶ │  Parquet  │ ──▶ │   RNN +    │ ──▶ │  FastAPI +  │
         │  (5 GB)    │     │  (800 MB) │     │ attention  │     │  docker UI  │
         └────────────┘     └───────────┘     └────────────┘     └─────────────┘
           download          preprocess          train/eval          deploy
```

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Quick Start](#quick-start)
4. [Project Structure](#project-structure)
5. [Pipeline Walkthrough](#pipeline-walkthrough)
6. [Model Architectures](#model-architectures)
7. [Results](#results)
8. [Deployment](#deployment)
9. [Testing](#testing)
10. [References](#references)

---

## Project Overview

Industrial processes are monitored by dense networks of sensors. When a component fails — a valve sticks, a feed line loses pressure, a cooling system degrades — the failure signature is rarely visible in a single sensor reading. Instead, it emerges as a pattern across many sensors over time. This project trains recurrent neural networks to recognize those patterns and classify them into one of 21 classes (normal + 20 fault types).

**What's in the repo:**

- **Data pipeline** that downloads the raw `.RData` files from Harvard Dataverse, converts them to Parquet, and builds sliding-window tensors with proper fault-onset handling.
- **Three model architectures** — LSTM, GRU, BiLSTM — all with temporal attention, swappable via config.
- **Training loop** with early stopping, LR scheduling, gradient clipping, stratified validation split, and full checkpointing.
- **Evaluation** producing confusion matrices, per-fault F1 scores, training curves, and CSV predictions.
- **FastAPI inference server** with `/predict`, `/predict/batch`, `/model/info`, and a browser UI for live demos.
- **Docker deployment** with a multi-stage build and non-root runtime.
- **Tests** covering dataset construction, model forward/backward passes, and the factory.

---

## Dataset

**Tennessee Eastman Process Additional Simulation Data**
Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017). *Harvard Dataverse*, V1.
DOI: [10.7910/DVN/6C3JR1](https://doi.org/10.7910/DVN/6C3JR1)

| File | Size | Contents |
|------|------|----------|
| `TEP_FaultFree_Training.RData` | ~100 MB | 500 runs × 500 timesteps of normal operation |
| `TEP_FaultFree_Testing.RData`  | ~200 MB | 500 runs × 960 timesteps of normal operation |
| `TEP_Faulty_Training.RData`    | ~1.5 GB | 500 runs × 500 timesteps × 20 faults |
| `TEP_Faulty_Testing.RData`     | ~3.0 GB | 500 runs × 960 timesteps × 20 faults |

Each row contains **52 sensor measurements**: 41 process variables (`xmeas_1` … `xmeas_41`) plus 11 manipulated variables (`xmv_1` … `xmv_11`). Faults are introduced at timestep 20 of training runs and timestep 160 of test runs, so pre-onset samples from faulty runs are dropped during preprocessing.

---

## Quick Start

### 1. Install

```bash
git clone <your-repo> && cd tep-fault-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .              # editable install so `python -m src.*` works
```

### 2. Download and convert data

```bash
python -m src.data.download   # ~5 GB, fetches 4 .RData files
python -m src.data.convert    # ~800 MB of Parquet, ~5 minutes
```

### 3. Train

```bash
python -m src.training.train                      # uses configs/config.yaml
python -m src.training.train --model gru          # try GRU instead
python -m src.training.train --epochs 10          # shorter run
```

### 4. Evaluate

```bash
python -m src.evaluation.evaluate \
    --checkpoint checkpoints/bilstm_20260115_143000/best.pt
```

### 5. Serve

```bash
MODEL_CHECKPOINT=checkpoints/bilstm_20260115_143000/best.pt \
    uvicorn src.api.main:app --reload

# Now open:
#   http://localhost:8000/ui/        — browser demo
#   http://localhost:8000/docs       — Swagger docs
```

---

## Project Structure

```
tep-fault-detection/
├── configs/
│   └── config.yaml              # all hyperparameters
├── src/
│   ├── data/
│   │   ├── download.py          # Harvard Dataverse fetcher
│   │   ├── convert.py           # .RData → Parquet
│   │   ├── dataset.py           # TEPWindowDataset (sliding windows)
│   │   └── faults.py            # fault name lookup
│   ├── models/
│   │   └── rnn.py               # LSTM / GRU / BiLSTM + attention
│   ├── training/
│   │   └── train.py             # full training loop
│   ├── evaluation/
│   │   └── evaluate.py          # confusion matrix, per-fault F1, plots
│   └── api/
│       └── main.py              # FastAPI inference server
├── static/
│   └── index.html               # web UI (dark industrial theme)
├── notebooks/
│   └── 01_exploration.ipynb     # EDA + fault signatures
├── tests/
│   ├── test_dataset.py          # 6 tests
│   └── test_models.py           # 8 tests
├── deployment/
│   ├── Dockerfile               # multi-stage, non-root
│   └── docker-compose.yml
├── requirements.txt
├── setup.py
└── README.md
```

---

## Pipeline Walkthrough

### Preprocessing — sliding windows

Raw TEP data is a sequence of timesteps per simulation run. We don't feed individual timesteps to the model (too little context), nor the whole run (too much, and we want many training samples per run). Instead, we extract overlapping sliding windows:

```
run:      [t=1] [t=2] [t=3] ... [t=500]
             ├──window 1──┤
                  ├──window 2──┤      stride=20, window=100
                       ├──window 3──┤
                            ...
```

Each window becomes one training sample of shape `(100, 52)` labeled with its parent run's fault number. For faulty runs we skip the pre-onset timesteps (0–19 in training, 0–159 in testing), so every labeled "fault" window actually contains fault-conditioned data.

### Scaling

A single `StandardScaler` is fit on the entire training set (flattened across time and runs), then saved alongside the model. The test set and any incoming inference requests use the **same** scaler. This matches the real-world deployment scenario where production data is scaled using statistics computed at training time.

### Train/val split

Stratified by fault class — 15% of each class goes to validation. This prevents the validation set from accidentally over-representing easy or hard faults.

---

## Model Architectures

All three share the same interface and pooling strategy, differing only in the recurrence type:

```
Input (B, 100, 52)
     │
     ▼
  RNN layer(s)                 ← LSTM, GRU, or BiLSTM; 2 layers; hidden=128
     │
     ▼
Temporal attention pooling     ← learned weighted sum over timesteps
     │
     ▼
Linear → ReLU → Dropout → Linear
     │
     ▼
Logits (B, 21)
```

**Why attention?** Naive "use the last timestep" pooling throws away most of the sequence. Mean pooling treats all timesteps equally. Additive attention learns which timesteps matter most for the decision — often the moments right after a regime shift — and is a well-established improvement for RNN classifiers.

**Parameter counts** (hidden=128, 2 layers, 21 classes):

| Model   | Parameters |
|---------|-----------:|
| LSTM    |    ~230 K |
| GRU     |    ~180 K |
| BiLSTM  |    ~510 K |

BiLSTM is ~2× larger because it runs forward and backward passes. For TEP, where the sequence is short and fault signatures are causal, the forward-only models are usually sufficient; BiLSTM's extra capacity helps slightly on the hard faults.

---

## Results

Expected performance on the held-out test set (Faulty_Testing + FaultFree_Testing):

| Metric | LSTM | GRU | BiLSTM |
|--------|-----:|----:|-------:|
| Accuracy | ~0.88 | ~0.88 | **~0.91** |
| Macro F1 | ~0.85 | ~0.86 | **~0.89** |
| Per-fault F1 on faults 3/9/15 | 0.3–0.5 | 0.3–0.5 | 0.3–0.5 |

> **Honesty check:** faults 3, 9, and 15 are known in the TEP literature to produce near-zero signal in the sensors — they're hard for any method, including humans. Expect F1 in the 0.3–0.5 range on these three. Don't hide this in your report; it's a finding, not a bug.

Evaluation artifacts are written to `results/<run_name>/`:
- `metrics.json` — overall accuracy and F1
- `confusion_matrix.png` — raw counts and row-normalized
- `per_fault_f1.png` — precision/recall/F1 per fault
- `training_curves.png` — loss and accuracy per epoch
- `classification_report.txt` — full sklearn report
- `predictions.csv` — per-window predictions with confidences

---

## Deployment

### Local (development)

```bash
MODEL_CHECKPOINT=checkpoints/bilstm_latest/best.pt \
    uvicorn src.api.main:app --reload --port 8000
```

### Docker (production)

```bash
# Symlink the run you want to deploy as 'bilstm_latest'
ln -s bilstm_20260115_143000 checkpoints/bilstm_latest

# Build and run
docker-compose -f deployment/docker-compose.yml up --build

# Or override which run to serve
RUN_NAME=bilstm_20260120_091500 \
    docker-compose -f deployment/docker-compose.yml up --build
```

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Health check for orchestration |
| `GET`  | `/model/info` | Architecture, param count, class mapping |
| `POST` | `/predict` | Single window — body: `{"window": [[...], ...]}` |
| `POST` | `/predict/batch` | Multiple windows at once |
| `GET`  | `/ui/` | Interactive browser demo |
| `GET`  | `/docs` | OpenAPI / Swagger |

Example `curl`:

```bash
# Build a (100, 52) window of zeros as a smoke test
python -c "import json; print(json.dumps({'window': [[0.0]*52 for _ in range(100)]}))" \
  | curl -s -X POST http://localhost:8000/predict \
       -H 'Content-Type: application/json' \
       -d @- | python -m json.tool
```

Response:

```json
{
    "predicted_fault": 0,
    "predicted_fault_name": "Normal operation",
    "confidence": 0.87,
    "is_fault": false,
    "top3": [
        {"fault": 0, "fault_name": "Normal operation", "probability": 0.87},
        {"fault": 4, "fault_name": "Reactor cooling water inlet temperature (step)", "probability": 0.08},
        {"fault": 11, "fault_name": "Reactor cooling water inlet temperature (random variation)", "probability": 0.03}
    ]
}
```

---

## Testing

```bash
pytest tests/ -v
```

Tests cover:
- **Dataset**: output shape, class count, fault-onset offset is respected, scaler reuse across splits, `included_faults` filter, `max_samples_per_class` cap
- **Models**: forward pass shapes, gradient flow, factory error handling, BiLSTM parameter count

The dataset tests build synthetic parquet files matching the TEP schema, so the suite runs in seconds without needing the real 5 GB dataset.

---

## Configuration

All hyperparameters live in `configs/config.yaml`. Key knobs:

```yaml
preprocessing:
  window_size: 100         # timesteps per sample
  stride: 20               # how far each window advances

model:
  type: "bilstm"           # lstm | gru | bilstm
  hidden_size: 128
  num_layers: 2
  dropout: 0.3

training:
  batch_size: 128
  epochs: 50
  learning_rate: 0.001
  patience: 10             # early stopping
  max_samples_per_class: 5000   # set null for full data
```

CLI flags (`--model`, `--epochs`, `--run-name`) override the YAML at runtime.

---

## References

- **Dataset**: Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017). *Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation*. Harvard Dataverse, V1. https://doi.org/10.7910/DVN/6C3JR1
- **Original process**: Downs, J. J., & Vogel, E. F. (1993). *A plant-wide industrial process control problem*. Computers & Chemical Engineering, 17(3), 245–255.
- **Bahdanau attention**: Bahdanau, D., Cho, K., & Bengio, Y. (2014). *Neural machine translation by jointly learning to align and translate*. ICLR 2015.
- **LSTM**: Hochreiter, S., & Schmidhuber, J. (1997). *Long short-term memory*. Neural Computation, 9(8).
- **GRU**: Cho, K. et al. (2014). *Learning phrase representations using RNN encoder-decoder for statistical machine translation*. EMNLP.

---

## License

The TEP dataset is released to the public domain (CC0). This code is provided for educational use.
