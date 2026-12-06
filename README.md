# MLOps - Labs 1 to 3

[![CICD](https://github.com/OdeiMartinezDeMorentin/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)](https://github.com/OdeiMartinezDeMorentin/MLOps-Labs-1-to-3/actions/workflows/CICD.yml)

Repository for Labs 1, 2, and 3 of the University Master's Degree in Machine Learning (MLOps course).

## Overview

End-to-end MLOps image classification service trained on the **Oxford-IIIT Pet** dataset (37 classes) with:
- **Modular Logic & ONNX Inference (`mylib/`)**: Image preprocessing (`Pillow`) and production inference via `onnxruntime` (`ONNXImageClassifier`).
- **Training, Optuna & MLflow (`training/`)**: Transfer learning (`MobileNetV2`, `MobileNetV3-Small`, `ResNet18`), hyperparameter optimization with Optuna (nested MLflow runs on Databricks), test evaluation, and ONNX export (`model/model.onnx`, `model/classes.json`, `model/metadata.json`).
- **CLI (`cli/`)**: Command-line interface built with Click.
- **REST API (`api/`)**: FastAPI microservice loading the ONNX model once at startup (`lifespan`), with Swagger docs (`/docs`), health check (`/health`), and Jinja2 home template (`/`).
- **Gradio GUI (`gui/`)**: Frontend microservice communicating with the REST API over HTTP (`POST /predict`).
- **Containerization (`Dockerfile`)**: Multi-stage Docker image built with `uv` (without PyTorch or MLflow).
- **Cloud Hosting on Modal (`modal_app.py`, `gui_app.py`)**: Serverless hosting for both the FastAPI backend and Gradio frontend.
- **Testing & Quality (`tests/`)**: Unit and integration tests with `pytest` (`100%` coverage), formatting with `black`, and linting with `pylint`.
- **CI/CD Pipeline (`.github/workflows/CICD.yml`)**: Automated formatting/linting/testing, Docker build & smoke test, Docker Hub push, and Modal deployment on pushes to `main`.

---

## Setup & Installation

The project uses [uv](https://docs.astral.sh/uv/) for deterministic Python environment and dependency management with Python 3.13 pinned in `.python-version`.

```bash
# Install runtime + dev dependencies (used in CI and Docker)
make install

# Install training dependencies (PyTorch, TorchVision, MLflow, Optuna, ONNX)
make sync-train
```

---

## Usage

### Training, Hyperparameter Search & ONNX Export
Copy `.env.example` to `.env` and configure your MLflow/Databricks credentials, then:
```bash
# Single training run
uv run --no-sync --env-file .env python -m training.train --architecture mobilenet_v2 --epochs 3

# Optuna hyperparameter search (nested MLflow runs) + retrain best
uv run --no-sync --env-file .env python -m training.tune --n-trials 6 --epochs 3 --best-epochs 5

# Select champion model, evaluate on official test split, and export to model/
uv run --no-sync --env-file .env python -m training.select_and_export
```

### Command Line Interface (CLI)
```bash
uv run python -m cli.cli --help
uv run python -m cli.cli classes
uv run python -m cli.cli predict path/to/image.jpg
uv run python -m cli.cli resize path/to/image.jpg 200 150 -o resized.jpg
uv run python -m cli.cli grayscale path/to/image.jpg -o gray.jpg
uv run python -m cli.cli rotate path/to/image.jpg 90 -o rotated.jpg
```

### REST API & Gradio GUI (Local)
```bash
# Terminal 1: Run API (http://localhost:8000/docs)
make run-api

# Terminal 2: Run Gradio GUI (http://localhost:7860)
make run-gui
```

### Docker (Local)
```bash
make docker-build
make docker-run
```

---

## Code Quality & Testing

```bash
make format        # Auto-format code with black
make format-check  # Check formatting without modifying files (CI)
make lint          # Run pylint (with .pylintrc)
make test          # Run pytest with >= 90% coverage check
make all           # Run install, format-check, lint, test
```

---

## License
MIT License. See [LICENSE](LICENSE) for details.
