
# ProyectoQA — Extractive Question Answering

## Project Overview

This project implements an extractive question-answering system using DistilBERT fine-tuned on SQuAD 2.0.

The model will extract answers from a given context or return null when no answer is available.

## Selected Model

- Model: `distilbert-base-uncased`
- Dataset: SQuAD 2.0
- Maximum sequence length: 384
- Document stride: 128
- Language: English

DistilBERT was selected because it is a lightweight Transformer encoder suitable for CPU inference.

## Requirements

- Python 3.12
- Git
- Python dependencies from `requirements.txt`

## Installation (Windows PowerShell)

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Dataset Preparation

Generate the training and validation datasets:

```powershell
python src/data/build_dataset.py
```

The processed datasets will be saved in:

- `data/processed/train/`
- `data/processed/validation/`

## Dataset Verification

Verify that the processed datasets can be loaded:

```powershell
python src/data/verify_dataset.py
```

Expected results with the current configuration:

- Training: 131,754 windows
- Validation: 12,134 windows

The processed datasets are excluded from Git and can be regenerated using the preprocessing script.

## Project Status

- [x] SQuAD 2.0 downloaded
- [x] DistilBERT tokenizer configured
- [x] Answerable questions processed
- [x] Unanswerable questions processed
- [x] Long contexts supported through sliding windows
- [x] Training and validation features generated
- [x] Structural validation completed
- [x] Model fine-tuning completed (DistilBERT on SQuAD 2.0)
- [x] Inference and no-answer threshold calibration completed
- [x] FastAPI implementation and Bearer token authentication completed
- [x] Public HTTPS tunnel tested using ngrok
- [x] API endpoints tested (/health, /info, /predict)
- [x] Public sample evaluation completed (4/5 correct)
- [x] Dry Run evidence documented
- [x] Final report prepared

## Final Verification and Submission

All four team members have completed their assigned implementation stages.

The service uses a fine-tuned DistilBERT model for extractive question answering, with support for unanswerable questions and long contexts.

The API is implemented using FastAPI and exposes three endpoints: /health, /info, and /predict. Access-controlled endpoints require a Bearer token provided through the QA_API_TOKEN environment variable.

The service was tested through an HTTPS ngrok tunnel. The public sample evaluation achieved 4 correct responses out of 5, with the remaining failure documented in REPORT.md.

Dry Run screenshots, commands, and explanations are available in evidence/dry_run/.

The model weights are stored separately from Git and must be available on the serving laptop.

The submission version is identified using the Git tag `submission`.


## Using the Preprocessed Dataset (Team Member 2)

The preprocessed SQuAD 2.0 dataset is shared separately as:

`SQuAD2_procesado.zip`

### Instructions

1. Clone the GitHub repository.
2. Install the dependencies from `requirements.txt`.
3. Download `SQuAD2_procesado.zip` and save it in your Windows Downloads folder.
4. Open PowerShell in the root of the project.
5. Extract the dataset using:

```powershell
Expand-Archive -Path "$HOME\Downloads\SQuAD2_procesado.zip" -DestinationPath ".\data\processed" -Force
```

The resulting directory structure must be:

```text
data/
  processed/
    train/
    validation/
```

6. Verify the datasets:

```powershell
python src/data/verify_dataset.py
```

Expected output:

- Training: 131,754 windows
- Validation: 12,134 windows

If verification succeeds, the datasets are ready for DistilBERT fine-tuning.

**Note:** Do not upload the processed dataset or model weights to Git. The original SQuAD 2.0 dataset can also be regenerated using `python src/data/build_dataset.py`.



## Using the Fine-Tuned Model (Team Member 3)

The fine-tuned model weights and tokenizer are exported to `models/qa-final/` (excluded from Git).

### Instructions for Member 3

1. Transfer the `models/qa-final/` directory via shared cloud storage into your local `ProyectoQA/models/qa-final/`.

2. Run unit tests to verify your environment and offline model loading:

```powershell
pytest tests/test_training.py -v
```

3. Load the model and tokenizer offline:

```python
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

model = AutoModelForQuestionAnswering.from_pretrained(
    'models/qa-final',
    local_files_only=True
)

tokenizer = AutoTokenizer.from_pretrained(
    'models/qa-final',
    local_files_only=True
)
```

Refer to `HANDOFF_INTEGRANTE_2.md` for complete handover metrics, hyperparameters, and instructions.


## Model Weights Download

The fine-tuned DistilBERT model weights are stored separately from the Git repository, as required by the project guidelines.

**Model archive:** `qa-final.zip`

**Download link (OneDrive):**

[Download Fine-Tuned DistilBERT Model](https://institutekey-my.sharepoint.com/:f:/g/personal/elena_colorado_keyinstitute_edu_sv/IgBzyVcWulakSKI_EE5rTneYASjRTEdyyqUzlnRpXp4elZA?e=sjGs7S)

The archive contains the fine-tuned model weights, model configuration, and tokenizer files.

To run the service locally, download and extract the model files into the directory expected by the application.

Model weights are excluded from Git to preserve a lightweight repository and comply with the submission requirements.


## Servicio de inferencia PC12 (Entrega 2)

API de inspección de machetes (estación PC12 Inyectado). Contratos en `docs/contratos.md`.

| Endpoint | Auth | Entrada | Salida |
|---|---|---|---|
| `GET /health` | No | — | `200 {"status":"ok"}` |
| `GET /info` | HTTP Basic | — | `200` con equipo, estación, versión, modo, modelo y hora; `401` sin credenciales |
| `POST /predict` | HTTP Basic | multipart, campo `file` (imagen) | `200` con `verdict`, `confidence`, `mode`, `image_size`, `inference_ms` (y `detections` en modos b y c); `400` si no es imagen; `401` sin credenciales |

### Cómo levantarlo

1. Copiar `.env.example` a `.env` y llenar `API_USER`, `API_PASS`, `NGROK_AUTHTOKEN` y `NGROK_DOMAIN`. El `.env` nunca se sube a git.
2. Con Docker Desktop abierto: `docker compose up --build`.
3. Probar: `.\scripts\smoke_test.ps1` (local) o `.\scripts\smoke_test.ps1 -BaseUrl https://<dominio>` (túnel).

Para desarrollo sin Docker: `uvicorn service.app:app --env-file .env --port 8001`.

`PREDICTOR=dummy` usa un predictor falso (decide por brillo); `PREDICTOR=real` carga el modelo entregado por el equipo de modelo.
