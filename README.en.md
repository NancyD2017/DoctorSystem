# DoctorSystem — Medical Contraindication Prediction System

## Overview

This project was developed for the **DataHackDay** hackathon and implements a system for predicting medical contraindications for workers exposed to harmful occupational factors, in compliance with the Russian Ministry of Health Order No. 29n (dated January 28, 2021).

The system analyzes occupational health examination data — including specialist conclusions, ICD-10 codes, health groups, and assigned harmful factors — to predict whether a worker has contraindications to specific hazardous work conditions. The prediction uses an ensemble of machine learning models (GradientBoosting, RandomForest, LogisticRegression, LightGBM) combined with rule-based scoring, target encoding, and TF-IDF text features.

## Project Structure

```
DoctorSystem/
├── main.py                          # Application entry point (Dash web UI)
├── predictor_service.py             # PredictorService for the web frontend
├── main_debug.ipynb                 # Jupyter notebook for debugging
├── employeeUI/
│   ├── application.py               # Dash web application (medical exam UI)
│   └── application_debug.ipynb      # UI debugging notebook
├── controller/
│   ├── parser/
│   │   ├── contraindication_predictor.py  # Advanced PredictorService v8
│   │   └── parser.ipynb                   # Parser notebook
│   └── viewParser/
│       └── examPreview.ipynb              # Exam preview notebook
├── model/
│   └── ViewModels/
│       ├── Exam.py                  # Exam data model (dataclass)
│       ├── Person.py                # Person model with CSV lookup
│       ├── HarmfullFactorClass.py   # Harmful factor description lookup
│       └── Test/                    # Test notebooks for models
├── imports/
│   └── classificators/             # Reference data (CSV dictionaries)
├── .gitignore                       # Git ignore rules
├── README.md                        # Language selector
├── README.en.md                     # This file
└── README.ru.md                     # Russian documentation
```

## Features

- **Binary Classification**: Predicts `has_contraindications` (True/False) for each occupational health exam record
- **Multi-label Prediction**: Identifies specific contraindicated harmful factors
- **Ensemble ML Pipeline**: Combines GradientBoosting, RandomForest, LogisticRegression, and optional LightGBM with optimized thresholds
- **Feature Engineering**:
  - Health group statistics (max, min, mean, std, counts by group)
  - ICD-10 code one-hot encoding and risk categorization
  - Specialist type encoding
  - Keyword-based rule scoring (hard/soft contraindication indicators)
  - Target encoding for health groups, factors, and MKB codes
  - Patient history features (leave-one-out)
  - TF-IDF vectorization of medical conclusions (word + char n-grams)
- **Ollama Integration**: Optional LLM-based refinement for uncertain predictions using the qwen3:8b model
- **Web UI**: Interactive Dash application for reviewing, approving, and generating medical examination reports

## Installation

### Requirements

- Python 3.11+
- pip packages: `numpy`, `pandas`, `scikit-learn`, `scipy`, `dash`, `requests`
- Optional: `lightgbm` (for improved ensemble), `ollama` (for LLM refinement)

### Setup

```bash
pip install numpy pandas scikit-learn scipy dash requests
pip install lightgbm  # optional
```

## Usage

### Training the Model

```python
from controller.parser.contraindication_predictor import PredictorService

svc = PredictorService()
svc.train_build_dicts('train.csv', 'test.csv')
svc.train_build_features()
svc.train_fit_models()
svc.add_lgbm_model()      # optional
svc.evaluate()
svc.save('model.pkl')
```

### Generating Predictions

```python
# Standard prediction
svc.predict_and_save('test.csv', 'result.csv')

# With Ollama refinement (requires Ollama with qwen3:8b)
svc.predict_and_save_with_ollama('test.csv', 'result.csv')
```

### Running the Web Application

```bash
python main.py
```

The Dash web interface provides:
- **Mass Approval Mode**: Select multiple employees, approve/reject, and generate PDF reports in bulk
- **Detailed View Mode**: View individual employee data, specialist conclusions, and medical exam results
- **PDF Generation**: Download formatted medical examination reports as HTML/PDF

### Using the PredictorService (Frontend API)

```python
from predictor_service import PredictorService

svc = PredictorService.load('model.pkl')

# Predict from CSV string
results = svc.predict_csv_string(csv_data)

# Predict for a single exam
result = svc.predict_single(csv_row)

# Each result contains:
# - exam_row_id, patient_id
# - has_contraindications (bool)
# - probability (float)
# - risk_level ('low', 'medium', 'high')
# - top_contraindication_reason
```

## Data Format

### Input (train.csv / test.csv)

| Column | Description |
|--------|-------------|
| `exam_row_id` | Unique exam row identifier |
| `medical_exam_id` | Medical exam identifier |
| `patient_id` | Patient identifier |
| `consultation_date` | Examination date/time |
| `assigned_harmful_factors` | Hazardous factor codes (semicolon-separated) |
| `specialist_conclusions` | JSON array of specialist conclusions |
| `has_contraindications` | Target: True if contraindications found (train only) |
| `contraindicated_factors` | Specific contraindicated factors (train only) |

### Output (submission)

```csv
exam_row_id,has_contraindications
1014653918,True
1014644548,False
```

## License

This project was developed for the DataHackDay hackathon.
