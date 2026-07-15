> Predicting occupational health contraindications from clinical exam records using ensemble ML + LLM refinement.

![Hackathon](https://img.shields.io/badge/Built%20at-DataHackDay%20Hackathon-blue?style=flat-square)
![Award](https://img.shields.io/badge/🏆%20Award-Audience%20Choice%20Prize-gold?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![ML](https://img.shields.io/badge/ML-scikit--learn%20%7C%20LightGBM-orange?style=flat-square)
![LLM](https://img.shields.io/badge/LLM-Ollama%20qwen3:8b-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Problem Statement

In Russia, over 30 million workers are exposed to certified occupational hazards — chemicals, noise, vibration, and biological agents. Under Ministry of Health Order No. 29n (2021), employers must conduct regular medical examinations to determine whether a worker is cleared for their role. A single examination produces dozens of specialist conclusions in free text, ICD-10 codes, and structured health group data. Reviewing all of this manually to reach a binary contraindication decision is error-prone and time-consuming — often done inconsistently across clinics.

**DoctorSystem automates this decision**: given a worker's full exam record, the system predicts whether they have contraindications to their assigned hazardous factors and, if so, which specific ones.

---

## Solution

The system combines three complementary signals:

1. **Rule-based scoring** — hard and soft keyword indicators extracted from free-text specialist conclusions (e.g., flagged diagnoses, phrases indicating impaired function)
2. **Ensemble ML** — four classifiers (GradientBoosting, RandomForest, LogisticRegression, LightGBM) trained on structured features: health group statistics, ICD-10 one-hot encoding, TF-IDF of medical text, target encoding, and patient history
3. **LLM refinement** — when the ensemble is uncertain (probability near the decision threshold), the qwen3:8b model via Ollama re-reads the exam and resolves the ambiguity

This hybrid approach handles both clear-cut cases (rule triggers) and borderline ones (LLM arbitration), reducing the cost of false negatives in a safety-critical context.

---

## Tech Stack

| Technology | Role |
|---|---|
| Python 3.11 | Core language |
| scikit-learn | GradientBoosting, RandomForest, LogisticRegression, TF-IDF, target encoding |
| LightGBM | 4th ensemble member; improves recall on imbalanced data |
| Dash (Plotly) | Interactive web UI for medical reviewers |
| Ollama + qwen3:8b | Local LLM for uncertain-case refinement — no data sent to external APIs |
| pandas / numpy | Feature engineering pipeline |
| ICD-10 / MKB-10 | Clinical coding standard used for risk categorization |

---

## How It Works

**Training pipeline:**
```python
from controller.parser.contraindication_predictor import PredictorService

svc = PredictorService()
svc.train_build_dicts('train.csv', 'test.csv')   # Build encoding dictionaries
svc.train_build_features()                         # Engineer all features
svc.train_fit_models()                             # Fit ensemble with threshold optimization
svc.add_lgbm_model()                               # add LightGBM
svc.evaluate()                                     # Print metrics
svc.save('model.pkl')
```

**Inference:**
```python
# Standard ensemble prediction
svc.predict_and_save('test.csv', 'result.csv')

# With LLM refinement for uncertain cases (requires Ollama + qwen3:8b locally)
svc.predict_and_save_with_ollama('test.csv', 'result.csv')
```

**Web UI:**
```bash
python main.py  # Launches Dash app at localhost:8050
```

The web interface supports:
- **Mass Approval Mode** — select multiple employees, approve/reject, generate PDF reports in bulk
- **Detailed View Mode** — individual employee data, specialist conclusions, exam results
- **PDF Export** — formatted medical examination reports

**Prediction output per exam:**
```python
# Each result contains:
# - has_contraindications (bool)
# - probability (float)
# - risk_level ('low', 'medium', 'high')
# - top_contraindication_reason
```

---

## Feature Engineering

The system constructs a rich feature set from raw exam data:

- **Health group statistics** — max, min, mean, std, and counts by group across all specialists in the exam
- **ICD-10 encoding** — one-hot encoding of diagnosis codes + rule-based risk categorization
- **TF-IDF vectorization** — word-level and character n-gram features from free-text specialist conclusions
- **Target encoding** — for health groups, harmful factors, and ICD codes (leave-one-out to prevent leakage)
- **Patient history features** — leave-one-out encoding of prior exam outcomes
- **Keyword rule scoring** — hard indicators (definitive contraindication language) and soft indicators (suggestive language) extracted via domain-specific keyword lists

---

## Input / Output Format

### Input (`train.csv` / `test.csv`)

| Column | Description |
|---|---|
| `exam_row_id` | Unique exam row identifier |
| `medical_exam_id` | Medical exam identifier |
| `patient_id` | Patient identifier |
| `consultation_date` | Examination date/time |
| `assigned_harmful_factors` | Hazardous factor codes (semicolon-separated) |
| `specialist_conclusions` | JSON array of specialist conclusions (free text + ICD codes + health group) |
| `has_contraindications` | Target label: True if contraindications found (train split only) |
| `contraindicated_factors` | Specific contraindicated factors (train split only) |

### Output

```csv
exam_row_id,has_contraindications
1014653918,True
1014644548,False
```

---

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
│   │   ├── contraindication_predictor.py  # Core PredictorService (v8)
│   │   └── parser.ipynb                   # Parser notebook
│   └── viewParser/
│       └── examPreview.ipynb
├── model/
│   └── ViewModels/
│       ├── Exam.py                  # Exam dataclass
│       ├── Person.py                # Person model with CSV lookup
│       └── HarmfullFactorClass.py   # Harmful factor description lookup
├── imports/
│   └── classificators/              # Reference CSV dictionaries
├── .gitignore
├── README.md                        # Language selector
├── README.en.md                     # This file
└── README.ru.md                     # Russian documentation
```

---

## Installation

### Requirements

- Python 3.11+
- pip: `numpy`, `pandas`, `scikit-learn`, `scipy`, `dash`, `requests`
- Optional: `lightgbm`, `ollama`

```bash
pip install numpy pandas scikit-learn scipy dash requests
pip install lightgbm  # optional, improves ensemble performance
```

For LLM refinement, install [Ollama](https://ollama.com) and pull the model:
```bash
ollama pull qwen3:8b
```

---

## 🏆 Results & Award

**Audience Choice Prize — DataHackDay Hackathon**

Recognized by hackathon participants through open audience vote — selected as the most impactful project by peer teams.

---

## Future Improvements

1. **Calibrated confidence scores** — replace raw ensemble probabilities with Platt scaling or isotonic regression for better-calibrated `risk_level` outputs; particularly important when LLM refinement is unavailable
2. **Structured LLM prompting** — replace free-text LLM output parsing with JSON-mode responses to make the Ollama refinement step deterministic and auditable
3. **Explainability layer** — add SHAP values for each prediction so medical reviewers can see which features (specific ICD codes, keyword hits, health group patterns) drove the decision; critical for regulatory compliance in clinical tools

---

## Team

**Anastasia** — ML pipeline, feature engineering, ensemble modeling  
*Bachelor's Degree in Computer Science and Computer Engineering · Peter the Great St. Petersburg Polytechnic University*  
[GitHub](https://github.com/NancyD2017)

**Vasilisa** — feature engineering, Dash web UI, ensemble modeling
*Bachelor's Degree in Computer Science and Computer Engineering · Peter the Great St. Petersburg Polytechnic University*  
[GitHub](https://github.com/vasilisazhuk)

---

## License

MIT License.
