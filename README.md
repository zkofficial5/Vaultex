# Vaultex — AI-Powered Fraud Detection Platform

> Enterprise-grade financial fraud detection powered by a custom-trained machine learning model, served through a FastAPI backend and visualised in a React dashboard.

---

## What It Is

Vaultex is a full-stack AI application that detects fraudulent credit card transactions in real time. It is not a wrapper around a third-party API — the fraud detection model was trained from scratch on 284,807 real anonymised transactions using a complete, production-style ML pipeline.

The system flags suspicious transactions in under 50ms, explains why each decision was made using feature importance scores, and surfaces everything through an enterprise-grade analyst dashboard.

---

## ML Pipeline

Every step of the pipeline was followed without shortcuts:

| Step | What Was Done |
|------|--------------|
| Problem Definition | Binary classification — legitimate (0) vs fraud (1) |
| Dataset | 284,807 real credit card transactions (Kaggle ULB dataset) |
| EDA | Class distribution, amount analysis, time patterns, correlation heatmap |
| Data Cleaning | Removed 1,081 duplicate rows, confirmed zero null values |
| Feature Engineering | Converted raw Time → Hour of Day, scaled Amount with RobustScaler |
| Feature Selection | Random Forest importance scores — reduced from 30 to 15 features |
| Model Training | Random Forest Classifier on SMOTE-balanced training data |
| Hyperparameter Tuning | GridSearchCV across 16 combinations with 3-fold cross validation |
| Cross Validation | 5-fold stratified CV — mean F1: 0.834 (±0.022) |
| Error Analysis | Examined false negatives — missed fraud has feature values close to legitimate |
| Export | Saved with joblib — model + feature list for consistent inference |

---

## Model Performance

```
Algorithm         Random Forest (100 trees, max_depth=20)
Training data     453,204 rows after SMOTE balancing
Features used     15 PCA components (V2–V21 subset)

Test set results (56,746 unseen transactions):
  Precision       76.8%
  Recall          76.8%
  F1 Score        76.8%
  Fraud caught    73 / 95  (76.8%)
  False alarms    22 / 56,651  (0.04%)

Cross validation (5-fold):
  F1 mean         83.4%
  F1 std          ±2.2%
  Recall mean     75.0%
  Precision mean  94.0%
```

**Why not accuracy?** The dataset has severe class imbalance — only 0.17% of transactions are fraud. A model that predicts everything as legitimate would score 99.83% accuracy while catching zero fraud. Precision, recall, and F1 are the honest metrics here.

---

## The Class Imbalance Problem

```
Legitimate transactions   284,315   (99.83%)
Fraud transactions            492   ( 0.17%)
```

A naive model would learn to always predict "legitimate" and be wrong on every fraud case. We solved this with SMOTE — Synthetic Minority Oversampling Technique — which generates synthetic fraud examples by interpolating between real ones, balancing the training set to 50/50 without touching the test set.

---

## Tech Stack

**Machine Learning**
- Python 3.9
- scikit-learn — Random Forest, GridSearchCV, cross validation
- imbalanced-learn — SMOTE
- pandas + numpy — data processing
- matplotlib + seaborn — EDA visualisation
- joblib — model serialisation

**Backend**
- FastAPI — REST API framework
- Uvicorn — ASGI server
- JWT (python-jose) — authentication tokens
- passlib + bcrypt — password hashing
- slowapi — rate limiting (100 req/min)
- pydantic — request/response validation

**Frontend**
- React 18 + TypeScript
- Vite — build tool
- Tailwind CSS — styling
- Framer Motion — animations
- Recharts — data visualisation
- tsparticles — particle background (canvas)

---

## Project Structure

```
vaultex/
├── frontend/                   # React + TypeScript dashboard
│   ├── src/
│   │   ├── components/         # Shared UI components
│   │   ├── pages/              # Route-level pages
│   │   └── lib/                # Mock data, utilities
│   └── package.json
│
├── backend/                    # FastAPI + ML backend
│   ├── app/
│   │   ├── core/               # Config, settings
│   │   ├── routes/             # API endpoints
│   │   ├── models/             # Model inference logic
│   │   └── schemas/            # Pydantic request/response schemas
│   ├── notebooks/              # EDA and ML pipeline (Jupyter)
│   ├── saved_models/           # Trained model + feature list
│   ├── data/
│   │   └── raw/                # Original dataset (not committed)
│   └── main.py                 # FastAPI entry point
│
├── .gitignore
└── README.md
```

---

## Getting Started

**Backend**
```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Create .env file with your JWT secret
echo "JWT_SECRET_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')" > .env

uvicorn main:app --reload --port 8000
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

API docs available at `http://localhost:8000/docs` after starting the backend.

---

## API Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/auth/signup` | None | Create account + API key |
| POST | `/auth/login` | None | Returns JWT token |
| POST | `/predict` | JWT | Predict fraud on a transaction |
| GET | `/predict/batch` | JWT | Predict on multiple transactions |
| GET | `/model/info` | JWT | Model stats and feature importance |

---

## Key Decisions & Why

**Why Random Forest over XGBoost?**
Random Forest gives built-in feature importance, handles our feature set well, and trains fast enough for a development cycle. XGBoost would marginally improve recall but at the cost of much longer tuning time and harder explainability.

**Why SMOTE over class weighting alone?**
Class weighting adjusts the loss function but the model still sees 99.83% legitimate examples. SMOTE creates a genuinely balanced training set so the model builds equal decision boundaries for both classes.

**Why RobustScaler for Amount?**
StandardScaler uses mean and standard deviation — both are heavily influenced by outliers. The Amount column has transactions up to €25,691 which would distort the scale for everyone else. RobustScaler uses median and IQR, making it resistant to those extreme values.

**Why 15 features instead of all 30?**
Features below 1% importance in the selection Random Forest contribute noise, not signal. Removing them simplifies the model, speeds up inference, and in this case didn't meaningfully hurt performance.

---

## What The Model Gets Wrong & Why

Error analysis on the 22 missed fraud cases revealed they have feature values (V14, V17, V10) close to zero — statistically similar to legitimate transactions. Caught fraud cases have extreme negative values in these features (V14 mean: -7.5, V17 mean: -7.6). The missed cases are genuinely ambiguous — sophisticated fraud that evades detection because it doesn't exhibit the usual PCA component signatures. In production, additional signals (velocity, device fingerprint, geographic anomaly) would be needed to catch these edge cases.

---

## Author

Built by Zoya Khan as part of a series of production-style AI/ML projects.
