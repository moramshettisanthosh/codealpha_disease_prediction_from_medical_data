# Disease Prediction from Medical Data

End-to-end machine learning system that predicts the likelihood of **heart disease**, **diabetes**, and **breast cancer** from patient medical data.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Frontend | React + Vite + Recharts |
| Backend | FastAPI |
| ML | Scikit-learn, XGBoost |
| Data | UCI Heart, Pima Diabetes, Breast Cancer Wisconsin |

## Project Structure

```
codealpha_dpfmd/
├── backend/
│   ├── app/           # FastAPI REST API
│   └── ml/            # Training & data loading
├── frontend/          # React UI
├── models/            # Saved .joblib models + metadata JSON
├── datasets/          # Auto-downloaded CSV files
├── requirements.txt
└── sample_inputs.json
```

## Features

- **Preprocessing**: missing values (median impute), standardization, stratified train/test split
- **Models compared**: Logistic Regression, SVM, Random Forest, XGBoost
- **Metrics**: Accuracy, Precision, Recall, F1, Confusion Matrix
- **API**: `/health`, `/models`, `/predict`, `/samples/{type}`, `/features/{type}`
- **UI**: Disease selector, dynamic form, prediction + probability, charts

---

## Setup (Local)

### Prerequisites

- Python 3.10+
- Node.js 18+

### 1. Backend

```bash
cd codealpha_dpfmd

# Create virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt

# Train all models (downloads datasets automatically)
python backend/run_train.py

# Start API server
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

The Vite dev server proxies `/api` → `http://127.0.0.1:8000`.

---

## API Usage

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Predict (Heart Disease)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"disease_type\":\"heart\",\"features\":{\"age\":63,\"sex\":1,\"cp\":3,\"trestbps\":145,\"chol\":233,\"fbs\":1,\"restecg\":0,\"thalach\":150,\"exang\":0,\"oldpeak\":2.3,\"slope\":0,\"ca\":0,\"thal\":6}}"
```

### Model metrics

```bash
curl http://127.0.0.1:8000/models
```

---

## Sample Test Inputs

See `sample_inputs.json` or use **Load Sample Data** in the UI.

| Disease | Key fields |
|---------|------------|
| Heart | age, sex, cp, trestbps, chol, thalach, … (13 features) |
| Diabetes | pregnancies, glucose, bmi, age, … (8 features) |
| Cancer | 30 Wisconsin features (use Load Sample after training) |

---

## Deployment

### Backend (Render / Railway)

1. Set build command: `pip install -r requirements.txt && python backend/run_train.py`
2. Start command: `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
3. Add environment variable `PORT` if required by host.

### Frontend (Vercel / Netlify)

1. Root directory: `frontend`
2. Build: `npm run build`
3. Output: `dist`
4. Set `VITE_API_URL` to your deployed API URL (e.g. `https://your-api.onrender.com`)

---

## Datasets (Auto-Downloaded)

| Disease | Source |
|---------|--------|
| Heart | [UCI Cleveland](https://archive.ics.uci.edu/ml/datasets/heart+disease) |
| Diabetes | [Pima Indians](https://github.com/jbrownlee/Datasets) |
| Cancer | `sklearn.datasets.load_breast_cancer()` |

---

## Disclaimer

This project is for **educational purposes only**. It is not a substitute for professional medical diagnosis. Always consult qualified healthcare providers.

---

## License

MIT
