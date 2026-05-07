# MBTI Personality Type Predictor

A Flask + Machine Learning web app that predicts your Myers-Briggs
personality type from free-form text using TF-IDF + Logistic Regression.

---

## Quickstart

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

---

## Project Structure

```
mbti/
├── app.py            ← Flask server & API routes
├── model.py          ← ML pipeline (TF-IDF + Logistic Regression)
├── requirements.txt
├── mbti_500.csv      ← (optional) Kaggle MBTI dataset
├── mbti_model.pkl    ← auto-generated cached model
└── static/
    └── index.html    ← Minimalist single-page UI
```

---

## API Endpoints

| Method | Route       | Description                        |
|--------|-------------|------------------------------------|
| GET    | `/`         | Serve the UI                       |
| POST   | `/predict`  | Predict MBTI from text             |
| POST   | `/retrain`  | Retrain model (if CSV is present)  |
| GET    | `/health`   | Health check                       |

### POST /predict

**Request:**
```json
{ "text": "I love deep conversations and prefer working alone..." }
```

**Response:**
```json
{
  "type": "INFJ",
  "name": "The Advocate",
  "description": "Quiet, mystical, inspiring...",
  "traits": ["Insightful", "Principled", "Compassionate", "Visionary", "Private"],
  "confidence": 34.2,
  "dimensions": { "EI": 28, "NS": 71, "TF": 38, "JP": 62 },
  "top5": [
    { "type": "INFJ", "prob": 34.2 },
    { "type": "INFP", "prob": 22.1 },
    ...
  ]
}
```

---

## Using the Real Dataset

1. Download from: https://www.kaggle.com/datasets/datasnaek/mbti-type
2. Place `mbti_500.csv` in the project root
3. Restart the app — it auto-trains on the CSV

The CSV must have columns: `type` and `posts`

---

## ML Architecture

```
Raw text
   ↓
Text cleaning (lowercase, strip URLs & punctuation)
   ↓
TF-IDF Vectorizer (15,000 features, unigrams + bigrams, sublinear TF)
   ↓
Logistic Regression (multinomial, lbfgs, C=1.0)
   ↓
16-class output (all MBTI types)
   ↓
Dimension aggregation (E/I, N/S, T/F, J/P scores)
```

---

## Limitations

- Predictions are probabilistic, not diagnostic
- Best results with 100+ words of genuine self-description
- Synthetic training data is used when no CSV is present
  (accuracy improves significantly with the real Kaggle dataset)
