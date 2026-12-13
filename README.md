# AI Travel Planner – Destination Type Prediction API

مشروع Machine Learning كامل: تجهيز داتا ← تدريب 3 موديلز ومقارنتهم ← API بـ FastAPI ← Packaging بـ Docker.

**المشكلة:** بناءً على بيانات المسافر (السن، الميزانية، مدة الرحلة، الموسم، نوع المسافر، الاهتمامات، الجو المفضل) نتوقع أنسب نوع وجهة:
`Beach Resort` | `Historical City` | `Nature & Mountains` | `Modern City`

> الداتا synthetic (متولّدة بسكريبت بقواعد + noise بـ seed ثابت) عشان المشروع يشتغل من غير إنترنت والنتايج تتكرر بنفس الأرقام.

---

## هيكل المشروع

```
travel-ml-project/
├── data/
│   ├── generate_data.py     # Section 1: تجهيز الداتا (3000 صف + missing values مقصودة)
│   └── trips.csv
├── src/
│   └── train.py             # Sections 2-3: Preprocessing Pipeline + تدريب وتقييم 3 موديلز
├── models/                  # الموديلز المتدربة (.joblib) + metrics.json
├── app/
│   ├── schemas.py           # Section 4: Pydantic validation للـ input/output
│   ├── model_service.py     # تحميل الموديلز والتوقع
│   └── main.py              # Section 4: FastAPI endpoints
├── tests/test_api.py        # اختبارات الـ API
├── Dockerfile               # Section 5: Packaging the API with Docker
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
└── requirements-dev.txt
```

## الـ 3 موديلز والنتايج

كل موديل جوه `Pipeline` واحدة فيها: `SimpleImputer` + `StandardScaler` للأرقام، و`SimpleImputer` + `OneHotEncoder` للـ categories.
التقييم: 5-fold Cross Validation على الـ train + Accuracy و F1 (macro) على test set (20%).

| Model | CV Accuracy | Test Accuracy | Test F1 (macro) |
|---|---|---|---|
| Logistic Regression | 0.8267 | 0.8250 | **0.8145** ⭐ |
| Gradient Boosting | 0.8067 | 0.8200 | 0.8089 |
| Random Forest | 0.8142 | 0.8100 | 0.8003 |

أفضل موديل (حسب F1) بيتحفظ في `metrics.json` وبيستخدمه الـ API افتراضيًا.

---

## التشغيل

### 1) بـ Docker (الطريقة المطلوبة)

```bash
docker build -t travel-ml-api:1.0 .
docker run -d -p 8000:8000 --name travel-ml-api travel-ml-api:1.0
```
أو:
```bash
docker compose up --build
```
وبعدها افتح: **http://localhost:8000/docs**

الـ Dockerfile بيعمل الآتي: صورة `python:3.12-slim` ← تثبيت الـ requirements (layer لوحدها عشان الـ caching) ← نسخ الكود ← **تدريب الموديلز جوه الـ image** (عشان نسخة scikit-learn تبقى نفسها وقت التدريب ووقت التشغيل) ← تشغيل كـ non-root user ← HEALTHCHECK ← `uvicorn`.

أوامر مفيدة:
```bash
docker ps                      # الكونتينرز الشغالة
docker logs travel-ml-api      # اللوجز (هتلاقي نتايج التدريب في build logs)
docker stop travel-ml-api && docker rm travel-ml-api
```

### 2) من غير Docker (للتطوير)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python data/generate_data.py
python -m src.train
uvicorn app.main:app --reload
pytest -q
```

---

## الـ Endpoints

| Method | Path | الوصف |
|---|---|---|
| GET | `/health` | حالة السيرفر والموديلز المحمّلة |
| GET | `/models` | المقاييس بتاعة الـ 3 موديلز وأفضل واحد |
| POST | `/predict` | توقع بأفضل موديل، أو اختار موديل بـ `?model=random_forest` |
| POST | `/predict/compare` | نفس الـ input على الـ 3 موديلز جنب بعض |

مثال:
```bash
curl -X POST "http://localhost:8000/predict?model=gradient_boosting" \
  -H "Content-Type: application/json" \
  -d '{"age":28,"budget_usd":1800,"duration_days":7,"num_activities":5,
       "season":"summer","traveler_type":"couple","interest":"beach","climate_pref":"warm"}'
```
الرد:
```json
{
  "model": "gradient_boosting",
  "destination_type": "Beach Resort",
  "confidence": 0.995,
  "probabilities": {"Beach Resort": 0.995, "Modern City": 0.0026, "Nature & Mountains": 0.0016, "Historical City": 0.0007}
}
```
لو بعت قيمة غلط (مثلاً `"season": "rainy"`) الـ API بيرجع `422` من Pydantic validation.
