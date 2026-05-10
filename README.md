# 🏥 MediGuide — Hospital Guidance Chatbot

> An intelligent, NLP + ML-powered chatbot that triages patient symptoms and guides them to the right level of medical care — all in real time.


## 🔍 Overview

**MediGuide** is a hospital guidance chatbot built with Python (Flask) on the backend. It uses **Natural Language Processing (NLP)** to understand patient symptoms and a **Random Forest Machine Learning classifier** to triage them into one of three categories:

| Category | Meaning |
|----------|---------|
| 🔴 **EMERGENCY** | Immediate ER visit required |
| 🟡 **CONSULTATION** | Book a specialist appointment |
| 🟢 **MINOR** | Manageable at home with guidance |

The chatbot supports **50+ symptoms**, handles natural conversational input, detects emergencies in real time, and can be embedded into any React-based hospital website.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🚨 Emergency Detection | Scans every message for life-threatening keywords before anything else |
| 🧠 NLP Understanding | Extracts symptoms, duration, and severity from natural language |
| 🤖 ML Classification | Random Forest model decides triage level with confidence scoring |
| 💬 Conversational Flow | Step-by-step: Symptom → Duration → Severity → Follow-up → Decision |
| 🏥 Doctor Referral | Recommends available doctors by department for consultations |
| 🏠 Home Care Advice | Provides self-care tips and warning signs for minor cases |
| 🔒 Medical Compliance | No diagnosis, no prescriptions — guidance only |
| 🎤 Voice Input (STT) | Speech-to-text support via Web Speech API in the test UI |
| 🔊 Voice Output (TTS) | Text-to-speech replies for accessibility |
| 🌙 Dark Mode | Automatic dark mode support in the test interface |
| ⚡ Session Management | Per-user sessions with 30-minute auto-expiry |
| ⚛️ React Ready | Full integration guide included |

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python 3, Flask, Flask-CORS |
| **NLP** | TextBlob, regex pattern matching |
| **Machine Learning** | scikit-learn (Random Forest Classifier), NumPy |
| **Model Persistence** | pickle |
| **Frontend (Test UI)** | Vanilla HTML, CSS, JavaScript |
| **APIs** | Web Speech API (STT + TTS) |
| **Data** | JSON (symptoms, doctors, precautions), CSV (training data) |

---

## 📂 Project Structure

```
healthcare-chatbot-main/
├── app.py                    # Flask server — conversation flow & API routes
├── chatbot_engine.py         # Core triage logic: emergency detection & ML calls
├── nlp_processor.py          # NLP: symptom extraction, duration, severity parsing
├── ml_classifier.py          # Random Forest ML model: train, load, predict
├── test.html                 # Standalone test UI (no build step needed)
├── REACT_INTEGRATION_GUIDE.md
├── data/
│   ├── symptoms.json         # 50+ symptoms with keywords & emergency phrases
│   ├── precautions.json      # Home care tips and warning signs per symptom
│   ├── doctors.json          # Department → doctor list mapping
│   └── severity_data.csv     # ML training reference data
└── models/                   # Auto-created on first run
    ├── triage_model.pkl      # Trained Random Forest model
    └── scaler.pkl            # StandardScaler for feature normalisation
```

---

## ✅ Prerequisites

Make sure the following are installed on your system:

- **Python 3.8+** — [Download](https://www.python.org/downloads/)
- **pip** (comes with Python)

Check your Python version:
```bash
python3 --version
```

---

## 📦 Installation & Setup

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd healthcare-chatbot-main
```

Or if you already have the folder:
```bash
cd healthcare-chatbot-main
```

### 2. Install Python dependencies

```bash
pip install flask flask-cors textblob scikit-learn numpy
```

Or if a `requirements.txt` is present:
```bash
pip install -r requirements.txt
```

### 3. Download TextBlob corpora (first-time only)

```bash
python3 -c "import nltk; nltk.download('punkt')"
```

> 💡 The ML model (`models/triage_model.pkl`) is automatically trained and saved on the **first run** if it doesn't exist. Subsequent runs load it instantly.

---

## 🚀 Running the Project

### Start the Backend Server

```bash
python3 app.py
```

Expected output:
```
============================================================
🏥 MediGuide - Hospital Guidance Chatbot
============================================================
✅ NLP Enabled - Natural Language Understanding
✅ ML Enabled - Intelligent Classification
✅ 50+ Symptoms Supported
============================================================

 * Running on http://127.0.0.1:5000
```

### Open the Test UI

Open `test.html` in your browser — **no additional server needed**:

```bash
open test.html          # macOS
start test.html         # Windows
xdg-open test.html      # Linux
```

Or simply drag and drop `test.html` into your browser.

---

## 🔄 How It Works

```
User Message
    │
    ▼
┌─────────────────────────┐
│   Emergency Check       │ ◄─── Highest priority, runs on EVERY message
└──────────┬──────────────┘
           │ No emergency
           ▼
┌─────────────────────────┐
│   Symptom Extraction    │ ◄─── NLP keyword scoring from symptoms.json
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   Duration Collection   │ ◄─── "hours / days / weeks / months"
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   Severity Assessment   │ ◄─── Numeric (1-10) or word-based NLP
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   Follow-up Questions   │ ◄─── Symptom-specific yes/no + open questions
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   ML Classification     │ ◄─── Random Forest → MINOR / CONSULTATION / EMERGENCY
└──────────┬──────────────┘
           │
           ▼
        Response
  (Home Care / Doctor / ER)
```

---

## 📊 Classification Logic

The ML model uses a single **weighted urgency score** computed as:

```
urgency_score = (severity × 0.40) + (red_flags × 10 × 0.30) + (duration_score × 0.20) + (criticality × 0.10)
```

| Score Range | Classification | Action |
|-------------|---------------|--------|
| < 3.5 | 🟢 MINOR | Home care tips + warning signs |
| 3.5 – 6.5 | 🟡 CONSULTATION | Department referral + doctor list |
| > 6.5 | 🔴 EMERGENCY | Immediate ER referral |

> **Safety override:** If the patient-reported severity ≤ 3 (mild), the system will never return EMERGENCY even if the ML model predicts it.

---

## 🌐 API Reference

The Flask server exposes two endpoints:

### `POST /chat`

Send a user message and receive a triage response.

**Request body:**
```json
{
  "user_id": "unique_user_id",
  "message": "I have a severe headache for 2 days"
}
```

**Response:**
```json
{
  "reply": "Based on your responses, I recommend consulting a specialist...",
  "decision": "CONSULTATION",
  "dept": "Neurology",
  "doctors": [
    { "name": "Dr. Example", "specialization": "Neurologist", "experience": "10 years" }
  ],
  "options": ["Start Over"]
}
```

**Decision values:** `"MINOR"` | `"CONSULTATION"` | `"EMERGENCY"`

---

### `GET /health`

Check if the server is running.

**Response:**
```json
{
  "status": "healthy",
  "chatbot": "MediGuide",
  "version": "2.0-NLP-ML"
}
```

---

## 🧪 Testing

### Manual Testing

1. Start the server: `python3 app.py`
2. Open `test.html` in your browser
3. Try these test scenarios:

| Input | Expected Result |
|-------|----------------|
| `"I have severe chest pain and can't breathe"` | 🔴 EMERGENCY |
| `"I have a moderate fever for 5 days"` | 🟡 CONSULTATION |
| `"I have a mild headache since today"` | 🟢 MINOR |
| `"Hi"` / `"Hello"` | Greeting response |

### Test with cURL

```bash
# Health check
curl http://localhost:5000/health

# Send a message
curl -X POST http://localhost:5000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "test_user", "message": "I have a headache"}'
```

---

## ⚛️ React Integration

See [REACT_INTEGRATION_GUIDE.md](REACT_INTEGRATION_GUIDE.md) for the full step-by-step guide.

**Quick steps:**
1. Copy the React component from the guide
2. Install axios: `npm install axios`
3. Set the API URL to your deployed Flask backend
4. Import and add `<MediGuideChat />` to your hospital page

---

## 🚢 Deployment Checklist

- [ ] Set `debug=False` in `app.py` (already done)
- [ ] Update `CORS` to allow only your hospital domain
- [ ] Update API URL in the React component
- [ ] Enable HTTPS (use Nginx or a cloud provider)
- [ ] Configure CORS for your production domain
- [ ] Add rate limiting (e.g., Flask-Limiter)
- [ ] Set up logging and error monitoring (e.g., Sentry)
- [ ] Test on a staging environment before going live

---

## 📝 Important Notes

- **The Flask server must be running** for the chatbot to respond — `test.html` talks to `http://localhost:5000`
- **Session isolation** — each user gets a unique session; sessions expire after 30 minutes of inactivity
- **Medical disclaimer** — shown once per session; the chatbot gives guidance only, not diagnosis
- **No external AI API required** — fully self-contained with local NLP and ML
- **Model auto-training** — if `models/triage_model.pkl` is missing, it is trained automatically on first startup

---

> 🎉 MediGuide is production-ready and can be integrated into any hospital website. For questions or contributions, open an issue or pull request on the project repository.
