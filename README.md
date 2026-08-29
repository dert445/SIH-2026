# OA Screening Tool — North Eastern Region

AI-assisted osteoarthritis screening and detection system for primary
healthcare centres, rural health camps, and community outreach programs
in the North Eastern Region (NER).

## Stack
- Frontend: React (Vite), HTML, CSS, JavaScript
- Backend: Node.js + Express
- Database: PostgreSQL

## Project Structure
```
oa-screening/
├── frontend/    # React app
├── backend/     # Express API + Postgres
└── docs/        # API contract, notes
```

## Getting Started

### 1. Database
Start Postgres (Docker example):
```bash
docker run --name oa-db -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=oa_screening -p 5432:5432 -d postgres
```

### 2. Backend
```bash
cd backend
cp .env.example .env    # adjust DATABASE_URL if needed
npm install
npm run migrate         # creates tables
npm run seed             # optional: adds 3 hand-written demo patients
npm run import-csv       # optional: imports 100 demo patients from the KOA dataset sample
npm run dev              # starts API on http://localhost:5000
```

### 3. Frontend
```bash
cd frontend
cp .env.example .env
npm install
npm run dev               # starts app on http://localhost:3000
```

## API Endpoints (current)
| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Health check |
| GET | /api/patients | List patients (with latest risk tier) |
| GET | /api/patients/:id | Patient details + screening history |
| POST | /api/patients | Create patient |
| GET | /api/screening/:patientId | Screenings for a patient |
| POST | /api/screening | Submit a new screening (auto risk-scored) |

Risk scoring is currently a placeholder formula in
`backend/src/controllers/screeningsController.js` (`calculateRiskTier`).
Swap this out once the AI/ML model or service is ready.

## Branching
- `main` — stable/demo-ready
- `dev` — integration branch
- `feature/*` — individual features, PR into `dev`

## Local AI Inference Add-on

The existing React/Express app now calls a local Python inference API for the KOA models. The model files stay in the repository-level `models/` folder and are not retrained or changed.

### Run on desktop

```bash
cd "oa-screening (2)/oa-screening/backend/python_inference"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_local.py
```

In another terminal:

```bash
cd "oa-screening (2)/oa-screening/frontend"
npm install
VITE_INFERENCE_URL=http://127.0.0.1:8000 npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/screening/new`.

### Android / Termux (Fully Offline via USB & PWA)

If the Android device has strictly **NO data/internet connection**, you can still deploy and run this app locally:

1. **Download dependencies on PC:** On your laptop, run `npm install` in both `frontend/` and `backend/` directories, and use `pip download` to fetch python dependencies if setting up a local python environment.
2. **Transfer via USB:** Connect your Android device to your laptop via USB cable and transfer the entire project folder (including `node_modules`). Also transfer the `.apk` for Termux if it's not already installed.
3. **Install Termux:** Install the Termux APK on the Android device. 
4. **Start Servers in Termux:**
   ```bash
   # Termux Session 1: Python Inference
   cd oa-screening/backend/python_inference
   python run_local.py

   # Termux Session 2: Node Backend
   cd oa-screening/backend
   npm run dev

   # Termux Session 3: React Frontend
   cd oa-screening/frontend
   VITE_INFERENCE_URL=http://127.0.0.1:8000 npm run dev -- --host 127.0.0.1
   ```
5. **Install the PWA:**
   - Open Chrome on the Android device and go to `http://127.0.0.1:3000`.
   - Chrome will detect the Progressive Web App (PWA) manifest and prompt you to **"Install app"**.
   - Click "Install". An icon will be added to your Android Home Screen.
   - You can now launch the app from your home screen in full-screen mode, acting exactly like a native `.apk`, completely offline!

If `mediapipe`, `opencv-python`, or `tensorflow` cannot install on the Android device via Termux (due to architecture limits), keep the API unchanged and run the Python inference API on a local laptop/tablet on the same private network. Basic inference still does not use cloud services.

### Inference API

- `GET /health`
- `GET /model-info`
- `POST /predict/full`

`POST /predict/full` accepts clinical JSON, a recorded gait video, and an optional X-ray image. It returns clinical, video, X-ray, and fusion probabilities plus the final AI-assisted screening result. The result is not a definitive medical diagnosis.

