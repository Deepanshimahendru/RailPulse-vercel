# RailPulse — Vercel UI migration

This archive adds a Next.js frontend and a FastAPI adapter while retaining the existing Streamlit app, Python services, trained model, and Parquet data.

## Architecture
- `frontend/`: Next.js + React interface (deploy this directory to Vercel).
- `backend/main.py`: FastAPI endpoints that call the existing `src.services` and analytics code.
- Existing `app/`: original Streamlit UI retained as a fallback; it is not used by the new frontend.

## Run locally
### 1. Start API (project root)
```bash
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

### 2. Start frontend
```bash
cd frontend
npm install
cp .env.example .env.local
npm run dev
```
Open http://localhost:3000. `NEXT_PUBLIC_API_URL` should point to the FastAPI host.

## Deploy
1. Deploy the Python API from the repository root to a Python host such as Render. Use `backend/render.yaml` as a starting point. Ensure the deployed service includes the full `data/`, `models/`, `src/`, and `backend/` folders; the Parquet data and model are required at runtime.
2. Set `CORS_ORIGINS` on the API to the exact Vercel domain.
3. Import the same Git repository into Vercel and set **Root Directory** to `frontend`.
4. Add `NEXT_PUBLIC_API_URL=https://YOUR-API-HOST` to Vercel environment variables and deploy.

## Important data note
The included dataset is historical (October 2026), not a live Indian Railways feed. The interface labels it as historical data. Prediction availability depends on an observed delay and a valid scheduled next stop; the API returns an explicit unavailable reason rather than fabricating an estimate.

## Notes
- Keep the `.pkl` model and Parquet files in the Python backend deployment. Do not put them in the frontend bundle.
- The original Streamlit code and project tests are preserved. This migration does not retrain or modify the model.
