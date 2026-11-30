from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.temperature_routes import router as temperature_router
from src.api.animal_routes import router as animal_router
from src.api.live_routes import router as live_router
from src.api.history_routes import router as history_router

app = FastAPI(
    title="Livestock AI Monitoring API",
    description=(
        "Livestock detection, live webcam monitoring, "
        "animal registration, and wildlife alerts."
    ),
    version="1.3.0",
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALERT_DIR = PROJECT_ROOT / "outputs" / "wildlife_alerts"

ALERT_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/wildlife-alerts",
    StaticFiles(directory=str(ALERT_DIR)),
    name="wildlife-alerts",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(temperature_router)
app.include_router(animal_router)
app.include_router(live_router)
app.include_router(history_router)


@app.get("/")
def root():
    return {
        "message": "Livestock AI Monitoring API is running",
        "docs": "/docs",
        "health": "/health",
        "live_endpoint": "/live/frame",
        "registered_animals_endpoint": "/animals/registered",
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}
