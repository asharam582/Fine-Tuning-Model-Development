"""
FastAPI application — the entry point for the LoRA Studio backend.

Run with:
    uvicorn lora_studio.api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from lora_studio.core import check_mps_availability
from lora_studio.api.state import app_state
from lora_studio.api.routes import system, models, datasets, lora, training, generate, export


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup: detect device once so every route has it."""
    device, mps_ok, msg = check_mps_availability()
    app_state.device = device
    app_state.mps_available = mps_ok
    app_state.device_message = msg
    print(f"🚀 LoRA Studio API  •  {msg}  •  device={device}")
    yield


app = FastAPI(
    title="LoRA Studio API",
    description="Fine-tune LLMs with LoRA on Apple Silicon",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow the React dev server (Vite :5173) and any localhost origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route groups
app.include_router(system.router)
app.include_router(models.router)
app.include_router(datasets.router)
app.include_router(lora.router)
app.include_router(training.router)
app.include_router(generate.router)
app.include_router(export.router)


@app.get("/")
def root():
    return {
        "name": "LoRA Studio API",
        "version": "0.1.0",
        "docs": "/docs",
    }
