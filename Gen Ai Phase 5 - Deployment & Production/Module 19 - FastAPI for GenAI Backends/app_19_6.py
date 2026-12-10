from contextlib import asynccontextmanager
import importlib.util
import logging
import os
from pathlib import Path
import time
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from openai import AsyncOpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
log = logging.getLogger("ai_backend")

_spec = importlib.util.spec_from_file_location(
    "rag_router_19_6", Path(__file__).resolve().parent / "19.6 RAG Endpoint.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

_chat_spec = importlib.util.spec_from_file_location(
    "chat_router_19_5",
    Path(__file__).resolve().parent / "19.5 Chat Endpoint with Streaming.py",
)
_chat_mod = importlib.util.module_from_spec(_chat_spec)
_chat_spec.loader.exec_module(_chat_mod)

_health_spec = importlib.util.spec_from_file_location(
    "health_router_19_8",
    Path(__file__).resolve().parent / "19.8 Health and Metrics Endpoints.py",
)
_health_mod = importlib.util.module_from_spec(_health_spec)
_health_spec.loader.exec_module(_health_mod)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openai = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )
    app.state.start_time = time.time()
    log.info("Application started")
    yield
    await app.state.openai.close()


app = FastAPI(title="RAG Endpoint API", version="1.0.0", lifespan=lifespan)
app.include_router(_mod.router, prefix="/v1", tags=["rag"])
app.include_router(_chat_mod.router, prefix="/v1", tags=["chat"])
app.include_router(_health_mod.router, prefix="/v1", tags=["health"])


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")
