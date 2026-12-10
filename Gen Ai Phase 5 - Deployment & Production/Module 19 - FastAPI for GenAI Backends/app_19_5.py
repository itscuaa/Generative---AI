from contextlib import asynccontextmanager
import importlib.util
import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from openai import AsyncOpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
log = logging.getLogger("ai_backend")

_spec = importlib.util.spec_from_file_location(
    "chat_router_19_5", Path(__file__).resolve().parent / "19.5 Chat Endpoint with Streaming.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openai = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    )
    log.info("Application started")
    yield
    await app.state.openai.close()


app = FastAPI(title="Chat Endpoint API", version="1.0.0", lifespan=lifespan)
app.include_router(_mod.router, prefix="/v1", tags=["chat"])


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")
