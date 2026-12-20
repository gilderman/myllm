"""HTTP API plus the visualizer. The browser only ever sees trace JSON."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mini_llm.engine import Engine

engine = Engine()

app = FastAPI(title="mini-llm")
VIZ = Path(__file__).resolve().parent.parent / "viz"
_NO_STORE = {"Cache-Control": "no-store"}


class TextBody(BaseModel):
    text: str = "aaa"


class TrainBody(BaseModel):
    steps: int = Field(default=1, ge=1, le=200)


class GenerateBody(BaseModel):
    text: str = "a"
    max_new: int = Field(default=6, ge=1, le=8)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)


@app.exception_handler(ValueError)
def _value_error(_request, exc: ValueError) -> JSONResponse:
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/api/architecture")
def architecture() -> dict:
    return engine.architecture()


@app.get("/api/lesson")
def lesson() -> dict:
    import mini_llm.lesson as lesson_mod

    return lesson_mod.build_lesson(engine.cfg)


@app.post("/api/forward")
def forward(body: TextBody) -> dict:
    return engine.forward_text(body.text)


@app.post("/api/train")
def train(body: TrainBody) -> dict:
    return engine.train_steps(body.steps)


@app.post("/api/generate")
def generate(body: GenerateBody) -> dict:
    return engine.generate(body.text, body.max_new, body.temperature)


@app.post("/api/reset")
def reset() -> dict:
    engine.reset()
    return {"ok": True, "param_count": engine.cfg.param_count(), "step": 0}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(VIZ / "index.html", headers=_NO_STORE)


if VIZ.exists():
    app.mount("/assets", StaticFiles(directory=VIZ), name="assets")
