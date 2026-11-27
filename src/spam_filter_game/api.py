"""FastAPI service that classifies a message as spam or ham."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator
from sklearn.pipeline import Pipeline

from .data import load_sms_csv
from .model import build_filter, spam_probability

DEFAULT_CSV = "data/raw/spam.csv"


class ClassifyRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class ClassifyResponse(BaseModel):
    label: Literal["spam", "ham"]
    spam_probability: float


def create_app(model: Pipeline | None = None, csv_path: str | Path | None = None) -> FastAPI:
    """Build the app. If no model is given, train one on the SMS CSV."""
    if model is None:
        path = Path(csv_path or os.environ.get("SPAM_DATA_CSV", DEFAULT_CSV))
        data = load_sms_csv(path)
        model = build_filter(data["text"], data["label"])

    app = FastAPI(title="Spam filter", version="0.1.0")
    app.state.model = model

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/classify", response_model=ClassifyResponse)
    def classify(payload: ClassifyRequest, request: Request) -> ClassifyResponse:
        prob = float(spam_probability(request.app.state.model, [payload.message])[0])
        return ClassifyResponse(label="spam" if prob > 0.5 else "ham", spam_probability=prob)

    return app
