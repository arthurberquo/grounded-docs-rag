"""HTTP API: POST /ask returns claims whose citations were verified."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from grounded_docs.answer import GenerationError, answer_question
from grounded_docs.citations import Claim
from grounded_docs.retriever import Mode, Retriever


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    load_dotenv()
    app.state.retriever = Retriever.from_docs()
    yield


app = FastAPI(title="Grounded Docs", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, pattern=r"\S")
    mode: Mode = Mode.HYBRID_RERANK


class AskResponse(BaseModel):
    answerable: bool
    claims: list[Claim]
    sources: list[str]


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> AskResponse:
    chunks = request.app.state.retriever.search(body.question, body.mode)
    try:
        answer = answer_question(body.question, chunks)
    except (GenerationError, anthropic.APIError) as error:
        raise HTTPException(status_code=502, detail="answer generation failed") from error
    return AskResponse(
        answerable=answer.answerable, claims=answer.claims, sources=[c.id for c in chunks]
    )
