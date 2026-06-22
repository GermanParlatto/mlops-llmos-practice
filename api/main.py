"""
FastAPI server with HuggingFace Transformers pipelines.

Run:
    uv run fastapi dev main.py    # development (auto-reload)
    uv run fastapi run main.py    # production

Endpoints:
    GET  /palindromo         — check if a word or phrase is a palindrome
    GET  /hipotenusa          — hypotenuse of a right triangle (a² + b²)
    GET  /celsius-fahrenheit — convert Celsius to Fahrenheit and vice versa
    POST  /generate-email      — generate an email body from subject, recipient and tone
                                (Qwen/Qwen2.5-0.5B-Instruct)
    GET  /token-classification — named-entity recognition via transformers pipeline
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
import transformers
from transformers import pipeline

transformers.logging.set_verbosity_error()


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load models on startup and release them on shutdown."""
    fastapi_app.state.generation_pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device="cpu",
        dtype="float32",
    )
    fastapi_app.state.ner_pipe = pipeline(
        "token-classification",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple",
        device="cpu",
    )
    yield
    del fastapi_app.state.generation_pipe
    del fastapi_app.state.ner_pipe


app = FastAPI(lifespan=lifespan)

class EmailRequest(BaseModel):
    """Schema for email generation request."""

    recipient: str = Field(..., example="Maria")
    subject: str = Field(..., example="Vacation absence from August 1st for one week")
    sender_name: str = Field(..., example="Juan")
    tone: Literal["professional", "friendly", "formal", "casual"] = "professional"
    language: str = Field(default="English", example="Spanish")
    additional_context: str | None = Field(
        default=None,
        example="Mention that urgent matters should be directed to my colleague Ana.",
    )


@app.get('/palindromo')
def palindromo(text: str):
    """Check whether the given word or phrase is a palindrome."""
    normalised = "".join(text.lower().split())
    is_palindrome = normalised == normalised[::-1]
    return {"text": text, "es_palindromo": is_palindrome}


@app.get('/hipotenusa')
def hipotenusa(a: float, b: float):
    """Return the hypotenuse of a right triangle given legs a and b."""
    return {"hipotenusa": (a ** 2 + b ** 2) ** 0.5}


@app.get('/celsius-fahrenheit')
def celsius_fahrenheit(celsius: float):
    """Convert a temperature from Celsius to Fahrenheit and vice versa."""
    fahrenheit = celsius * 9 / 5 + 32
    return {"celsius": celsius, "fahrenheit": round(fahrenheit, 2)}


@app.post('/generate-email')
def generate_email(email_request: EmailRequest, request: Request):
    """Generate an email body given recipient, subject, sender_name, tone, language and optional context."""
    
    recipient_name = email_request.recipient.split("@")[0]

    messages = [
        {
            "role": "system",
            "content": (
                f"You are an assistant that drafts {email_request.tone} email text "
                f"in {email_request.language}. "
                "Rules you MUST follow:\n"
                "- Write ONLY the email body, starting directly with the greeting.\n"
                "- NEVER add Subject:, To:, From:, Date: or any header.\n"
                "- NEVER use placeholders like [insert date] or [Your Name]. "
                "Use only the information provided.\n"
                f"- Sign off as {email_request.sender_name}."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Draft the body of a {email_request.tone} email "
                f"from {email_request.sender_name} "
                f"addressed to {recipient_name} "
                f"regarding: {email_request.subject}"
                + (
                    f"\nAdditional context: {email_request.additional_context}"
                    if email_request.additional_context
                    else ""
                )
            ),
        },
    ]
    result = request.app.state.generation_pipe(messages, max_new_tokens=200)
    body = result[0]["generated_text"][-1]["content"].strip()

    # Remove Subject
    lines = body.splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        lines = lines[1:]
    body = "\n".join(lines).strip()

    return {"email": body}


@app.get('/token-classification')
def token_classification(text: str, request: Request):
    """Identify named entities (persons, locations, organisations…) in the text."""
    entities = request.app.state.ner_pipe(text)
    return [
        {**entity, "score": float(entity["score"])}
        for entity in entities
    ]
