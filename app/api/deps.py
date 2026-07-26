from fastapi import Request
from typing import Generator
from app.database.session import SessionLocal

def get_db() -> Generator:
    """
    Dependency to yield a database session and ensure it is closed
    after the request lifecycle completes.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_classifier(request: Request):
    """
    Dependency to retrieve the pre-loaded SkinClassifier from application state.
    """
    return request.app.state.classifier

def get_groq_service(request: Request):
    """
    Dependency to retrieve the initialized GroqService from application state.
    """
    return request.app.state.llm
