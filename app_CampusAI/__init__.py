# This file makes the app directory a Python package
from app.app import app
from app.extract_persons import extract_persons

__all__ = ["app", "extract_persons"]
