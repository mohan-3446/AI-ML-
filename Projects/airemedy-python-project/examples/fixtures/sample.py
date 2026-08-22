import os

API_KEY = os.environ.get("API_KEY")


def greet(name: str) -> str:
    return f"Hello, {name}"
