"""Run Glass Mind Bluff: ``uv run python -m bluffnash.web`` then open http://localhost:8000."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("bluffnash.web.api:app", host="127.0.0.1", port=8000)
