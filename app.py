import uvicorn
from fastapi import FastAPI

app = FastAPI(title="Анализ ЭКГ и смещения ST")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
