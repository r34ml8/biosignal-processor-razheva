import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI, UploadFile, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from config import DEFAULT_FS_HZ
from signal_processor import process_biosignal

app = FastAPI(title="Анализ ЭКГ и смещения ST")


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return JSONResponse({"status": "error", "detail": "Проверьте file, fs и column."},
                        status_code=422)


def read_column(file, column):
    if Path(file.filename or "").suffix.lower() not in {".txt", ".csv"}:
        raise ValueError("Разрешены только TXT и CSV.")
    data = []
    for number, line in enumerate(file.file.read().decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = re.split(r"[,;]", line) if "," in line or ";" in line else line.split()
        try:
            data.append(float(fields[column]))
        except (ValueError, IndexError):
            raise ValueError(f"Строка {number} не содержит числа в столбце {column}.")
    return data


@app.post("/analyze", summary="Найти R-пики, точки J и среднее смещение ST")
def analyze(file: UploadFile, fs: float = Query(DEFAULT_FS_HZ, description="Частота, Гц"),
            column: int = Query(0, ge=0, description="Индекс столбца с нуля")):
    try:
        result = process_biosignal(read_column(file, column), fs)
        return {"status": "success", "fs": fs, **result}
    except ValueError as exc:
        return JSONResponse({"status": "error", "detail": str(exc)}, status_code=400)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
