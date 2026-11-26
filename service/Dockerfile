# ---- Base image ----
FROM python:3.11-slim AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps (build tools + libs often needed by PyTorch/Darts)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- Python dependencies ----
# Copy requirements first for better Docker cache utilisation
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---- App code ----
COPY . .

# Default port FastAPI/uvicorn will listen on
EXPOSE 8000

# ---- Run the app ----
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]