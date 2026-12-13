# ---- Base image ----
FROM python:3.12-slim

# Better Python behaviour inside containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 1) Install dependencies first (this layer is cached when only code changes)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Copy the project code
COPY data/ data/
COPY src/ src/
COPY app/ app/

# 3) Train the 3 models inside the image (guarantees same library versions)
RUN python data/generate_data.py && python -m src.train

# 4) Run as a non-root user (security best practice)
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
