# =============================================================================
# LUMO Platform — Core API Service Dockerfile
# Parent Organization: ProjectX Hub (https://projectxhub.in)
# Founder & Owner: Prince Verma
# =============================================================================

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv/lumo-api

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

RUN groupadd -r lumo && useradd -r -g lumo -d /srv/lumo-api -s /sbin/nologin lumo

COPY app ./app
COPY pytest.ini .
COPY tests ./tests

RUN chown -R lumo:lumo /srv/lumo-api

USER lumo

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
