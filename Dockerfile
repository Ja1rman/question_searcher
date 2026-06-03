ARG PYTHON_VERSION=3.13

FROM docker-hosted.artifactory.tcsbank.ru/python/${PYTHON_VERSION}/base/bookworm:latest AS builder

ENV PYTHONFAULTHANDLER=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=on

WORKDIR /app

RUN pip install --no-cache-dir "poetry==2.2.1" "poetry-plugin-export>=1.9.0"

COPY pyproject.toml poetry.lock ./

RUN poetry export -f requirements.txt --without-hashes -o requirements.txt

# ======================================
FROM docker-hosted.artifactory.tcsbank.ru/python/${PYTHON_VERSION}/base/bookworm:latest AS runner

ENV PYTHONFAULTHANDLER=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=on \
    PYTHONPATH=/home/questions_searcher/app \
    USER=questions_searcher \
    LOGNAME=questions_searcher \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor

RUN useradd -r questions_searcher && \
    mkdir -p /home/questions_searcher/app && \
    chown -R questions_searcher /home/questions_searcher

WORKDIR /home/questions_searcher/app

COPY --from=builder /app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=docker-hosted.artifactory.tcsbank.ru/crat/leader-election:v0.0.16 /leader-election ./leader-election
COPY . .

USER questions_searcher

CMD ./leader-election questions-searcher uvicorn main:app --host 0.0.0.0 --port 8000
