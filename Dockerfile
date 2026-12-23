FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Moscow \
    AUTO_PREDICT_STATE_DIR=/state

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libatomic1 tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.docker.txt requirements.lock.txt ./
RUN python -m pip install --no-cache-dir -c requirements.lock.txt -r requirements.docker.txt
RUN python -m playwright install --with-deps chrome \
    && rm -rf /var/lib/apt/lists/*

COPY daily_pipeline.py autoru.py autoru_daily.py car_photos.py telegram_history.py post_tags.json ./

VOLUME ["/state"]

CMD ["python", "daily_pipeline.py"]
