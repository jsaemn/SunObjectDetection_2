FROM public.ecr.aws/docker/library/python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
WORKDIR /srv
COPY pyproject.toml .
RUN python -m pip install --no-cache-dir --no-compile . && useradd --uid 10001 --create-home solar
COPY app app
COPY results/checkpoint3 results/checkpoint3
COPY results/solar/per_day.csv results/solar/metrics.csv results/solar/training.json results/solar/
COPY alembic.ini .
COPY migrations migrations
USER solar
RUN sha256sum --check app/sha256sums
EXPOSE 8000
CMD ["sh", "-ec", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
