FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
RUN useradd --create-home --uid 10001 aegis
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-api.txt
COPY src ./src
COPY web ./web
USER aegis
EXPOSE 8080
CMD ["uvicorn", "aegis.api:app", "--host", "0.0.0.0", "--port", "8080"]
