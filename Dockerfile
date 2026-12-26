# Builds the tables, trains and tests both models, then serves the API and demo page.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN ./run.sh
RUN useradd --uid 1000 app
USER app
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn service.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
