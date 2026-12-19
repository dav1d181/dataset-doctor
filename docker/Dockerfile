FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY app/ ./app/
COPY tests/fixtures/demo_churn.csv ./tests/fixtures/demo_churn.csv

RUN pip install --no-cache-dir ".[ui]"

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.maxUploadSize=100"]
