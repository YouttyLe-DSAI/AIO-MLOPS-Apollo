# Model Portal image (built by .github/workflows/portal.yml, pushed to ECR model-portal:<git sha>).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py api.py apollo.py billing.py dev.py logos.py publish.py training.py workspace.py ./

ARG GIT_SHA=""
ENV GIT_SHA=$GIT_SHA
USER 10001
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
