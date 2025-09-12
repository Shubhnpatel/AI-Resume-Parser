FROM python:3.10-slim

WORKDIR /app

# System deps (optional, uncomment if wheels fail)
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     build-essential gcc && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs
COPY models ./models
COPY data/processed ./data/processed
COPY data/external ./data/external
COPY deploy/flask_app ./deploy/flask_app

ENV PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["python", "deploy/flask_app/app.py"]
