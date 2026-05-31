FROM python:3.11-slim

WORKDIR /app

# Install basic system library required by many image utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY container/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY container/app /app/app
COPY container/models /app/models
COPY container/STUDENT.json /app/STUDENT.json

# Add application module execution path mapping 
ENV PYTHONPATH=/app/app

ENTRYPOINT ["python", "/app/app/cli.py"]