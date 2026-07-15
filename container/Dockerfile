FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY container/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY container/app/ .
COPY container/models/ ./models/
COPY container/STUDENT.json .

# Set entrypoint
ENTRYPOINT ["python", "cli.py"]
