FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for PDF extraction (if needed)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements/core.txt /app/requirements/
COPY requirements/rag.txt /app/requirements/
COPY requirements/prod.txt /app/requirements/

# Install dependencies
RUN pip install --no-cache-dir \
    -r requirements/core.txt \
    -r requirements/rag.txt \
    -r requirements/prod.txt
    
# Copy the rest of the application
COPY src /app/src
COPY data /app/data

ENV PYTHONPATH=/app/src

# Expose the port the app runs on
EXPOSE 8000

# Command to run the server
CMD ["uvicorn", "health_rag.api.server:app", "--host", "0.0.0.0", "--port", "8000"]