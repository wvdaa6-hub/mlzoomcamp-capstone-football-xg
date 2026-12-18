# Small Python image with only what the prediction service needs
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first, so Docker can cache this layer between builds
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Copy the service code and the trained model
COPY features.py predict.py model.bin ./

EXPOSE 9696

# Cloud platforms like Render set $PORT; locally we fall back to 9696
CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}"]