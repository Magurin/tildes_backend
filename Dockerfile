FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download models into the image? No: Railway 5GB storage — models are
# pulled from the HF Hub on first request and cached in /root/.cache.
ENV HF_HOME=/data/hf-cache

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
