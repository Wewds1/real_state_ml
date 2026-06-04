# Production Deployment Guide

## Local Development

### 1. Setup Environment
```bash
git clone https://github.com/Wewds1/real_state_ml.git
cd real_state_ml
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare Data & Model
```bash
make train-model
# Or manually:
# python scripts/process_data.py
# python scripts/train_model.py
```

### 3. Start API
```bash
make start-api
# API available at http://localhost:7000
# Open http://localhost:7000/docs for Swagger UI
```

### 4. Test
```bash
make test
```

---

## Docker Deployment

### Option A: Docker Compose (Recommended)

```bash
make docker-compose
# Or: docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

### Option B: Manual Docker

```bash
# Build
make docker-build

# Run
make docker-run

# Access
curl http://localhost:7000/health
```

### Option C: Docker with Custom Port

```bash
docker run -p 8000:7000 real-estate-ml:latest
# API available at http://localhost:8000
```

---

## Production Configuration

### Environment Variables

Create `.env` file:
```env
# Optional: For future database integration
DATABASE_URL=postgresql://user:pass@localhost/dbname

# Optional: For model versioning
MODEL_VERSION=v1.0
```

### Performance Tuning

#### 1. Multiple API Workers

```bash
# Using gunicorn
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:7000 src.api:app

# Using uvicorn workers
python -m uvicorn src.api:app \
  --host 0.0.0.0 \
  --port 7000 \
  --workers 4
```

#### 2. Nginx Reverse Proxy

Create `nginx.conf`:
```nginx
upstream api {
    server api:7000;
}

server {
    listen 80;
    server_name _;
    
    client_max_body_size 10M;
    
    location / {
        proxy_pass http://api;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
    
    location ~ ^/static/ {
        root /usr/share/nginx/html;
        expires 30d;
    }
}
```

Use with Docker Compose by uncommenting the `nginx` service in `docker-compose.yml`.

#### 3. Health Checks

Monitor endpoint:
```bash
curl http://localhost:7000/health
# Returns 200 if model loaded, 503 otherwise
```

---

## Cloud Deployment

### AWS Lambda (Serverless)

1. Install AWS SAM CLI
2. Create `template.yaml` for Lambda function
3. Deploy: `sam deploy --guided`

### Google Cloud Run

```bash
# Build
docker build -t gcr.io/PROJECT_ID/real-estate-ml .

# Push
docker push gcr.io/PROJECT_ID/real-estate-ml

# Deploy
gcloud run deploy real-estate-ml \
  --image gcr.io/PROJECT_ID/real-estate-ml \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

### Heroku

```bash
# Create app
heroku create real-estate-ml

# Deploy
git push heroku main

# View logs
heroku logs --tail
```

---

## Monitoring & Logging

### Application Logs

```bash
# Docker
docker logs -f real-estate-ml-api

# Docker Compose
docker-compose logs -f api

# Kubernetes
kubectl logs -f deployment/real-estate-ml
```

### Model Performance Tracking

Store predictions in database:
```python
from datetime import datetime
import json

# After each prediction
log_entry = {
    "timestamp": datetime.now().isoformat(),
    "input": input_data.dict(),
    "prediction": result.predicted_price,
    "confidence_lower": result.confidence_interval_lower,
    "confidence_upper": result.confidence_interval_upper
}
# Save to database/logging service
```

### Monitoring Metrics

- **API Latency:** Should be <100ms per prediction
- **Model Accuracy:** Track vs. actual prices over time
- **Uptime:** Monitor health check endpoint
- **Resource Usage:** CPU, memory, disk space

---

## Model Updates

### Retraining Pipeline

1. Collect new data
2. Run `scripts/process_data.py`
3. Run `scripts/train_model.py`
4. Compare metrics with current model
5. If improved, replace `src/random_forest_model.pkl`
6. Commit and redeploy

### A/B Testing

Deploy two models:

```python
import random

def predict(input_data):
    if random.random() < 0.5:
        model = load_model("v1.0")
    else:
        model = load_model("v1.1")
    return model.predict(input_data)
```

---

## Backup & Recovery

### Backup Model

```bash
# Local
cp src/random_forest_model.pkl backup/model_$(date +%Y%m%d).pkl

# S3
aws s3 cp src/random_forest_model.pkl s3://bucket/models/model_v1.pkl
```

### Backup Database/Predictions

```bash
# PostgreSQL
pg_dump dbname > backup/db_$(date +%Y%m%d).sql

# Docker volume
docker run --rm -v real-estate-ml_data:/data -v $(pwd):/backup alpine tar czf /backup/data.tar.gz /data
```

---

## Troubleshooting

### API won't start

```bash
# Check port
lsof -i :7000

# Check Python version
python --version

# Run with verbose output
python -m uvicorn src.api:app --log-level debug
```

### Model not loading

```bash
# Check file exists
ls -lh src/random_forest_model.pkl

# Verify integrity
python -c "import pickle; pickle.load(open('src/random_forest_model.pkl', 'rb'))"

# Retrain if corrupted
python scripts/train_model.py
```

### Out of memory

```bash
# Increase Docker memory limit
docker run -m 2g -p 7000:7000 real-estate-ml:latest

# Or in docker-compose.yml
services:
  api:
    deploy:
      resources:
        limits:
          memory: 2G
```

---

## Security Best Practices

1. **API Authentication**: Add JWT tokens or API keys
   ```python
   from fastapi import Depends, HTTPException
   from fastapi.security import APIKeyHeader
   ```

2. **Input Validation**: Already implemented with Pydantic

3. **Rate Limiting**: Use middleware
   ```bash
   pip install slowapi
   ```

4. **HTTPS**: Use reverse proxy with SSL

5. **Environment Secrets**: Use `.env` file (not in Git)
   ```bash
   echo ".env" >> .gitignore
   ```

6. **Model Integrity**: Sign model files
   ```bash
   sha256sum src/random_forest_model.pkl > model.sha256
   ```

---

## Performance Benchmarks

Current performance on test data:
- **Prediction latency:** ~5ms per request
- **API throughput:** ~200 requests/second (single worker)
- **Memory footprint:** ~500MB for model + API
- **Disk space:** ~50MB for model file

---

## Support

For issues or questions:
1. Check error logs
2. Review the README.md
3. Run tests: `make test`
4. Open GitHub issue

---

**Last Updated: June 5, 2026**
