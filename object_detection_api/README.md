# Object Detection API

Production-ready FastAPI MVC backend for real-time object detection via WebSocket, designed for Flutter mobile clients.

## Quick Start

### Local Development

```bash
cd object_detection_api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Start PostgreSQL and Redis (or use docker-compose)
docker compose up postgres redis -d

# Run migrations and start server
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Docker (Full Stack)

```bash
docker compose up --build
```

API docs: http://localhost:8000/docs

## WebSocket Protocol

Connect to `ws://localhost:8000/ws/detect/{client_id}`

**Send frame:**
```json
{"type": "frame", "frame_data": "<base64 JPEG>", "confidence_threshold": 0.5}
```

**Send config:**
```json
{"type": "config", "model": "yolov8n", "iou_threshold": 0.45}
```

**Receive detection:**
```json
{"type": "detection", "data": {...}, "fps": 30.0}
```

## REST Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/detect/image` | Upload image file |
| POST | `/api/v1/detect/base64` | Base64 image detection |
| GET | `/api/v1/detect/history` | Paginated detection logs |
| GET | `/api/v1/models` | List available models |
| POST | `/api/v1/models/switch` | Hot-swap model |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/metrics` | Inference metrics |

## Tests

```bash
pytest tests/ -v
```
