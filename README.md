# VQA Quality Control

A two-stage visual inspection pipeline for industrial quality control of printed circuit boards (PCB). A fine-tuned YOLOv8 model performs fast anomaly detection, and a locally-hosted multimodal large language model (Qwen3-VL via Ollama) provides structured, expert-level analysis for each detected defect.

---

## Overview

The system follows a strict separation of concerns between speed and depth:

1. **Detection stage** — YOLOv8 processes the uploaded image in under 100 ms on CPU and returns bounding boxes with base64-encoded region-of-interest (ROI) crops for each anomaly found.
2. **Analysis stage** — Each ROI crop is forwarded to a locally-running Qwen3-VL model, which returns a structured JSON report containing severity classification, morphological description, probable cause, and recommended corrective action.
3. **Streaming delivery** — Analysis results are delivered to the frontend incrementally via Server-Sent Events (SSE), so the interface updates in real time as each defect is processed.

---

## Architecture

```
Browser (React + Vite)
        |
        | HTTP / SSE
        v
FastAPI Backend  (main.py)
    |         |
    |         +-- /api/detect  -->  VisualInspector (YOLOv8)
    |                                   - returns bounding boxes + base64 ROI crops
    |
    +-- /api/explain-stream  -->  LocalVLMAnalyst (Qwen3-VL via Ollama)
                                      - streams structured defect reports via SSE
```

---

## Tech Stack

### Backend

| Component | Technology |
|-----------|-----------|
| API framework | FastAPI 0.110+ |
| ASGI server | Uvicorn |
| Object detection | Ultralytics YOLOv8 |
| VLM inference | Ollama (local) — Qwen3-VL 4B |
| HTTP client | httpx (async) |
| Streaming | sse-starlette |
| Data validation | Pydantic v2 |
| Image processing | Pillow, OpenCV (headless) |

### Frontend

| Component | Technology |
|-----------|-----------|
| Framework | React 19 + Vite 8 |
| Styling | Tailwind CSS v3 |
| Icons | Lucide React |
| Canvas rendering | HTML5 Canvas API |

---

## Prerequisites

- Python 3.10 or later
- Node.js 18 or later
- [Ollama](https://ollama.com) installed and running locally
- The Qwen3-VL 4B model pulled in Ollama

```bash
ollama pull qwen3-vl:4b
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/VQA-QUALITY-CONTROL.git
cd VQA-QUALITY-CONTROL
```

### 2. Backend

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Place your trained YOLOv8 weights at the path configured in `main.py`:

```
runs/detect/runs_pcb/yolo_pcb_v1-3/weights/best.pt
```

Start the API server:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

The development server will be available at `http://localhost:5173` (or the next available port).

---

## API Reference

### `GET /api/health`

Returns the operational status of the service and the name of the loaded VLM.

**Response**
```json
{
  "status": "ok",
  "detector": "ready",
  "vlm": "qwen3-vl:4b"
}
```

---

### `POST /api/detect`

Accepts an image file and runs YOLOv8 inference. Returns bounding boxes and base64 ROI crops for all detected anomalies.

**Form fields**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `file` | `image/*` | required | Image to inspect |
| `confidence_threshold` | `float` | `0.25` | Minimum detection confidence |
| `padding_pct` | `float` | `0.15` | Proportional padding added around each bounding box |

**Response**
```json
{
  "image_width": 1024,
  "image_height": 768,
  "total_detections": 2,
  "detections": [
    {
      "id": 1,
      "class_name": "short_circuit",
      "confidence": 0.871,
      "box": [120, 340, 210, 400],
      "roi_base64": "<base64 PNG string>"
    }
  ]
}
```

---

### `POST /api/explain-stream`

Accepts a batch of defect crops and streams structured VLM analysis reports as SSE events.

**Request body**
```json
{
  "items": [
    {
      "defect_id": 1,
      "class_name": "short_circuit",
      "roi_base64": "<base64 PNG string>",
      "context": "PCB under industrial visual quality control."
    }
  ]
}
```

**SSE event types**

| Event | Description |
|-------|-------------|
| `start` | Signals the beginning of the analysis batch |
| `explanation` | Structured report for one defect (see schema below) |
| `error` | Reports a failure for a specific defect without aborting the batch |
| `complete` | Signals that all defects have been processed |

**Explanation schema**

| Field | Type | Values |
|-------|------|--------|
| `defect_id` | `int` | — |
| `class_name` | `str` | — |
| `severity` | `str` | `low`, `medium`, `high`, `critical` |
| `visual_characteristics` | `str` | Morphological description |
| `probable_cause` | `str` | Technical root-cause hypothesis |
| `recommended_action` | `str` | Corrective action recommendation |

---

## Project Structure

```
VQA-QUALITY-CONTROL/
├── main.py               # FastAPI application, route definitions
├── detector.py           # VisualInspector — YOLOv8 wrapper and ROI extraction
├── vlm_analyst.py        # LocalVLMAnalyst — Ollama/Qwen3-VL client and prompt logic
├── requirements.txt      # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.jsx                      # Main application component and pipeline orchestration
│   │   ├── index.css                    # Global styles and design system
│   │   └── components/
│   │       └── InspectionCanvas.jsx     # Canvas renderer for image and bounding boxes
│   ├── package.json
│   └── vite.config.js
└── runs/                 # YOLOv8 training outputs (model weights)
```

---

## Model Training

The custom YOLOv8 model was trained on a PCB defect dataset. Training and evaluation scripts are included in the repository root:

- `train_pcb.py` — fine-tuning script
- `evaluate_model.py` — evaluation and metrics

---

## License

This project is provided for research and educational purposes.
