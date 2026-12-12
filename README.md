<div align="center">

# VQA · QUALITY CONTROL

### Intelligent visual inspection for printed circuit boards

**YOLOv8 detection · Qwen3-VL analysis · Real-time streaming**

<br>

[![Python](https://img.shields.io/badge/Python-3.10%2B-00C875?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-00C875?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React_19-00C875?style=flat-square&logo=react&logoColor=white)](https://react.dev/)
[![YOLOv8](https://img.shields.io/badge/Detection-YOLOv8-00C875?style=flat-square)](https://docs.ultralytics.com/)
[![Qwen3--VL](https://img.shields.io/badge/Vision--Language-Qwen3--VL-00C875?style=flat-square)](https://ollama.com/)

<br>

*A two-stage computer vision pipeline that detects PCB defects and turns them into structured, actionable inspection reports — running locally.*

</div>

---

## `01` · At a glance

VQA Quality Control is an AI-assisted visual inspection system for **printed circuit boards (PCB)**. It combines a fine-tuned YOLOv8 detector with a locally hosted multimodal language model to move from anomaly localisation to a technical explanation of each detected defect.

The system deliberately separates fast detection from deeper analysis:

| Stage | Engine | Responsibility |
|:--|:--|:--|
| **01 — Detect** | YOLOv8 | Finds anomalies and returns bounding boxes with base64-encoded region-of-interest (ROI) crops. |
| **02 — Analyse** | Qwen3-VL via Ollama | Examines each crop and generates a structured report for the detected defect. |
| **03 — Stream** | Server-Sent Events (SSE) | Sends results to the frontend incrementally as each defect is processed. |

> **Design principle:** detect first, understand second. The detector focuses on speed and localisation; the vision-language model adds context and recommendations.

---

## `02` · Interface

The frontend provides an inspection workspace with an image canvas, analysis controls, detection count and an audit-style report panel. Its visual language takes inspiration from industrial monitoring systems: dark surfaces, restrained green accents and compact status indicators.

<!-- Add a project screenshot to the repository and uncomment the next two lines.
<div align="center">
  <img src="docs/assets/interface.png" alt="VQA Quality Control inspection interface" width="100%">
  <sub>Inspection interface — image canvas and audit report panel.</sub>
</div>
-->

---

## `03` · System architecture

```mermaid
flowchart TD
    A["Browser · React + Vite"] -->|"HTTP / SSE"| B["FastAPI · main.py"]
    B --> C["POST /api/detect"]
    C --> D["VisualInspector · YOLOv8"]
    D -->|"Bounding boxes + base64 ROI crops"| E["Frontend"]
    B --> F["POST /api/explain-stream"]
    F --> G["LocalVLMAnalyst · Qwen3-VL via Ollama"]
    G -->|"Structured defect reports · SSE"| E
```

### Processing flow

1. An image is uploaded through the React interface.
2. The frontend sends it to `POST /api/detect`.
3. `VisualInspector` runs YOLOv8 inference and returns the image dimensions, detections and ROI crops.
4. The frontend submits the detected crops to `POST /api/explain-stream`.
5. `LocalVLMAnalyst` sends each crop to the local Qwen3-VL model through Ollama.
6. The backend streams the analysis events to the browser. The interface can update as each defect report arrives.

---

## `04` · Technology stack

<table>
  <tr>
    <th align="left">Backend</th>
    <th align="left">Frontend</th>
  </tr>
  <tr>
    <td valign="top">

| Component | Technology |
|:--|:--|
| API framework | FastAPI 0.110+ |
| ASGI server | Uvicorn |
| Object detection | Ultralytics YOLOv8 |
| VLM inference | Ollama · Qwen3-VL 4B |
| HTTP client | httpx (async) |
| Streaming | sse-starlette |
| Validation | Pydantic v2 |
| Image processing | Pillow · OpenCV (headless) |

</td>
    <td valign="top">

| Component | Technology |
|:--|:--|
| Framework | React 19 |
| Build tool | Vite 8 |
| Styling | Tailwind CSS v3 |
| Icons | Lucide React |
| Image rendering | HTML5 Canvas API |

</td>
  </tr>
</table>

---

## `05` · Requirements

Before running the project, make sure the following are installed:

- **Python 3.10** or later
- **Node.js 18** or later
- **Ollama**, installed and running locally
- The **Qwen3-VL 4B** model available in Ollama

Pull the model:

```bash
ollama pull qwen3-vl:4b
```

---

## `06` · Getting started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/VQA-QUALITY-CONTROL.git
cd VQA-QUALITY-CONTROL
```

### 2. Configure and run the backend

Create and activate a virtual environment:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Place the trained YOLOv8 weights at the path configured in `main.py`:

```text
runs/detect/runs_pcb/yolo_pcb_v1-3/weights/best.pt
```

Start the API:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Configure and run the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite will make the frontend available at:

```text
http://localhost:5173
```

If that port is already in use, Vite may select the next available port.

---

## `07` · API reference

Base URL (local development):

```text
http://localhost:8000
```

### `GET /api/health`

Returns the operational status of the service and the name of the loaded VLM.

**Example response**

```json
{
  "status": "ok",
  "detector": "ready",
  "vlm": "qwen3-vl:4b"
}
```

### `POST /api/detect`

Accepts an image and runs YOLOv8 inference. The response includes the detected anomalies and a base64-encoded ROI crop for each detection.

**Form fields**

| Field | Type | Default | Description |
|:--|:--|:--|:--|
| `file` | `image/*` | Required | Image to inspect. |
| `confidence_threshold` | `float` | `0.25` | Minimum detection confidence. |
| `padding_pct` | `float` | `0.15` | Proportional padding added around each bounding box. |

**Example response**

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

### `POST /api/explain-stream`

Accepts a batch of defect crops and streams the VLM analysis reports as **Server-Sent Events (SSE)**.

**Example request body**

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
|:--|:--|
| `start` | Signals the beginning of the analysis batch. |
| `explanation` | Delivers the structured report for one defect. |
| `error` | Reports a failure for a specific defect without aborting the batch. |
| `complete` | Signals that all defects have been processed. |

**Explanation payload**

| Field | Type | Description / values |
|:--|:--|:--|
| `defect_id` | `int` | Identifier of the detected defect. |
| `class_name` | `str` | Detected defect class. |
| `severity` | `str` | `low`, `medium`, `high` or `critical`. |
| `visual_characteristics` | `str` | Morphological description of the defect. |
| `probable_cause` | `str` | Technical root-cause hypothesis. |
| `recommended_action` | `str` | Suggested corrective action. |

---

## `08` · Project structure

```text
VQA-QUALITY-CONTROL/
├── main.py                   # FastAPI application and route definitions
├── detector.py               # VisualInspector: YOLOv8 wrapper and ROI extraction
├── vlm_analyst.py            # LocalVLMAnalyst: Ollama/Qwen3-VL client and prompt logic
├── requirements.txt          # Python dependencies
├── frontend/
│   ├── src/
│   │   ├── App.jsx           # Main UI and pipeline orchestration
│   │   ├── index.css         # Global styles and design system
│   │   └── components/
│   │       └── InspectionCanvas.jsx
│   │                           # Image and bounding-box canvas renderer
│   ├── package.json
│   └── vite.config.js
└── runs/                     # YOLOv8 training outputs and model weights
```

---

## `09` · Model training

The custom YOLOv8 model was trained on a PCB defect dataset. The repository includes the following training and evaluation scripts:

| Script | Purpose |
|:--|:--|
| `train_pcb.py` | Fine-tunes the YOLOv8 model on the PCB defect dataset. |
| `evaluate_model.py` | Evaluates the trained model and its metrics. |

The trained weights used by the API must be available at the path configured in `main.py` (see [Getting started](#06--getting-started)).

---

## `10` · License and usage

This project is provided for **research and educational purposes**.

---

<div align="center">

**VQA QUALITY CONTROL**

<sub>Computer vision · Visual inspection · Local multimodal AI</sub>

</div>
