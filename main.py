import json
import asyncio
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel

from detector import VisualInspector, InspectionResult
from vlm_analyst import LocalVLMAnalyst, DefectExplanation

app = FastAPI(
    title="Visual Inspection VQA API",
    version="1.0.0",
    description="Pipeline de Controlo de Qualidade Visual com YOLO e VLM Local"
)

#configuração de cors para permitir comunicação com frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_WEIGHTS_PATH = "runs/detect/runs_pcb/yolo_pcb_v1-3/weights/best.pt"

#instanciar motores 
inspector = VisualInspector(model_path=MODEL_WEIGHTS_PATH, device="cpu")
analyst = LocalVLMAnalyst(model_name="qwen3-vl:4b")

class DefectStreamRequest(BaseModel):
    defect_id: int
    class_name: str
    roi_base64: str
    context: Optional[str] = "Inspeção visual de rotina de componente mecânico."


class BatchAnalysisRequest(BaseModel):
    items: List[DefectStreamRequest]


@app.get("/api/health")
async def health_check():
    """Verificação do estado do serviço e das instâncias de IA."""
    return {"status": "ok", "detector": "ready", "vlm": analyst.model_name}


@app.post("/api/detect", response_model=InspectionResult)
async def detect_objects(
    file: UploadFile = File(...),
    confidence_threshold: float = Form(0.25),
    padding_pct: float = Form(0.15)
):
    """
    recebe a imagem, corre o YOLO e retorna as bounding boxes e crops em Base64.
    resposta rápida (< 100ms em CPU para imagens standard).
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="O ficheiro submetido não é uma imagem válida.")

    image_bytes = await file.read()
    try:
        #execução síncrona do YOLO descarregada para uma thread pool para não bloquear o event loop
        result = await asyncio.to_thread(
            inspector.inspect,
            image_bytes=image_bytes,
            confidence_threshold=confidence_threshold,
            padding_pct=padding_pct
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Falha no processamento de visão: {str(e)}")

@app.post("/api/explain-stream")
async def stream_explanations(payload: BatchAnalysisRequest):
    """
    transmite eventos SSE com a explicação de cada anomalia à medida que o VLM a produz.
    """
    async def event_generator():
        yield {
            "event": "start",
            "data": json.dumps({"message": f"Início da análise com {analyst.model_name}", "total": len(payload.items)})
        }

        for item in payload.items:
            try:
                #chama o VLM local de forma assíncrona para analisar o crop
                explanation: DefectExplanation = await analyst.analyze_crop(
                    defect_id=item.defect_id,
                    class_name=item.class_name,
                    roi_base64=item.roi_base64,
                    additional_context=item.context
                )
                
                #emite o evento SSE com o parecer estruturado do defeito
                yield {
                    "event": "explanation",
                    "data": explanation.model_dump_json()
                }
            except Exception as err:
                #notifica o cliente se um crop específico falhar sem interromper os restantes
                yield {
                    "event": "error",
                    "data": json.dumps({
                        "defect_id": item.defect_id,
                        "error": str(err)
                    })
                }

        yield {
            "event": "complete",
            "data": json.dumps({"message": "Todas as análises foram concluídas com sucesso."})
        }

    return EventSourceResponse(event_generator())