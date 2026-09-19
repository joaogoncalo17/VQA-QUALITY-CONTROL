import json
from typing import Optional, Literal
import httpx
from pydantic import BaseModel, Field


class DefectExplanation(BaseModel):
    defect_id: int
    class_name: str
    severity: Literal["low", "medium", "high", "critical"] = Field(
        ..., 
        description="Nível de severidade do defeito para triagem operacional"
    )
    visual_characteristics: str = Field(
        ..., 
        description="Descrição detalhada do aspeto físico, textura ou morfologia do defeito"
    )
    probable_cause: str = Field(
        ..., 
        description="Hipótese técnica de origem (ex.: desgaste mecânico, choque térmico, contaminação)"
    )
    recommended_action: str = Field(
        ..., 
        description="Ação imediata recomendada (ex.: aprovar com ressalva, retificar, descartar)"
    )


class LocalVLMAnalyst:
    def __init__(
        self, 
        model_name: str = "qwen3-vl:4b", 
        ollama_url: str = "http://localhost:11434"
    ):
        self.model_name = model_name
        self.api_url = f"{ollama_url.rstrip('/')}/api/chat"

    def _build_system_prompt(self) -> str:
        return (
            "És um engenheiro sénior de controlo de qualidade e inspeção ótica automatizada (AOI) "
            "especializado no fabrico e montagem de circuitos impressos (PCB / PCBA). "
            "A tua tarefa é inspecionar criticamente um recorte de imagem com uma anomalia detetada "
            "(ex.: curto-circuito, pista aberta, furo ausente, rebarba de cobre ou mordedura). "
            "Avalia o impacto elétrico e estrutural no circuito. Deves responder OBRIGATORIAMENTE num "
            "objeto JSON válido com as seguintes chaves exatas: 'severity', 'visual_characteristics', "
            "'probable_cause', 'recommended_action'. "
            "O campo 'severity' só pode conter um destes valores: 'low', 'medium', 'high', 'critical'."  )

    async def analyze_crop(
        self, 
        defect_id: int, 
        class_name: str, 
        roi_base64: str,
        additional_context: Optional[str] = None
    ) -> DefectExplanation:
        context_str = additional_context or "Placa de circuito impresso em linha de montagem industrial."
        
        user_prompt = (
            f"Anomalia identificada pelo detetor: '{class_name}'.\n"
            f"Contexto: {context_str}\n"
            "Avalia a continuidade das pistas de cobre, integridade da máscara de solda, "
            "presença de pontes condutoras ou contaminação.\n"
            "Retorna a análise exclusivamente em formato JSON."
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self._build_system_prompt()},
                {
                    "role": "user",
                    "content": user_prompt,
                    "images": [roi_base64]
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.15
            }
        }
        # Timeout alargado para permitir inferência em CPU ou GPUs modestas
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(self.api_url, json=payload)
            response.raise_for_status()
            
            raw_response = response.json()
            content_str = raw_response["message"]["content"]
            
            # Parse do JSON retornado pelo VLM
            data = json.loads(content_str)
            
            return DefectExplanation(
                defect_id=defect_id,
                class_name=class_name,
                severity=data.get("severity", "medium").lower(),
                visual_characteristics=data.get("visual_characteristics", "Não detalhado."),
                probable_cause=data.get("probable_cause", "Causa indeterminada por inspeção visual."),
                recommended_action=data.get("recommended_action", "Inspeção manual necessária.")
            )