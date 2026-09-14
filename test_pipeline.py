import asyncio
import sys
from detector import VisualInspector
from vlm_analyst import LocalVLMAnalyst

async def main():
    if len(sys.argv) < 2:
        print("Uso: python test_pipeline.py <imagem_para_testar.jpg>")
        return

    image_path = sys.argv[1]
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    # 1. Perceção Rápida (YOLO)
    print("-> 1. A correr deteção rápida com YOLO...")
    inspector = VisualInspector(model_path="yolov8n.pt", device="cpu")
    inspection = inspector.inspect(image_bytes, confidence_threshold=0.25)
    print(f"   Deteções encontradas: {inspection.total_detections}")

    if inspection.total_detections == 0:
        print("Nenhuma anomalia/objeto detetado para análise.")
        return

    # 2. Raciocínio Visual com VLM Local
    print("\n-> 2. A inicializar o analista VLM local (Ollama)...")
    analyst = LocalVLMAnalyst(model_name="qwen3-vl:4b")

    for det in inspection.detections:
        print(f"\n--- A analisar defeito #{det.id} ({det.class_name} | Confiança: {det.confidence:.2f}) ---")
        try:
            report = await analyst.analyze_crop(
                defect_id=det.id,
                class_name=det.class_name,
                roi_base64=det.roi_base64,
                additional_context="Peça metálica sob tensão mecânica contínua."
            )
            print(f"   [Severidade]: {report.severity.upper()}")
            print(f"   [Características Visuais]: {report.visual_characteristics}")
            print(f"   [Causa Provável]: {report.probable_cause}")
            print(f"   [Ação Recomendada]: {report.recommended_action}")
        except Exception as e:
            print(f"   Erro ao analisar com VLM: {e}")

if __name__ == "__main__":
    asyncio.run(main())