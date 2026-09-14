import httpx
import json
import asyncio

API_URL = "http://localhost:8000"

async def test_full_pipeline(image_path: str):
    async with httpx.AsyncClient(timeout=120.0) as client:
        #teste de Deteção Rápida
        print("-> 1. A enviar imagem para /api/detect...")
        with open(image_path, "rb") as f:
            files = {"file": ("test.jpg", f, "image/jpeg")}
            data = {"confidence_threshold": 0.25, "padding_pct": 0.15}
            res = await client.post(f"{API_URL}/api/detect", files=files, data=data)
            
        if res.status_code != 200:
            print(f"Erro na deteção: {res.text}")
            return

        detection_data = res.json()
        total = detection_data["total_detections"]
        print(f"   Deteções recebidas: {total}")

        if total == 0:
            print("Sem anomalias para explicar.")
            return

        # preparar payload para Streaming SSE
        items_payload = [
            {
                "defect_id": d["id"],
                "class_name": d["class_name"],
                "roi_base64": d["roi_base64"],
                "context": "Verificação de fadiga e defeitos de maquinagem."
            }
            for d in detection_data["detections"]
        ]

        print("\n-> 2. A subscrever stream em /api/explain-stream...")
        #consumo de Server-Sent Events com httpx
        async with client.stream("POST", f"{API_URL}/api/explain-stream", json={"items": items_payload}) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    raw_data = line[len("data: "):]
                    data_obj = json.loads(raw_data)
                    
                    if "severity" in data_obj:
                        print(f"\n[Evento: Defeito #{data_obj['defect_id']}]")
                        print(f"   Gravidade: {data_obj['severity'].upper()}")
                        print(f"   Aspeto: {data_obj['visual_characteristics']}")
                        print(f"   Causa: {data_obj['probable_cause']}")
                        print(f"   Ação: {data_obj['recommended_action']}")
                    else:
                        print(f"[Notificação]: {data_obj.get('message', data_obj)}")

if __name__ == "__main__":
    import sys
    img = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    asyncio.run(test_full_pipeline(img))