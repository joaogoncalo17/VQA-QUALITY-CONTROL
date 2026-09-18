import io
import base64
from typing import List, Tuple
from PIL import Image
from pydantic import BaseModel, Field
from ultralytics import YOLO


class DetectionBox(BaseModel):
    id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2) em pixeis absolutos
    roi_base64: str  # Crop em formato Base64 PNG pronto para o VLM


class InspectionResult(BaseModel):
    image_width: int
    image_height: int
    total_detections: int
    detections: List[DetectionBox]


class VisualInspector:
    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cpu"):
        """
        Inicializa o modelo YOLO.
        'device="cpu"' liberta toda a VRAM para o VLM local correr sem conflitos.
        """
        self.model = YOLO(model_path)
        self.device = device

    @staticmethod
    def _apply_padding_and_crop(
        image: Image.Image,
        box: Tuple[int, int, int, int],
        padding_pct: float = 0.15
    ) -> Image.Image:
        """
        Adiciona uma margem proporcional à volta da bounding box para
        dar contexto visual ao VLM (evita cortar extremidades de fendas/defeitos).
        """
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1

        pad_x = int(w * padding_pct)
        pad_y = int(h * padding_pct)

        # Garante que os limites não ultrapassam as dimensões da imagem original
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(image.width, x2 + pad_x)
        crop_y2 = min(image.height, y2 + pad_y)

        return image.crop((crop_x1, crop_y1, crop_x2, crop_y2))

    @staticmethod
    def _image_to_base64(image: Image.Image) -> str:
        """Converte um objeto PIL.Image para string Base64 PNG."""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def inspect(
        self,
        image_bytes: bytes,
        confidence_threshold: float = 0.25,
        padding_pct: float = 0.15
    ) -> InspectionResult:
        """
        Executa a deteção rápida e devolve os metadados com as respetivas ROIs.
        """
        # Carrega a imagem diretamente a partir do stream de bytes
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_w, img_h = image.size

        # Inferência com YOLO
        results = self.model.predict(
            source=image,
            conf=confidence_threshold,
            device=self.device,
            verbose=False
        )

        detections: List[DetectionBox] = []
        det_id = 1

        for r in results:
            boxes = r.boxes
            for b in boxes:
                # Coordenadas inteiras absolutas (x1, y1, x2, y2)
                coords = tuple(map(int, b.xyxy[0].tolist()))
                cls_id = int(b.cls[0].item())
                class_name = self.model.names[cls_id]   
                confidence = round(float(b.conf[0].item()), 3)

                # Extrai a ROI com contexto
                roi_image = self._apply_padding_and_crop(
                    image, coords, padding_pct=padding_pct
                )
                roi_b64 = self._image_to_base64(roi_image)

                detections.append(
                    DetectionBox(
                        id=det_id,
                        class_name=class_name,
                        confidence=confidence,
                        box=coords,
                        roi_base64=roi_b64
                    )
                )
                det_id += 1

        return InspectionResult(
            image_width=img_w,
            image_height=img_h,
            total_detections=len(detections),
            detections=detections
        )