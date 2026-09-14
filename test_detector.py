import sys 
from detector import VisualInspector

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_detector.py <path_to_image>")
        return

    image_path = sys.argv[1]
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    
    inspector = VisualInspector(model_path="yolov8n.pt", device="cpu")

    print(f"A analisar imagem: {image_path}...")
    result = inspector.inspect(image_bytes, confidence_threshold=0.3)

    print(f"\nDimensões da imagem: {result.image_width}x{result.image_height}")
    print(f"Total de anomalias/objetos detetados: {result.total_detections}\n")

    for det in result.detections:
        print(f"[{det.id}] Classe: {det.class_name} | Confiança: {det.confidence * 100:.1f}%")
        print(f"    Coordenadas: {det.box}")
        print(f"    Tamanho do payload Base64 da ROI: {len(det.roi_base64)} caracteres\n")

if __name__ == "__main__":
    main()