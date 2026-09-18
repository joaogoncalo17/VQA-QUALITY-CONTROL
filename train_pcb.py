from ultralytics import YOLO
import torch

def run_training():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"-> Dispositivo selecionado: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    model = YOLO("yolov8n.pt")
    yaml_path = "C:/Users/al78887/Desktop/A-MoVeR/TRAIN_PCB/dataset_pcb/data.yaml"

    results = model.train(
        data=yaml_path,
        epochs=50,
        imgsz=640,
        batch=16 if device == 0 else 4,
        device=device,
        patience=15,
        workers=2,
        project="runs_pcb", 
        name="yolo_pcb_v1",
        save=True
    )

    print("Treino concluído!")
    print("Pesos guardados em: runs_pcb/yolo_pcb_v1/weights/best.pt")

if __name__ == "__main__":
    run_training()