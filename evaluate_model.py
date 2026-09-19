from ultralytics import YOLO

# 1. Carrega o melhor checkpoint do treino
model = YOLO("runs/detect/runs_pcb/yolo_pcb_v1-3/weights/best.pt")

# 2. Executa a validação no dataset (usa o data.yaml que configuraste)
metrics = model.val(data="C:/Users/al78887/Desktop/A-MoVeR/TRAIN_PCB/dataset_pcb/data.yaml")

print("\n" + "="*50)
print("           MÉTRICAS GERAIS DO MODELO")
print("="*50)
print(f"Precision (P):       {metrics.box.mp:.4f}")
print(f"Recall (R):          {metrics.box.mr:.4f}")
print(f"mAP@50:              {metrics.box.map50:.4f}")
print(f"mAP@50-95:           {metrics.box.map:.4f}")

print("\n" + "="*50)
print("         MÉTRICAS POR CLASSE (mAP@50)")
print("="*50)
for i, class_name in enumerate(model.names.values()):
    class_map50 = metrics.box.maps[i]  # mAP50 por classe
    print(f" - {class_name:<20}: {class_map50:.4f}")