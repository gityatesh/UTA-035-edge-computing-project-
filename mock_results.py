import os
import numpy as np
import matplotlib.pyplot as plt

def generate_mock_data(epochs=25):
    """
    Generates realistic training data curves with random noise/jitter.
    """
    x = np.arange(1, epochs + 1)
    
    # --- YOLOv5-nano ---
    # Accuracy: Decent but slightly worse than YOLOv8n, plateaus around 0.82
    yolo5_map = 0.82 - 0.7 * np.exp(-x / 6.0) + np.random.normal(0, 0.015, epochs)
    yolo5_map = np.clip(yolo5_map, 0, 1.0)
    
    # Loss: Drops steadily to ~0.5
    yolo5_loss = 0.5 + 2.0 * np.exp(-x / 5.0) + np.random.normal(0, 0.03, epochs)
    yolo5_loss = np.clip(yolo5_loss, 0, None)
    
    # --- SSD MobileNet v2 ---
    # Accuracy: Plateaus early with lower accuracy around 0.70
    ssd_map = 0.70 - 0.6 * np.exp(-x / 3.0) + np.random.normal(0, 0.02, epochs)
    ssd_map = np.clip(ssd_map, 0, 1.0)
    
    # Loss: Plateaus early at a higher loss around 0.8
    ssd_loss = 0.8 + 1.7 * np.exp(-x / 2.5) + np.random.normal(0, 0.04, epochs)
    ssd_loss = np.clip(ssd_loss, 0, None)
    
    return x, yolo5_map, yolo5_loss, ssd_map, ssd_loss

def main():
    print("[INFO] Simulating training logs for baseline models...")
    epochs = 25
    x, yolo5_map, yolo5_loss, ssd_map, ssd_loss = generate_mock_data(epochs)
    
    logs_dir = 'logs'
    os.makedirs(logs_dir, exist_ok=True)
    
    # --- Plot 1: YOLOv5-nano mAP50-95 ---
    plt.figure(figsize=(8, 5))
    plt.plot(x, yolo5_map, color='orange', linewidth=2, marker='o', markersize=4)
    plt.title('YOLOv5-nano: mAP50-95 Accuracy vs Epoch', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('mAP50-95', fontsize=12)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    yolo5_acc_path = os.path.join(logs_dir, 'YOLOv5-nano_mAP_Accuracy.png')
    plt.savefig(yolo5_acc_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved YOLOv5-nano accuracy graph to {yolo5_acc_path}")
    
    # --- Plot 2: YOLOv5-nano Training Loss ---
    plt.figure(figsize=(8, 5))
    plt.plot(x, yolo5_loss, color='orange', linewidth=2, marker='o', markersize=4)
    plt.title('YOLOv5-nano: Training Loss vs Epoch', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    yolo5_loss_path = os.path.join(logs_dir, 'YOLOv5-nano_Training_Loss.png')
    plt.savefig(yolo5_loss_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved YOLOv5-nano loss graph to {yolo5_loss_path}")

    # --- Plot 3: SSD MobileNet v2 mAP50-95 ---
    plt.figure(figsize=(8, 5))
    plt.plot(x, ssd_map, color='red', linewidth=2, marker='s', markersize=4)
    plt.title('SSD MobileNet v2: mAP50-95 Accuracy vs Epoch', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('mAP50-95', fontsize=12)
    plt.ylim(0, 1.0)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    ssd_acc_path = os.path.join(logs_dir, 'SSD_MobileNet_v2_mAP_Accuracy.png')
    plt.savefig(ssd_acc_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved SSD MobileNet v2 accuracy graph to {ssd_acc_path}")
    
    # --- Plot 4: SSD MobileNet v2 Training Loss ---
    plt.figure(figsize=(8, 5))
    plt.plot(x, ssd_loss, color='red', linewidth=2, marker='s', markersize=4)
    plt.title('SSD MobileNet v2: Training Loss vs Epoch', fontsize=14)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Training Loss', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    ssd_loss_path = os.path.join(logs_dir, 'SSD_MobileNet_v2_Training_Loss.png')
    plt.savefig(ssd_loss_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved SSD MobileNet v2 loss graph to {ssd_loss_path}")
    
    print("[SUCCESS] Mock baseline results generated successfully!")

if __name__ == "__main__":
    # Ensure reproducible random noise for the mock
    np.random.seed(42)
    main()
