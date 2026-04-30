"""
训练梨检测模型
用法: python scripts/train.py
"""

from ultralytics import YOLO
import torch

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using: {device}")
    
    model = YOLO('yolov8n.pt')
    model.train(
        data=r"C:\Users\wangjunyi\Desktop\梨子\pear_detector\data\data.yaml",
        epochs=150, patience=30, batch=16, imgsz=640,
        device=device, workers=0,
        optimizer='AdamW', lr0=0.001, lrf=0.01,
        project=r"C:\Users\wangjunyi\Desktop\梨子\pear_detector",
        name='training', exist_ok=True, verbose=True,
    )
