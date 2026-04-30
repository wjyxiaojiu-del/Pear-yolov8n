"""
评估梨检测模型
用法: python scripts/evaluate.py
"""

from ultralytics import YOLO
import torch, random, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

MODEL = Path(r"C:\Users\wangjunyi\Desktop\梨子\pear_detector\models\best.pt")
TEST_DIR = Path(r"C:\Users\wangjunyi\Desktop\梨子\pear_detector\data\images\test")
OUT = Path(r"C:\Users\wangjunyi\Desktop\梨子\pear_detector\results")

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    
    # 测试集评估
    metrics = model.val(data=r"C:\Users\wangjunyi\Desktop\梨子\pear_detector\data\data.yaml",
                        split='test', batch=16, imgsz=640,
                        device='cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"\nTest Results:\n  Precision: {metrics.box.mp:.4f}\n  Recall: {metrics.box.mr:.4f}\n  mAP@0.5: {metrics.box.map50:.4f}\n  mAP@0.5:0.95: {metrics.box.map:.4f}")
    
    # 可视化检测结果
    images = sorted(TEST_DIR.glob("*.*"))
    samples = random.sample(images, min(12, len(images)))
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, img_path in zip(axes.flatten(), samples):
        r = model(str(img_path), conf=0.25, iou=0.5)[0]
        ax.imshow(plt.imread(str(img_path)))
        if r.boxes is not None:
            for box in r.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                conf = box.conf[0].item()
                ax.add_patch(patches.Rectangle((x1,y1),x2-x1,y2-y1,linewidth=2,edgecolor='lime',facecolor='none'))
                ax.text(x1,y1-5,f'pear {conf:.2f}',color='lime',fontsize=8,fontweight='bold',
                        bbox=dict(facecolor='black',alpha=0.5,edgecolor='none',pad=1))
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(OUT/"test_results.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Results saved to {OUT}")
