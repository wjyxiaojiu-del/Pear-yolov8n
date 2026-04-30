"""
🍐 Pear Detector - 梨检测 Web 应用
启动: python app/app.py
"""

import gradio as gr
from ultralytics import YOLO
from PIL import Image, ImageDraw
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "models" / "best.pt"
model = YOLO(str(MODEL_PATH))

def draw_boxes(image, boxes, confs):
    img = image.copy()
    draw = ImageDraw.Draw(img)
    for box, conf in zip(boxes, confs):
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 118), width=3)
        label = f"pear {conf:.2f}"
        bbox = draw.textbbox((x1, y1-22), label)
        draw.rectangle(bbox, fill=(0, 0, 0, 200))
        draw.text((x1, y1-22), label, fill=(0, 255, 100))
    return img

def detect(image, conf_thresh):
    if image.mode != 'RGB': image = image.convert('RGB')
    result = model(np.array(image), conf=conf_thresh, iou=0.5)[0]
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        return draw_boxes(image, boxes, confs), f"Detected {len(boxes)} pears"
    return image, "No pears detected. Try lowering confidence."

with gr.Blocks(title="Pear Detector", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🍐 Pear Detector\nReal-time pear detection with YOLOv8n")
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload Image", height=400)
            conf = gr.Slider(0.1, 0.9, 0.25, step=0.05, label="Confidence Threshold")
            btn = gr.Button("Detect Pears 🚀", variant="primary")
        with gr.Column():
            img_out = gr.Image(type="pil", label="Detection Result", height=400)
            txt = gr.Textbox(label="Result")
    btn.click(detect, [img_in, conf], [img_out, txt])
    gr.Markdown("### Model: YOLOv8n | mAP@0.5: 94.5% | 697 training images")

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860)
