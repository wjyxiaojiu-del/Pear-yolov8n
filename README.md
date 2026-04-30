# 🍐 Pear Detector — 梨目标检测系统

> 基于 YOLOv8n 的自定义梨检测模型，从数据标注到 Web Demo 的完整项目。

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-orange)
![YOLO](https://img.shields.io/badge/YOLO-v8n-brightgreen)
![Gradio](https://img.shields.io/badge/Gradio-Web%20App-purple)

---

## 📋 项目概述

本项目使用 **YOLOv8n**（300万参数轻量模型）在自建数据集上训练了一个梨目标检测模型。

- **数据集规模**：697 张图片，8289 个标注框
- **模型性能**：mAP@0.5 达到 **94.5%**，单张推理仅 **6-10ms**
- **运行平台**：支持 GPU（推荐）和 CPU

---

## 🚀 快速开始

### 1️⃣ 环境安装

```bash
pip install -r requirements.txt
```

> 💡 如需 GPU 加速（推荐），先安装 CUDA 版 PyTorch：
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
> ```

### 2️⃣ 启动 Web Demo（推荐）

```bash
# 方式一：双击 app/run.bat（Windows）
# 方式二：终端运行
python -X utf8 app/app.py
```

浏览器打开 `http://localhost:7860`，上传图片即可检测。

### 3️⃣ 从头训练（可选）

```bash
python scripts/prepare_data.py   # 准备数据
python scripts/train.py          # 训练模型（约40分钟）
python scripts/evaluate.py       # 评估模型
```

---

## 📊 性能指标

| 指标 | 验证集 | 测试集 |
|------|--------|--------|
| **mAP@0.5** | **94.5%** | **94.2%** |
| **mAP@0.5:0.95** | 54.7% | 53.4% |
| Precision | 92.0% | 92.8% |
| Recall | 86.4% | 85.5% |
| 推理速度 | — | **6-10ms/张** |

---

## 📁 项目结构

```
pear-detector/
├── 📂 data/               # 数据集（YOLO格式）
│   ├── images/            # 训练/验证/测试图片
│   ├── labels/            # 边界框标注（txt）
│   └── data.yaml          # 数据配置文件
├── 📂 app/                # Web 应用
│   ├── app.py             # Gradio 网页 Demo
│   └── run.bat            # 一键启动脚本
├── 📂 scripts/            # 核心脚本
│   ├── prepare_data.py    # 数据清洗与划分
│   ├── train.py           # 模型训练
│   └── evaluate.py        # 模型评估
├── 📂 models/             # 训练好的模型权重
├── 📂 results/            # 评估结果可视化
├── requirements.txt       # Python 依赖
├── .gitignore
└── README.md
```

---

## 🛠️ 技术栈

| 组件 | 用途 |
|------|------|
| **YOLOv8n** (Ultralytics) | 目标检测模型 |
| **PyTorch** | 深度学习框架 |
| **Gradio** | Web 交互界面 |
| **Python** | 全流程实现 |

---

## 📝 关于数据

本项目的图片来自实地拍摄，使用 [LabelImg](https://github.com/HumanSignal/labelImg) 工具进行手工标注，每张图片平均包含约 **12 个**梨的边界框。

### 数据增强策略
- Mosaic 增强（前 140 轮）
- 随机旋转（±10°）、缩放、平移
- HSV 色彩抖动
- 水平翻转（50% 概率）

---

## 📌 待办 / 可扩展方向

- [ ] 部署到 Hugging Face Spaces 在线体验
- [ ] 支持视频流实时检测
- [ ] 添加梨品种分类功能
- [ ] 移动端 ONNX 部署
- [ ] 集成到无人机果园巡检系统

---

## 📄 License

MIT
