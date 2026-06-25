# 🎯 Real-Time Object Detection & Tracking

A computer vision web app that performs real-time object detection and tracking using **YOLOv8** and **ByteTrack**, built with **Gradio**.

🔗 **Live Demo**: [Hugging Face Space](https://huggingface.co/spaces/Laharisindhu/object-detection)

---

## ✨ Features

- 📁 **Image Upload** — Upload any image and instantly detect & track all objects
- 📷 **Live Webcam** — Real-time detection via webcam stream (no button needed)
- 🏷️ **80 Object Classes** — Detects all COCO dataset classes (people, cars, animals, etc.)
- 🔁 **Object Tracking** — Assigns unique tracking IDs to each detected object
- 📋 **Tracking Results** — Displays object name, track ID, and confidence score

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| [YOLOv8](https://github.com/ultralytics/ultralytics) | Object detection model |
| ByteTrack | Multi-object tracking algorithm |
| [Gradio](https://gradio.app/) | Web UI framework |
| OpenCV | Image processing |
| PyTorch | Deep learning backend |
| Pillow / NumPy | Image handling |

---

## 📁 Project Structure

```
object-detection/
│
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/object-detection.git
cd object-detection
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```

Then open your browser at `http://localhost:7860`

---

## 📦 Requirements

```
gradio>=4.0.0
ultralytics>=8.3.0
torch==2.5.1
torchvision==0.20.1
torchaudio==2.5.1
opencv-python-headless
Pillow
numpy
```

---

## 🖼️ How It Works

1. User uploads an image or enables webcam
2. Image is passed to **YOLOv8n** model for detection
3. **ByteTrack** assigns a unique ID to each detected object
4. Annotated image is returned with bounding boxes and labels
5. Tracking results (ID, class, confidence) are displayed as text

---

## 👩‍💻 Author

**Lahari Sindhu**  
AI & Computer Vision  

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
