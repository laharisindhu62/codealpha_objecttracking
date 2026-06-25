import gradio as gr
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

model = YOLO("yolov8n.pt")

def detect_and_track(image):
    if image is None:
        return None, "No input received!"

    img_array = np.array(Image.fromarray(image).convert("RGB"))
    results = model.track(img_array, conf=0.25, persist=True)

    annotated = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    names = results[0].names
    boxes = results[0].boxes

    label = ""
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            obj_name = names[int(box.cls)]
            track_id = int(box.id) if box.id is not None else "N/A"
            conf = float(box.conf)
            label += f"ID:{track_id}  {obj_name}  ({conf:.0%})\n"

    if not label:
        label = "No objects detected!"

    return annotated_rgb, label


css = """
* {
    font-family: 'Segoe UI', sans-serif !important;
}
body, .gradio-container {
    background: linear-gradient(135deg, #e8f4fd 0%, #d6eaf8 50%, #ebf5fb 100%) !important;
    min-height: 100vh;
}
.gr-button-primary {
    background: linear-gradient(90deg, #1a6fa8, #2e86c1) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    padding: 10px 24px !important;
}
.gr-button-primary:hover {
    background: linear-gradient(90deg, #155d8f, #1a6fa8) !important;
    transform: translateY(-1px) !important;
}
.gr-button-secondary {
    background: white !important;
    color: #1a6fa8 !important;
    border: 1.5px solid #1a6fa8 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
}
.gr-panel, .gr-box {
    background: white !important;
    border: 1px solid #d4e6f1 !important;
    border-radius: 12px !important;
    box-shadow: 0 2px 12px rgba(26,111,168,0.08) !important;
}
.gr-input, .gr-textbox textarea {
    background: #f4f9fd !important;
    border: 1.5px solid #aed6f1 !important;
    border-radius: 8px !important;
    color: #1a3a52 !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}
.gr-tab-nav button {
    color: #1a6fa8 !important;
    font-weight: 600 !important;
    border-bottom: 2px solid transparent !important;
}
.gr-tab-nav button.selected {
    border-bottom: 2px solid #1a6fa8 !important;
    color: #1a3a52 !important;
}
footer { display: none !important; }
"""

with gr.Blocks(css=css, title="🎯 Object Detection & Tracking") as demo:

    # ── HEADER ──
    gr.HTML("""
    <div style='
        text-align: center;
        padding: 32px 20px 16px 20px;
        background: linear-gradient(135deg, #1a6fa8, #2e86c1);
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(26,111,168,0.25);
    '>
        <h1 style='
            color: white;
            font-size: 2em;
            margin: 0 0 8px 0;
            letter-spacing: 1px;
            font-weight: 700;
        '>
            🎯 Real-Time Object Detection & Tracking
        </h1>
        <p style='
            color: #d6eaf8;
            font-size: 0.95em;
            margin: 0 0 6px 0;
        '>
            YOLOv8 + ByteTrack — Upload image or use live webcam
        </p>
        <p style='
            color: #aed6f1;
            font-size: 0.78em;
            margin: 0;
            letter-spacing: 1px;
        '>
            LAHARI SINDHU | AI & Computer Vision
        </p>
    </div>
    """)

    with gr.Tabs():

        # ── TAB 1: IMAGE UPLOAD ──
        with gr.TabItem("📁  Upload Image"):
            gr.HTML("""
            <p style='color:#2e86c1; font-size:0.88em;
                      margin: 8px 0 16px 0; font-weight:500;'>
                Upload any image — detects & tracks all objects instantly!
            </p>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    img_input = gr.Image(
                        type="numpy",
                        label="📤 Upload Image",
                        sources=["upload"],
                        height=360
                    )
                    with gr.Row():
                        clear_btn = gr.Button("🗑️  Clear", variant="secondary")
                        submit_btn = gr.Button("🚀  Detect & Track", variant="primary")

                with gr.Column(scale=1):
                    img_output = gr.Image(
                        label="✅ Detected & Tracked Objects",
                        height=360
                    )
                    img_ids = gr.Textbox(
                        label="📋  Tracking IDs",
                        lines=7,
                        interactive=False,
                        placeholder="Detection results appear here..."
                    )

            submit_btn.click(
                fn=detect_and_track,
                inputs=img_input,
                outputs=[img_output, img_ids]
            )
            clear_btn.click(
                fn=lambda: (None, None, ""),
                outputs=[img_input, img_output, img_ids]
            )

        # ── TAB 2: LIVE WEBCAM ──
        with gr.TabItem("📷  Live Webcam"):
            gr.HTML("""
            <p style='color:#2e86c1; font-size:0.88em;
                      margin: 8px 0 16px 0; font-weight:500;'>
                Live webcam — automatic real-time detection, no button needed!
            </p>
            """)
            with gr.Row():
                with gr.Column(scale=1):
                    webcam_input = gr.Image(
                        type="numpy",
                        label="📹  Live Webcam Feed",
                        sources=["webcam"],
                        streaming=True,
                        height=360
                    )

                with gr.Column(scale=1):
                    webcam_output = gr.Image(
                        label="✅  Live Detection Output",
                        height=360
                    )
                    webcam_ids = gr.Textbox(
                        label="📋  Live Tracking IDs",
                        lines=7,
                        interactive=False,
                        placeholder="Live IDs appear here automatically..."
                    )

            webcam_input.stream(
                fn=detect_and_track,
                inputs=webcam_input,
                outputs=[webcam_output, webcam_ids]
            )

    # ── FOOTER ──
    gr.HTML("""
    <div style='
        text-align: center;
        margin-top: 24px;
        padding: 16px;
        background: white;
        border-radius: 12px;
        border: 1px solid #d4e6f1;
        box-shadow: 0 2px 8px rgba(26,111,168,0.06);
    '>
        <p style='color:#2e86c1; margin:0; font-size:0.82em; font-weight:500;'>
            🤖 Models: YOLOv8n &nbsp;|&nbsp;
            🔁 Tracker: ByteTrack &nbsp;|&nbsp;
            🏷️ Labels: COCO 80 classes &nbsp;|&nbsp;
            👩‍💻 Lahari Sindhu
        </p>
    </div>
    """)

demo.launch()