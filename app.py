"""
Cattle Body Part Detection API
HuggingFace Space with Gradio API
Hosts Grounding DINO model and provides REST API endpoint
"""
import gradio as gr
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import json
import io
import base64

print("🚀 Loading Grounding DINO model...")

# Load model once at startup
MODEL_ID = "IDEA-Research/grounding-dino-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"📦 Device: {DEVICE}")
print(f"📦 Loading processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print(f"📦 Loading model...")
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)

print("✅ Model loaded successfully!")

# Text prompt for cattle body parts
TEXT_PROMPT = "cow head. cow nose. cow eye. cow ear. cow neck. cow body. cow leg. cow hoof. cow udder. cow tail."

def detect_cattle_parts(image, threshold=0.3):
    """
    Detect cattle body parts in image
    
    Args:
        image: PIL Image
        threshold: Detection confidence threshold
        
    Returns:
        JSON string with detections
    """
    print(f"🔍 Processing image: {image.size}")
    
    # Process image
    inputs = processor(images=image, text=TEXT_PROMPT, return_tensors="pt").to(DEVICE)
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process results
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=threshold,
        text_threshold=threshold,
        target_sizes=[image.size[::-1]]
    )
    
    # Format detections
    detections = []
    body_parts = {}
    
    for score, label, box in zip(results[0]["scores"], results[0]["labels"], results[0]["boxes"]):
        # Convert to standard format
        bbox = [int(x) for x in box.tolist()]
        
        detection = {
            "label": label,
            "confidence": float(score),
            "bbox": bbox  # [x1, y1, x2, y2]
        }
        detections.append(detection)
        
        # Group by body part (normalize label)
        part_name = label.lower().replace("cow ", "").strip()
        
        # Handle multiple legs
        if "leg" in part_name or "hoof" in part_name:
            existing_legs = [k for k in body_parts.keys() if "leg" in k]
            part_name = f"leg_{len(existing_legs) + 1}"
        
        body_parts[part_name] = bbox
    
    result = {
        "success": True,
        "detections": detections,
        "body_parts": body_parts,
        "count": len(detections)
    }
    
    print(f"✅ Detected {len(detections)} body parts")
    
    return json.dumps(result, indent=2)


def detect_from_base64(image_base64, threshold=0.3):
    """
    Detect from base64 encoded image (for API calls)
    
    Args:
        image_base64: Base64 encoded image string
        threshold: Detection confidence threshold
        
    Returns:
        JSON string with detections
    """
    try:
        # Decode base64
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes))
        
        # Process
        return detect_cattle_parts(image, threshold)
        
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": str(e)
        })


# Create Gradio interface with API support
with gr.Blocks(title="Cattle Detection API") as demo:
    gr.Markdown("""
    # 🐄 Cattle Body Part Detection API
    
    This API detects cattle body parts using Grounding DINO model.
    
    ## Detected Parts:
    - Head, Nose, Eyes, Ears
    - Neck, Body
    - Legs, Hooves
    - Udder, Tail
    
    ## Usage:
    
    ### Web Interface:
    Upload an image below to test the detection.
    
    ### API Endpoint:
    ```python
    import requests
    import base64
    
    # Read and encode image
    with open("cow.jpg", "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode()
    
    # Call API
    response = requests.post(
        "https://YOUR_USERNAME-cattle-detection-api.hf.space/api/predict",
        json={"data": [image_base64, 0.3]}
    )
    
    result = response.json()
    print(result["data"][0])  # JSON with detections
    ```
    
    ### Response Format:
    ```json
    {
        "success": true,
        "detections": [
            {
                "label": "cow head",
                "confidence": 0.85,
                "bbox": [100, 150, 300, 400]
            }
        ],
        "body_parts": {
            "head": [100, 150, 300, 400],
            "body": [200, 300, 600, 800]
        },
        "count": 5
    }
    ```
    """)
    
    with gr.Tab("Image Upload"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Cow Image")
                threshold_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.3,
                    step=0.1,
                    label="Detection Threshold"
                )
                detect_btn = gr.Button("Detect Body Parts", variant="primary")
            
            with gr.Column():
                output_json = gr.JSON(label="Detection Results")
        
        detect_btn.click(
            fn=lambda img, th: json.loads(detect_cattle_parts(img, th)),
            inputs=[image_input, threshold_slider],
            outputs=output_json
        )
    
    with gr.Tab("Base64 API"):
        gr.Markdown("### For programmatic access, use base64 encoded images")
        with gr.Row():
            with gr.Column():
                base64_input = gr.Textbox(
                    label="Base64 Encoded Image",
                    placeholder="Paste base64 string here...",
                    lines=5
                )
                threshold_slider2 = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.3,
                    step=0.1,
                    label="Detection Threshold"
                )
                detect_btn2 = gr.Button("Detect", variant="primary")
            
            with gr.Column():
                output_json2 = gr.JSON(label="Detection Results")
        
        detect_btn2.click(
            fn=lambda b64, th: json.loads(detect_from_base64(b64, th)),
            inputs=[base64_input, threshold_slider2],
            outputs=output_json2
        )
    
    gr.Markdown("""
    ---
    ### Model Information:
    - **Model**: IDEA-Research/grounding-dino-base
    - **Task**: Zero-shot object detection
    - **Device**: GPU (if available)
    - **Threshold**: Adjustable (default 0.3)
    
    ### API Features:
    - ✅ REST API endpoint
    - ✅ Base64 image support
    - ✅ JSON response format
    - ✅ Adjustable threshold
    - ✅ GPU acceleration
    - ✅ Free hosting on HuggingFace
    """)

# Launch with API enabled
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
