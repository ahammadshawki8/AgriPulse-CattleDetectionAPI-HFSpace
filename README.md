---
title: Cattle Detection API
emoji: 🐄
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 4.19.2
app_file: app.py
pinned: false
license: apache-2.0
python_version: 3.11.9
---

# Cattle Body Part Detection API

This Space provides an API for detecting cattle body parts using Grounding DINO model.

## Features

- 🎯 Zero-shot object detection
- 🐄 Detects: head, nose, eyes, ears, neck, body, legs, hooves, udder, tail
- 🚀 GPU acceleration
- 📡 REST API endpoint
- 🆓 Free hosting

## Usage

### Web Interface

Visit the Space URL and upload an image to test detection.

### API Endpoint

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
detections = result["data"][0]
print(detections)
```

### Response Format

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

## Model

- **Model**: IDEA-Research/grounding-dino-base
- **Task**: Zero-shot object detection
- **License**: Apache 2.0

## Credits

Built for cattle health monitoring system using FLIR thermal cameras.
