"""
SyncTimer.ai RunPod Handler - Professional 15-30 FPS YOLOv8 Inference
"""

import runpod
import base64
import io
import time
import json
from PIL import Image
import torch

# Global variables
model = None

def load_model():
    """Load YOLOv8 model - downloads automatically on first run"""
    global model
    if model is None:
        print("🚀 Loading YOLOv8 Nano for SyncTimer.ai...")
        try:
            from ultralytics import YOLO
            model = YOLO('yolov8n.pt')  # Auto-downloads 6MB model
            
            # Optimize for GPU inference
            if torch.cuda.is_available():
                model.to('cuda')
                print(f"✅ YOLOv8n loaded on GPU: {torch.cuda.get_device_name()}")
            else:
                print("✅ YOLOv8n loaded on CPU")
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            model = None
    
    return model

def handler(event):
    """
    SyncTimer.ai Compatible Handler
    Input: {"input": {"image": "data:image/jpeg;base64,..."}}
    Output: {"predictions": [...], "fps": 25.6, ...}
    """
    
    start_total = time.time()
    
    try:
        # Load model if needed
        model = load_model()
        if model is None:
            raise Exception("Failed to load YOLOv8 model")
        
        # Parse input from SyncTimer.ai
        input_data = event.get('input', {})
        image_b64 = input_data.get('image', '')
        confidence = input_data.get('confidence', 0.5)
        target_classes = input_data.get('target_classes', [0])  # Person class
        
        # Decode image
        if image_b64.startswith('data:image'):
            image_b64 = image_b64.split(',')[1]
        
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        width, height = image.size
        
        # Run inference
        start_inference = time.time()
        
        results = model(
            image,
            conf=confidence,
            classes=target_classes,
            verbose=False,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        inference_time = time.time() - start_inference
        
        # Process results for SyncTimer.ai format
        predictions = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    # Get coordinates and confidence
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    
                    # Format for SyncTimer.ai
                    prediction = {
                        "bbox": [float(x1), float(y1), float(x2), float(y2)],
                        "confidence": conf,
                        "class_id": cls_id,
                        "class_name": model.names.get(cls_id, "unknown")
                    }
                    predictions.append(prediction)
        
        total_time = time.time() - start_total
        fps = 1.0 / total_time if total_time > 0 else 0
        
        # Return in SyncTimer.ai expected format
        response = {
            "predictions": predictions,
            "inference_time": inference_time,
            "total_time": total_time,
            "fps": fps,
            "image_width": width,
            "image_height": height,
            "device": "gpu" if torch.cuda.is_available() else "cpu",
            "model": "yolov8n",
            "detections_count": len(predictions)
        }
        
        print(f"✅ Processed frame: {fps:.1f} FPS, {len(predictions)} detections")
        return response
        
    except Exception as e:
        print(f"❌ Handler error: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            "error": str(e),
            "predictions": [],
            "fps": 0,
            "inference_time": 0,
            "image_width": 640,
            "image_height": 480
        }

# Start the serverless handler
if __name__ == "__main__":
    print("🚀 Starting SyncTimer.ai RunPod Handler...")
    runpod.serverless.start({"handler": handler})
