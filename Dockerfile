# SyncTimer.ai RunPod Handler
FROM ultralytics/ultralytics:latest

# Install RunPod SDK
RUN pip install runpod

# Download YOLOv8 Nano model during build (ensures it's always available)
RUN python -c "from ultralytics import YOLO; print('🚀 Downloading YOLOv8n model...'); YOLO('yolov8n.pt'); print('✅ YOLOv8n model cached')"

# Copy the handler
COPY handler.py /app/handler.py

# Set working directory
WORKDIR /app

# Run the handler
CMD ["python", "handler.py"]
