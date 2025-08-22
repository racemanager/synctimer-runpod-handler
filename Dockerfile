# SyncTimer.ai RunPod Handler
FROM ultralytics/ultralytics:latest

# Install RunPod SDK
RUN pip install runpod

# Copy the handler
COPY handler.py /app/handler.py

# Set working directory
WORKDIR /app

# Run the handler
CMD ["python", "handler.py"]
