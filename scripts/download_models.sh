#!/bin/bash

# Create models directory if it doesn't exist
mkdir -p ../models

# Download YOLO v11 model
wget -O ../models/yolo_v11.weights https://example.com/path/to/yolo_v11.weights

# Download SAM3 model
wget -O ../models/sam3_model.pth https://example.com/path/to/sam3_model.pth

echo "Models downloaded successfully."