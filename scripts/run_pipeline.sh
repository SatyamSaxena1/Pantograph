#!/bin/bash

# Set the input video file and output directory
INPUT_VIDEO="data/raw/input_video.mp4"
OUTPUT_DIR="data/outputs"

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

# Step 1: Extract video frames
echo "Extracting frames from video..."
python src/preprocessing/video_extractor.py --input $INPUT_VIDEO --output $OUTPUT_DIR/frames

# Step 2: Process frames
echo "Processing frames..."
python src/preprocessing/frame_processor.py --input $OUTPUT_DIR/frames --output $OUTPUT_DIR/processed_frames

# Step 3: Detect pantographs in frames
echo "Detecting pantographs..."
python src/detection/yolo_detector.py --input $OUTPUT_DIR/processed_frames --output $OUTPUT_DIR/detections

# Step 4: Segment pantographs from background
echo "Segmenting pantographs..."
python src/segmentation/sam3_segmenter.py --input $OUTPUT_DIR/detections --output $OUTPUT_DIR/segmented

# Step 5: Estimate depth information
echo "Estimating depth..."
python src/depth/depth_estimator.py --input $OUTPUT_DIR/segmented --output $OUTPUT_DIR/depth_info

# Step 6: Generate 3D point clouds
echo "Generating 3D point clouds..."
python src/depth/point_cloud_generator.py --input $OUTPUT_DIR/depth_info --output $OUTPUT_DIR/point_clouds

# Step 7: Track contact points
echo "Tracking contact points..."
python src/tracking/contact_point_tracker.py --input $OUTPUT_DIR/point_clouds --output $OUTPUT_DIR/tracking_results

# Step 8: Analyze trajectory
echo "Analyzing trajectory..."
python src/tracking/trajectory_analyzer.py --input $OUTPUT_DIR/tracking_results --output $OUTPUT_DIR/trajectory_analysis

# Step 9: Visualize results
echo "Visualizing results..."
python src/visualization/dashboard.py --input $OUTPUT_DIR/trajectory_analysis --output $OUTPUT_DIR/visualization

echo "Pipeline execution completed!"