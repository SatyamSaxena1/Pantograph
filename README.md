# Pantograph Tracker

## Overview
The Pantograph Tracker project aims to develop an end-to-end pipeline for tracking and visualizing railway pantograph contact points in 3D using advanced video depth analysis techniques. This project leverages FFmpeg for video processing, YOLO v11 for object detection, and Meta's SAM3 for segmentation.

## Project Structure
```
pantograph-tracker
├── src
│   ├── main.py                     # Entry point for the application
│   ├── config
│   │   └── settings.py             # Configuration settings
│   ├── preprocessing
│   │   ├── video_extractor.py      # Functions for extracting video frames
│   │   └── frame_processor.py       # Functions for processing frames
│   ├── detection
│   │   ├── yolo_detector.py         # YOLO v11 model implementation
│   │   └── pantograph_classifier.py  # Classifier for pantograph types
│   ├── segmentation
│   │   └── sam3_segmenter.py       # SAM3 segmentation implementation
│   ├── depth
│   │   ├── depth_estimator.py       # Depth estimation functions
│   │   └── point_cloud_generator.py  # 3D point cloud generation
│   ├── tracking
│   │   ├── contact_point_tracker.py  # Tracking algorithms for contact points
│   │   └── trajectory_analyzer.py   # Trajectory analysis for maintenance
│   ├── visualization
│   │   ├── 3d_renderer.py           # 3D visualization functions
│   │   └── dashboard.py              # Dashboard for results visualization
│   └── utils
│       ├── ffmpeg_utils.py          # FFmpeg utility functions
│       └── geometry_utils.py        # Geometric calculations
├── models
│   └── .gitkeep                     # Keeps models directory in version control
├── data
│   ├── raw
│   │   └── .gitkeep                 # Keeps raw data directory in version control
│   ├── processed
│   │   └── .gitkeep                 # Keeps processed data directory in version control
│   └── outputs
│       └── .gitkeep                 # Keeps outputs directory in version control
├── notebooks
│   └── exploration.ipynb            # Jupyter notebook for exploratory analysis
├── tests
│   ├── test_detection.py            # Unit tests for detection components
│   ├── test_segmentation.py         # Unit tests for segmentation components
│   └── test_tracking.py             # Unit tests for tracking components
├── scripts
│   ├── download_models.sh           # Script to download necessary models
│   └── run_pipeline.sh              # Script to execute the pipeline
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Project configuration
├── Dockerfile                        # Instructions for building Docker image
├── docker-compose.yml               # Docker services configuration
└── README.md                        # Project documentation
```

## Installation
1. Clone the repository:
   ```
   git clone <repository-url>
   cd pantograph-tracker
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Set up the environment:
   - Configure paths and settings in `src/config/settings.py`.

## Usage
To run the entire pipeline, execute the following script:
```
bash scripts/run_pipeline.sh
```

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any enhancements or bug fixes.

## License
This project is licensed under the MIT License. See the LICENSE file for details.