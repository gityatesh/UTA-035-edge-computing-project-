# Desk-Based Industrial Defect Detector

## Problem Statement
Industrial manufacturing requires high-quality control. Human inspection is prone to fatigue and error, while traditional cloud-based automated systems suffer from network latency and high bandwidth costs. There is a critical need for an automated, high-precision, and real-time defect detection system that can operate directly on the factory floor without relying on a continuous internet connection.

## Role of Edge Computing
This project leverages Edge Computing, specifically optimizing the deployment for a Jetson Nano. By processing the video feed locally on the edge device, we achieve:
* **Reduced Latency:** Decisions are made in milliseconds, critical for fast-moving conveyor belts.
* **Offline Capability:** The system continues to operate perfectly even if the factory network goes down.
* **Data Privacy & Security:** Sensitive proprietary manufacturing footage never leaves the local machine.

## Methodology / Approach
The system follows a modular architecture:
1. **Preprocessing & Augmentation:** Automatically standardizes datasets, converts mask-based annotations into YOLO bounding boxes, and performs data augmentation to expand the defective training pool.
2. **Transfer Learning:** Uses pre-trained weights to significantly reduce training time while maintaining high accuracy.
3. **Live Inference Engine:** Integrates a multi-threaded OpenCV pipeline to capture live frames, pass them through the optimized YOLO model, and overlay bounding boxes and performance metrics (FPS, Latency) in real-time.

## Model Details
The system utilizes **YOLOv8-nano (yolov8n.pt)**. We pivoted from the small model to the nano variant to specifically optimize for the Jetson Nano's hardware constraints, prioritizing high frame rates and low inference time without sacrificing significant accuracy.

## Training Details
The model is trained on a custom subset of the MVTec anomaly detection dataset. To combat class imbalance (defects are rare), we implemented an OpenCV-based synthetic data augmentation pipeline (rotations, flips, contrast shifts) to artificially expand the pool of defective images for robust training.

## Results / Output
The resulting model achieves high mAP scores and outputs a live, real-time bounding box stream highlighting defects in red ("Defective") and passing components in green ("Pass"). The system includes an automated reporting module that generates high-quality Loss and Accuracy graphs upon training completion.

## Setup Instructions
1. Install the required dependencies:
   ```bash
   pip install -r Requirements.txt
   ```
2. Run the preprocessing script to prepare the dataset:
   ```bash
   python preprocessing.py
   ```
3. Train the model:
   ```bash
   python training.py
   ```
4. Start the live edge inference engine:
   ```bash
   python main.py
   ```
