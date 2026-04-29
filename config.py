import os
from pathlib import Path

# --- Base Directories ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
LOGS_DIR = os.path.join(BASE_DIR, 'logs')

# --- Dataset Paths ---
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# YOLO-specific data configuration file
DATA_YAML_PATH = os.path.join(DATA_DIR, 'dataset.yaml')

# --- Class Definitions ---
# Class 0 is 'Defect' since YOLO is trained to only find the defective regions
CLASSES = ['Defect']
NUM_CLASSES = len(CLASSES)

# --- Hyperparameters ---
# Aiming for high accuracy under 2-3 hours on a decent GPU/Edge device
EPOCHS = 25
BATCH_SIZE = 16
IMG_SIZE = 640

# --- Model Configuration ---
# Starting with YOLOv8 Small model for Transfer Learning
YOLO_WEIGHTS = 'yolov8n.pt' 
PROJECT_NAME = 'industrial_defect_detection'
RUN_NAME = 'yolov8n_training'

# --- Inference Settings ---
# Reverted to 0.50 to avoid random noise detection on pure digital images
CONFIDENCE_THRESHOLD = 0.50

# INPUT_SOURCE can be 0 (for webcam) or 'image'
INPUT_SOURCE = 'image' 
# If INPUT_SOURCE is 'image', specify the path below:
IMAGE_PATH = os.path.join(TEST_DIR, 'good', '004.png')
