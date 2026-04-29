import cv2
import os
import glob
import sys
import config
from inference import DefectDetector

def main():
    print("=========================================================")
    print("🚀 Automated Slideshow - Industrial Defect Detection")
    print("=========================================================")
    
    # 1. Load our trained YOLOv8 model
    model_path = os.path.join(config.MODELS_DIR, 'yolov8n_defect_best.pt')
    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        return
        
    print(f"Loading inference engine with model: {model_path}...")
    detector = DefectDetector(model_path=model_path, conf_threshold=config.CONFIDENCE_THRESHOLD)
    
    # 2. Create lists of image paths
    test_dir = config.TEST_DIR
    
    good_images = []
    defective_images = []
    
    # Collect images from the test directory subfolders
    if os.path.exists(test_dir):
        for subdir in os.listdir(test_dir):
            subdir_path = os.path.join(test_dir, subdir)
            if os.path.isdir(subdir_path):
                # Grab all standard image formats in the directory
                images_in_dir = []
                for ext in ('*.png', '*.jpg', '*.jpeg'):
                    images_in_dir.extend(glob.glob(os.path.join(subdir_path, ext)))
                
                if subdir == 'good':
                    good_images.extend(images_in_dir)
                else:
                    defective_images.extend(images_in_dir)
    else:
        print(f"Error: Test directory not found at {test_dir}")
        return
                
    print(f"Found {len(good_images)} good/perfect images.")
    print(f"Found {len(defective_images)} defective images.")
    
    if not good_images and not defective_images:
        print("No images found to display. Please check the dataset path.")
        return

    print("Starting automated slideshow...")
    print("Press 'q' at any time to close the slideshow.")
    
    # Create a resizable window and set a reasonable default size
    cv2.namedWindow('Automated Defect Presentation Slideshow', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Automated Defect Presentation Slideshow', 800, 600)
    
    # 3. Create a loop that alternates between grabbing one defective image and one good image
    max_len = max(len(good_images), len(defective_images))
    
    try:
        for i in range(max_len):
            # Show a defective image first
            if i < len(defective_images):
                img_path = defective_images[i]
                if not process_and_display(img_path, detector):
                    break
                    
            # Then show a good image
            if i < len(good_images):
                img_path = good_images[i]
                if not process_and_display(img_path, detector):
                    break
                    
    except KeyboardInterrupt:
        print("\nSlideshow interrupted by user.")
    finally:
        # Cleanly release resources
        cv2.destroyAllWindows()
        print("=========================================================")
        print("🛑 Slideshow finished. System shutdown successfully.")
        print("=========================================================")

def process_and_display(img_path, detector):
    """
    Helper function to load the image, run YOLO inference, display it, 
    and wait 5 seconds or for the 'q' key.
    """
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Warning: Could not read image {img_path}")
        return True # Continue to the next image
        
    # 4. Run the YOLOv8 inference to draw the Pass/Fail bounding boxes
    # The DefectDetector handles inference and bounding box drawing natively
    annotated_frame, pass_count, defect_count = detector.process_frame(frame)
    
    # 5. Display the image on the screen using cv2.imshow()
    # Add a title strip at the bottom so it's clear what the actual file is
    filename = os.path.basename(img_path)
    folder = os.path.basename(os.path.dirname(img_path))
    cv2.putText(annotated_frame, f"File: {folder}/{filename}", (20, annotated_frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                
    cv2.imshow('Automated Defect Presentation Slideshow', annotated_frame)
    
    # 6. Use cv2.waitKey(5000) to keep each image on the screen for exactly 5 seconds
    # 7. If 'q' is pressed, cleanly break the loop
    if cv2.waitKey(5000) & 0xFF == ord('q'):
        return False
        
    return True

if __name__ == "__main__":
    main()
