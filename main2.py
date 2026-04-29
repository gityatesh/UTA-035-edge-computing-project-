import cv2
import time
import os
from ultralytics import YOLO
import config

def main():
    # 1. Load our trained YOLOv8 model
    model_path = os.path.join(config.MODELS_DIR, 'yolov8n_defect_best.pt')
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    print(f"Loading YOLOv8 model from {model_path}...")
    model = YOLO(model_path)
    
    # 2. Open the live USB webcam feed using cv2.VideoCapture(0)
    print("Opening webcam feed...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not access the webcam (device 0).")
        return

    # Variable for FPS calculation
    prev_time = time.time()
    
    # 3. Read the video frames in a while loop and run the YOLOv8 inference on each frame
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame from webcam.")
            break
            
        # Run YOLOv8 inference on the frame
        results = model(frame, verbose=False)
        
        # 4. Draw the bounding boxes on the frame using results[0].plot()
        annotated_frame = results[0].plot()
        
        # 5. Calculate the live FPS and print it on the screen using cv2.putText
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        
        # 6. Display the live video feed using cv2.imshow('Live Defect Detection', frame)
        cv2.imshow('Live Defect Detection', annotated_frame)
        
        # 7. Break the loop and cleanly release the camera if I press the 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Closing the live demo...")
            break
            
    # Cleanly release the camera and close windows
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
