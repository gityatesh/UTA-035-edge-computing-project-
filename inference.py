import cv2
import time
from ultralytics import YOLO
from logger import system_logger
import config

class DefectDetector:
    def __init__(self, model_path: str, conf_threshold: float = config.CONFIDENCE_THRESHOLD):
        """
        Initializes the YOLOv8 model for edge computing live inference.
        
        Args:
            model_path (str): Path to the trained YOLOv8 PyTorch weights file.
            conf_threshold (float): Minimum confidence threshold for a valid detection.
        """
        try:
            # Load the Ultralytics YOLO engine
            self.model = YOLO(model_path)
            self.conf_threshold = conf_threshold
            system_logger.info(f"Successfully loaded YOLO model from '{model_path}'")
        except Exception as e:
            system_logger.error(f"Failed to load the model: {e}")
            raise e

    def process_frame(self, frame):
        """
        Runs YOLOv8 inference on a single frame, calculates inference time/FPS, 
        and dynamically renders bounding boxes and performance metrics.
        
        Args:
            frame (np.ndarray): The raw BGR frame from OpenCV.
            
        Returns:
            np.ndarray: The annotated frame ready for display.
        """
        # Start the precise performance counter for inference timing
        start_time = time.perf_counter()
        
        # Run Ultralytics YOLO inference (verbose=False avoids console spam per frame)
        results = self.model.predict(source=frame, conf=self.conf_threshold, verbose=False)
        
        # Calculate inference metrics
        end_time = time.perf_counter()
        inference_time_ms = (end_time - start_time) * 1000.0
        fps = 1.0 / (end_time - start_time) if (end_time - start_time) > 0 else 0.0

        # Create a copy of the frame to draw annotations on
        annotated_frame = frame.copy()
        
        pass_count = 0
        defect_count = 0
        
        # Parse inference results
        if len(results) > 0:
            result = results[0]
            boxes = result.boxes
            
            for box in boxes:
                # Extract coordinates, class id, and confidence score
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # If YOLO detected a box, it found a defect (class 0 is Defect)
                label = "Defective"
                color = (0, 0, 255) # Red box/text for defective components
                defect_count += 1

                label_text = f"{label} | Conf: {conf:.2f}"
                
                # 1. Draw dynamic bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # 2. Draw aesthetic label background
                (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                # Keep background box within frame bounds
                box_y1 = max(0, y1 - 25)
                cv2.rectangle(annotated_frame, (x1, box_y1), (x1 + text_w, box_y1 + 25), color, -1)
                
                # 3. Draw high-contrast label text
                cv2.putText(annotated_frame, label_text, (x1, box_y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        if defect_count == 0:
            # If no defects were found, mark it as Pass globally
            pass_count = 1
            cv2.putText(annotated_frame, "STATUS: PASS", (20, 110), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)
        else:
            cv2.putText(annotated_frame, f"STATUS: {defect_count} DEFECTS FOUND", (20, 110), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)

        # Render performance metrics (FPS & Inference Time) on the top-left corner
        # This is critical for evaluating real-time Edge/Jetson Nano performance
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        
        cv2.putText(annotated_frame, f"Inf. Time: {inference_time_ms:.1f} ms", (20, 75), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                    
        return annotated_frame, pass_count, defect_count
