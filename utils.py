import time

def format_log_message(level: str, message: str) -> str:
    """
    Helper function to format log messages consistently across the system.
    
    Args:
        level (str): The severity level (e.g., INFO, ERROR, WARNING).
        message (str): The main log message.
        
    Returns:
        str: A formatted log string containing the timestamp and severity.
    """
    # Example Output: [2026-04-29 02:05:12] [INFO] - Model loaded successfully.
    current_time = time.strftime('%Y-%m-%d %H:%M:%S')
    return f"[{current_time}] [{level.upper()}] - {message}"

def calculate_iou(box1: tuple, box2: tuple) -> float:
    """
    Calculates the Intersection over Union (IoU) of two bounding boxes.
    This is useful for redundant manual box overlap validation if needed later.
    
    Args:
        box1 (tuple): Bounding box 1 in format (x_min, y_min, x_max, y_max).
        box2 (tuple): Bounding box 2 in format (x_min, y_min, x_max, y_max).
        
    Returns:
        float: The IoU value ranging from 0.0 to 1.0.
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2
    
    # Determine the coordinates of the intersection rectangle
    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)
    
    # Compute the area of intersection
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height
    
    # Compute the area of both bounding boxes
    box1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    box2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    
    # Compute the union area
    union_area = box1_area + box2_area - inter_area
    
    # Protect against division by zero
    if union_area == 0:
        return 0.0
        
    return inter_area / float(union_area)
