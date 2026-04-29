import os
import sys
from utils import format_log_message
import config

class DefectLogger:
    def __init__(self, log_filename="system.log"):
        """
        Initializes the custom logging system for Edge deployment.
        Ensures the logs directory exists and prepares the file for appending.
        """
        self.logs_dir = config.LOGS_DIR
        os.makedirs(self.logs_dir, exist_ok=True)
        
        self.log_filepath = os.path.join(self.logs_dir, log_filename)
        
        # Log that the system is booting up
        self.info("Edge Computing Defect Logger Initialized.")

    def _write(self, level: str, message: str):
        """
        Internal method to format, print to console, and write to the .log file.
        """
        # Utilize the helper from utils.py to format the message
        formatted_message = format_log_message(level, message)
        
        # 1. Print to console for real-time Jetson Nano monitoring
        if level.upper() == 'ERROR':
            print(f"\033[91m{formatted_message}\033[0m", file=sys.stderr)  # Red text
        elif level.upper() == 'WARNING':
            print(f"\033[93m{formatted_message}\033[0m")  # Yellow text
        else:
            print(formatted_message)
            
        # 2. Write persistently to the log file
        try:
            with open(self.log_filepath, 'a') as f:
                f.write(formatted_message + '\n')
        except IOError as e:
            print(f"CRITICAL ERROR: Failed to write to log file {self.log_filepath}: {e}")

    def info(self, message: str):
        """Logs standard informational messages (e.g., system init)."""
        self._write("INFO", message)

    def warning(self, message: str):
        """Logs warnings (e.g., defects detected)."""
        self._write("WARNING", message)

    def error(self, message: str):
        """Logs critical errors (e.g., model load failures, camera crashes)."""
        self._write("ERROR", message)
        
    def log_detection(self, frame_id: int, defect_count: int):
        """
        Specialized helper to easily log detection summaries per frame.
        """
        if defect_count > 0:
            self.warning(f"Frame #{frame_id}: Detected {defect_count} defect(s) on component!")
        else:
            self.info(f"Frame #{frame_id}: Component Passed. Zero defects.")

# Global logger instance to easily import across main.py and inference.py
system_logger = DefectLogger()
