import cv2
import time
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, model_version='yolov8n.pt', confidence_thresh=0.5):
        """
        Initialize the object detector with a pretrained YOLO model.
        By default, uses YOLOv8 nano ('yolov8n.pt') for fast real-time performance.
        """
        print(f"Loading {model_version} model...")
        self.model = YOLO(model_version)
        self.confidence_thresh = confidence_thresh
        self.class_names = self.model.names

    def detect(self, save_video=False, output_filename='output.avi'):
        """
        Run real-time object detection using the webcam.
        """
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        # Setup video writer if saving is enabled
        out = None
        if save_video:
            target_width, target_height = 640, 480
            # XVID is a widely compatible video codec
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_filename, fourcc, 20.0, (target_width, target_height))
            print(f"Video saving enabled. Output will be saved to {output_filename}")

        prev_time = 0
        print("Starting real-time object detection. Press 'q' on the video window to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture image from camera.")
                break
                
            # Resize frame for faster processing (optional, adjust based on your webcam resolution)
            frame = cv2.resize(frame, (640, 480))
            
            # Predict objects in the frame
            results = self.model(frame, stream=True, verbose=False)
            
            detected_names = []

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    conf = float(box.conf[0])
                    # Filter by confidence threshold
                    if conf > self.confidence_thresh:
                        # Get bounding box coordinates as integers
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        
                        # Get class name
                        cls = int(box.cls[0])
                        class_name = self.class_names[cls]
                        detected_names.append(class_name)
                        
                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Draw label with confidence score
                        label = f'{class_name} {conf:.2f}'
                        # Add a background rectangle for text visibility
                        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(frame, (x1, y1 - 20), (x1 + text_width, y1), (0, 255, 0), -1)
                        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Calculate and display FPS
            current_time = time.time()
            fps = 1 / (current_time - prev_time) if prev_time > 0 else 0
            prev_time = current_time
            
            # Draw FPS with a background to make it readable
            cv2.rectangle(frame, (5, 5), (135, 40), (0, 0, 0), -1)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # Print detected objects in terminal
            if detected_names:
                print(f"Detected: {', '.join(detected_names)}")
            
            # Write to output video if enabled
            if out:
                out.write(frame)
                
            # Show the frame in a window
            cv2.imshow("YOLO Real-Time Object Detection", frame)
            
            # Break loop on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Quitting...")
                break
                
        # Clean up resources
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Change save_video to True if you want to record the output to a file
    # Change confidence_thresh to adjust sensitivity (e.g., 0.6 for stricter detection)
    detector = ObjectDetector(model_version='yolov8n.pt', confidence_thresh=0.5)
    detector.detect(save_video=False, output_filename='output.avi')
