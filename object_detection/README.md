# Real-Time Object Detection with YOLOv8 & OpenCV

This project implements a clean, modular real-time object detection system using Python, OpenCV, and the Ultralytics YOLOv8 library. It accesses your webcam, detects objects from the COCO dataset in real-time, draws bounding boxes, calculates the FPS, and lets you optionally save the result to a video file.

## Requirements

- Python 3.8+ Recommended
- A working webcam

## Dependencies
The required libraries are listed in `requirements.txt`:
- `ultralytics`: For loading and running the pre-trained YOLOv8 model.
- `opencv-python`: For webcam access, frame manipulation, and displaying the GUI.
- `numpy`: Often required as a companion for array operations in OpenCV.

