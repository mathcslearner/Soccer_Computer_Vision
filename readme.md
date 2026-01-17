# Soccer Computer Vision Analysis System

This project demonstrates how to build a complete soccer analysis system using machine learning and computer vision techniques. The system detects and tracks players, referees, and the ball, assigning players to teams based on jersey colors, and calculates real-world metrics such as player speed and distance covered.

The project combines models like YOLO, classical computer vision techniques, and custom-trained models to solve real-world sports analytics problems.

# Features

- Object detection using a custom-trained YOLO  model
- Object tracking across video frames using interpolation
- Team assignment using KMeans clustering on jersey colors
- Camera motion estimation using optical flow
- Perspective transformation to map pixel movement to real-world distance
- Player metrics: Ball control, speed and total distance covered

# System pipeline

Object Detection -> Object Tracking -> Team Classification -> Camera Motion Compensation -> Perspective Transformation -> Player Metrics Calculation

# Training the model

For object detection, the out-of-the-box YOLOv8 model is not good enough for analysis, as it often labels people and objects on the sideline which are not involved in the match. Furthermore, it cannot distinguish between referees and players.

That is why I trained a custom YOLO model using a labeled soccer image dataset from Roboflow: https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc/dataset/1

Training was done on Google Colaboratory, with 100 epochs

# Libraries

The following libraries were used in the project:

- ultralytics
- supervision
- OpenCV
- NumPy
- Matplotlib
- Pandas



