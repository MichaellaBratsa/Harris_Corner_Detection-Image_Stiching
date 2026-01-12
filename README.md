# Harris Corner Detector & Image Stitching (Panorama)

This project implements key Computer Vision techniques for feature detection and panorama creation. 
It includes a Harris Corner Detector implementation and an image stitching pipeline that builds a panorama from multiple overlapping images.

## 🚀 Features
- Harris Corner Detection with quality filtering and minimum-distance suppression
- Corner selection using R-score ranking and k-d tree based suppression
- SIFT feature extraction and feature matching with ratio test
- RANSAC implementation for homography estimation and outlier rejection
- Panorama stitching using estimated homographies
- Automatic trimming of black borders

## 🛠️ Tech Stack
- Python
- NumPy
- OpenCV (SIFT, validation utilities)
- Matplotlib

## 📍 What This Project Demonstrates
- Interest point detection (Harris)
- Robust model fitting with RANSAC
- Homography estimation and geometric alignment
- End-to-end panorama stitching pipeline
- Practical feature matching and outlier handling

## 📸 Results / Visualizations
- Corner detection (your implementation vs OpenCV)
- SIFT keypoints and good correspondences

  <img width="1920" height="943" alt="Panorama_Stiching" src="https://github.com/user-attachments/assets/91835c00-af27-436e-ac83-2926a0acee91" />
<img width="1278" height="472" alt="Harris_Corner_Detection" src="https://github.com/user-attachments/assets/46b620d9-626a-4fe1-a14d-443bb2543822" />


## 📄 Notes
This project was developed as part of a CS447: Computer Vision - University of Cyprus (Spring 2025) assignment focusing on implementing classic CV methods and validating them against OpenCV.
