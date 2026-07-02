# 🎙️ Emotion Recognition from Speech

## 📌 Project Overview
This project is an AI-based **Speech Emotion Recognition system** that classifies human emotions from audio recordings.  
It uses **deep learning (1D Convolutional Neural Network)** combined with **speech signal processing techniques** to analyze audio signals and predict emotions such as:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

## 🎯 Objective
To build a machine learning model capable of recognizing human emotions from speech using audio features like **MFCC (Mel-Frequency Cepstral Coefficients)**.

---

## ⚙️ Approach

### 1. Data Processing
- Dataset used: **RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)**
- Audio files are loaded using `librosa`
- Each audio sample is converted into **MFCC features (40 coefficients)**

---

### 2. Feature Extraction
We extract meaningful features from audio signals using:

- MFCC (Mel-Frequency Cepstral Coefficients)
- Averaging MFCC over time frames to create fixed-length input vectors

---

### 3. Model Architecture
A **1D Convolutional Neural Network (CNN)** is used:

- Conv1D (64 filters)
- MaxPooling
- Conv1D (128 filters)
- MaxPooling
- Flatten layer
- Dense layer (256 neurons)
- Dropout (0.3)
- Output layer (Softmax classification)

---

## 🧠 Technologies Used

- Python 🐍
- TensorFlow / Keras
- Librosa (audio processing)
- NumPy
- Scikit-learn

---

## 📊 Dataset

- **RAVDESS Dataset**
- Each file is labeled using emotion codes:
  - 01 → Neutral  
  - 02 → Calm  
  - 03 → Happy  
  - 04 → Sad  
  - 05 → Angry  
  - 06 → Fearful  
  - 07 → Disgust  
  - 08 → Surprised  

---

## 🏗️ Project Structure
