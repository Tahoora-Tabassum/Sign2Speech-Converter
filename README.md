# 🧠 Sign2Speech Converter (Real-Time)
**Participating in the GitHub Finish-Up-A-Thon 🚀**

## 📌 Overview
This project is a high-tech American Sign Language (ASL) recognition system. It uses a webcam to detect hand landmarks in real-time and converts them into text and spoken audio. 

The system features a custom "Cyberpunk" inspired dashboard (BX SIGN_INTEL) that provides live visual feedback of the AI's confidence and phrase building.

## 🛠️ Tech Stack
*   **Computer Vision:** OpenCV, MediaPipe (Hand Landmark Detection)
*   **Machine Learning:** Scikit-Learn Ensemble Model (Random Forest + HistGradientBoosting + MLP)
*   **Frontend:** Cyberpunk-themed HTML5/CSS3 dashboard with live MJPEG streaming
*   **Backend:** Flask (Python)
*   **Speech Engine:** pyttsx3 (Text-to-Speech)
*   **Data Pipeline:** Custom scripts for YouTube video segmentation and automated labeling

## 🚀 "Finish-Up-A-Thon" Improvements
During this challenge, I transformed the project from a research script into a complete system:
*   **Refactored Prediction Logic:** Implemented a "Prediction Smoother" with a sliding-window majority-vote algorithm to prevent speech stuttering.
*   **Data Pipeline Engineering:** Built a robust data collection script that handles YouTube imports and local video segmentation to scale the training set.
*   **Performance Optimization:** Optimized the landmark normalization logic to ensure the model is invariant to camera distance and hand size.
*   **UX Overhaul:** Developed the "BX SIGN_INTEL" interface for a more immersive and professional user experience.

## 🤖 How GitHub Copilot Helped
GitHub Copilot was a critical force multiplier for this project:
1.  **Path Refactoring:** Copilot helped me refactor the `utils/config.py` file to use relative paths, making the project portable across different operating systems.
2.  **UI Development:** It suggested CSS styles for the neon-glow effect and assisted in writing the MJPEG streaming logic for the Flask frontend.
3.  **Data Processing:** Copilot generated the multi-threading logic in `collect_data.py`, allowing for seamless video previews during manual labeling.

#### 📸 Project Gallery

### 🔐 Secure Access
![User Login](screenshots/login.png)
*Secure user authentication portal ensuring session-based data privacy and personalized settings.*

### 🖥️ Main Dashboard (Sign2Speech Converter)
![Main Dashboard](screenshots/main_window.png)
*The central control center integrating the live video stream, phrase construction buffer, and system controls.*

### 🔍 Real-Time Detection
![AI Detection](screenshots/detection.png)
*Real-time landmark extraction using MediaPipe hand tracking with the signature 'Neon Skeleton' overlay for visual feedback.*

### 📊 Detection Analytics Report
![Session Report](screenshots/report.png)
*Post-session analytics providing detailed insights into duration, sign frequency, and model confidence.*

### ## 🔍 AI Capabilities & Recognition Gallery

### 🅰️ ASL Alphabet Recognition (Static Foundation)
The current model supports classification of selected ASL alphabet signs. This serves as the foundation for the landmark-normalization pipeline.
<p align="center">
  <img src="screenshots/alphabet_h.png" width="45%" />
  <img src="screenshots/alphabet_i.png" width="45%" /> 
</p>
<p align="center">
  <em>Live detection of ASL Alphabet: "H" (Left) and "I" (Right).</em>
</p>

### 🗣️ Lexicon Proof of Concept (Common Words)
Beyond the alphabet, the model is being trained to recognize static-form words. These examples demonstrate the system's ability to build a useful vocabulary for daily communication.
<p align="center">
  <img src="screenshots/sign1.jpeg" width="45%" />
  <img src="screenshots/sign2.jpeg" width="45%" /> 
</p>
<p align="center">
  <em>Lexical Expansion: Successfully recognizing "EAT" and "I".</em>
</p>

> **Note on Model Scope:** 
> This current iteration focuses on static sign classification. Development is currently underway to implement temporal layers (LSTM/GRU) to support dynamic movement-based signs in future releases.

## 🔒 Note on Data & Privacy
To ensure the privacy of the participants in the training set and to maintain the integrity of the project’s custom datasets, the raw image data is not included in this repository. The system is designed to be portable; users can easily generate their own localized models using the provided scripts/collect_data.py and scripts/train_model.py.
**To run locally:** Users can use the provided `scripts/collect_data.py` to build a local dataset and `scripts/train_model.py` to generate a model.

## ## 🔮 Future Roadmap: The Path to Sign2Speech Converter v2.0

### 1. Temporal Dynamic Recognition (Phase 2)
*   **Sequential Learning:** Transitioning from static landmark frames to **LSTM (Long Short-Term Memory)** and **GRU** architectures to recognize fluid, motion-based signs.
*   **3D Landmark Tracking:** Utilizing Z-axis data from MediaPipe more aggressively to distinguish signs that move toward or away from the camera.

### 2. Bidirectional "Speech-to-Sign" Synthesis (The Bridge)
*   **Visual Sign Synthesis:** Developing a module to convert spoken English into real-time visual signs using a **3D Animated Avatar** or a high-speed skeletal playback system.
*   **Natural Language Processing (NLP):** Implementing a GPT-based translation layer to ensure that converted speech follows correct ASL grammar and syntax rather than just word-for-word replacement.

### 3. Scaling & Deployment
*   **Massive Dataset Expansion:** Utilizing the custom `collect_data.py` pipeline to automate the acquisition and labeling of 1,000+ new signs.
*   **Edge Deployment:** Optimizing the model for mobile devices (TensorFlow Lite) to allow for real-time translation on the go.

## 👨‍💻 Author
**Tahoora Tabassum**  
GitHub: [Tahoora-Tabassum](https://github.com/Tahoora-Tabassum)

---
*Licensed under the Apache License 2.0*
