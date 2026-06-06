# 🧠 Sign Language to Speech Intel (Real-Time)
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

## 📸 Screenshots
![App Dashboard](screenshots/demo.png)
*Live detection showing the high-contrast "Neon Skeleton" overlay and phrase buffer.*

## 🔒 Privacy & Startup Note
To protect developer privacy and the proprietary nature of this startup's dataset, the raw training images (`data/`) and the final trained model weights (`.pkl`) are not included in this repository. 
**To run locally:** Users can use the provided `scripts/collect_data.py` to build a local dataset and `scripts/train_model.py` to generate a model.

## 👨‍💻 Author
**Tahoora Tabassum**  
GitHub: [Tahoora-Tabassum](https://github.com/Tahoora-Tabassum)

---
*Licensed under the Apache License 2.0*