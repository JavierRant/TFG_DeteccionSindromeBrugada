# Brugada Syndrome ECG Detection using Deep Learning 🫀

This repository contains a comprehensive Machine Learning and Deep Learning pipeline designed to automatically detect the **Brugada Syndrome ECG pattern** from raw electrocardiogram signals. 

This project was developed across 22 phases, starting from basic signal processing to a highly optimized 1D Convolutional Neural Network (CNN) capable of achieving clinical-grade accuracy.

## 📊 Project Overview

Brugada Syndrome is a genetic disorder that can cause dangerous irregular heartbeats and sudden cardiac death. Its diagnosis relies on identifying a very specific pattern in the ECG (especially in leads V1 and V2), which can be extremely difficult even for experienced cardiologists.

This project tackles the problem through:
1.  **Automated Beat Extraction**: Using Pan-Tompkins algorithms to isolate individual heartbeats.
2.  **Multi-Lead Analysis**: Leveraging both V1 and V2 leads to drastically reduce false positives.
3.  **Deep Learning (1D-CNN)**: Designing a neural network that "learns" the morphology of the Brugada wave rather than just relying on mathematical features.
4.  **Dataset Purification**: Implementing advanced clinical exclusion rules (e.g., removing "Silent Brugada" patients) to improve the network's understanding of the pure disease morphology.

## 🚀 Key Architectures Evaluated

Over 10 different families of models were tested, including:
*   **Random Forest & SVMs**: Achieved good initial accuracy but suffered from poor generalization across new patients (overfitting to patient voltage rather than morphology).
*   **LSTM & DNN**: Struggled to capture the spatial geometry of the ECG wave.
*   **AdaBoost Ensembles**: Better outlier detection but inferior to CNNs.
*   **1D-CNN (The Winner)**: A 4-layer Convolutional Neural Network that successfully extracted spatial features (ST segment, J-point) invariant of patient-specific voltage.

## 🏆 Final Model Performance (Phase 22.1)

The most successful model is the **Purified 1D-CNN** (`Grupo1_Pure.py`), which utilizes a Weighted Cross-Entropy Loss to prioritize pathological detection and uses a clinically purified dataset (excluding Silent Brugada cases but retaining "Possible" cases for visual richness).

*   **Global Accuracy**: 85%
*   **F1-Macro**: 0.6172 (An exceptionally high score for this imbalanced medical dataset).
*   **Brugada Sensitivity (Recall)**: **98%** (Detects almost all pathological beats).
*   **Validation Method**: Strict 5-Fold Group Shuffle Split (ensuring 0% patient overlap between train and test sets).

## 🛠️ Project Structure

*   `qrs_detection.py` / `classify_beats.py`: Initial Pan-Tompkins QRS detection and segmentation scripts.
*   `Grupo1.py` - `Grupo1_Pure.py`: The evolution of the 1D-CNN model (from base architecture to Weighted Loss and Purified Dataset versions).
*   `Grupo3_KFold.py` / `Grupo2_AdaBoost_KFold.py`: Machine Learning baseline models evaluated via K-Fold validation.
*   `generate_*_plots.py`: Visualization scripts for ROC and Precision-Recall curves.
*   `resumen_proyecto_brugada.txt`: Detailed phase-by-phase development log in Spanish.
*   `graficos/`: Contains generated confusion matrices and performance curves.

*(Note: Raw dataset files like `.npy` and `.csv` containing patient data are ignored in this repository for privacy and size constraints).*

## ⚙️ Technologies Used
*   **Python 3**
*   **PyTorch** (Deep Learning)
*   **Scikit-Learn** (Machine Learning & Validation)
*   **Pandas & NumPy** (Data Manipulation)
*   **Matplotlib & Seaborn** (Data Visualization)
*   **WFDB** (Waveform Database library for ECG processing)

## 💡 How to Run

1.  Ensure you have your raw ECG data processed into segments of 50 samples for V1 and 50 samples for V2.
2.  Data should be shaped as `(samples, 2, 50)` for the CNN.
3.  Run the champion model script:
    ```bash
    python Grupo1_Pure.py
    ```
