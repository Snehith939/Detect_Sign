# Hybrid Sign Language Recognition System

This project implements a **Hybrid Neural Network** (LSTM + MediaPipe) to recognize both **Static** (e.g., 'hello', 'iloveyou') and **Continuous** (e.g., 'thanks' - moving hand from chin) gestures.

## Project Structure
- `process_dataset.py`: Converts your own video/image files into training data.
- `download_wlasl.py`: **NEW!** Downloads only specific words from YouTube (Saves Space!).
- `filter_asl_citizen.py`: Helper to extract specific sign videos from ASL Citizen.
- `collect_data.py`: A script to capture samples from your webcam.
- `train_lstm.py`: script to train the LSTM neural network.
- `predict_realtime.py`: The real-time inference script.

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Data (Choose A, B, or C)

#### Option A: Low Disk Space (Recommended)
You only download the specific words you need (e.g., "Mother", "Father") from YouTube.
1.  Download `WLASL_v0.3.json` from Kaggle (it's small, ~5MB).
2.  Run my downloader script:
    ```bash
    python download_wlasl.py --json WLASL_v0.3.json --words Mother Father Thanks Hello
    ```
    *   This will download just those videos into `Raw_Dataset/Mother`, etc.
3.  Run the processor:
    ```bash
    python process_dataset.py
    ```

#### Option B: Best Accuracy (Requires ~50GB Space)
1.  Download "ASL Citizen" from Kaggle.
2.  Extract it.
3.  Run my filter script:
    ```bash
    python filter_asl_citizen.py --csv train.csv --videos videos_folder --words Mother Father Thanks
    ```
4.  Run the processor:
    ```bash
    python process_dataset.py
    ```

#### Option C: Record via Webcam
Run `python collect_data.py`.

### 3. Train the Model
Run:
```bash
python train_lstm.py
```
- It automatically detects your classes (e.g., "Mother", "Father").
- It trains the model and saves `action.h5`.

### 4. Real-Time Prediction
Run:
```bash
python predict_realtime.py
```
