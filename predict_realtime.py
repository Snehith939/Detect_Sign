
import cv2
import numpy as np
import os
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model

mp_holistic = mp.solutions.holistic 
mp_drawing = mp.solutions.drawing_utils

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    image.flags.writeable = False                  
    results = model.process(image)                 
    image.flags.writeable = True                   
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
    return image, results

def draw_styled_landmarks(image, results):
    # Draw pose connections (skip face — not used for sign detection)
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                             mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
                             ) 
    # Draw left hand connections
    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
                             ) 
    # Draw right hand connections  
    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                             mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4), 
                             mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
                             ) 

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    # Only pose + hands (258 features) — face is excluded as it doesn't help distinguish signs
    return np.concatenate([pose, lh, rh])

# Actions that we try to detect
if os.path.exists('actions.npy'):
    actions = np.load('actions.npy')
else:
    actions = np.array(['hello', 'thanks', 'iloveyou'])


# Load the model
if not os.path.exists('action.h5'):
    print("Model file 'action.h5' not found. Please train the model first.")
    exit()

model = load_model('action.h5')

# Warm up the model with a dummy prediction to avoid first-call lag
dummy_input = tf.convert_to_tensor(np.zeros((1, 30, 258), dtype=np.float32))
_ = model(dummy_input, training=False)
print("Model warmed up and ready.")

# 1. Detection variables
sequence = []
sentence = []
predictions = []
threshold = 0.65          # Raised from 0.55 — reduces low-confidence false positives
idle_frames = 0
IDLE_CLEAR_THRESHOLD = 15 # Clear sentence after this many idle frames
HAND_GRACE_FRAMES = 5     # Keep sequence alive for N frames after hand loss
hand_lost_frames = 0      # Counter for grace period

# Smoothing: exponential moving average over predictions
smoothed_res = None
SMOOTH_ALPHA = 0.25       # Lowered from 0.4 — heavier smoothing, less flicker

# Frame skipping for inference
frame_count = 0
PREDICT_EVERY_N = 2       # Only run model inference every N frames
last_res = None           # Cache last prediction result

# FPS display
fps_timer = cv2.getTickCount()
fps_display = 0

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Set mediapipe model 
with mp_holistic.Holistic(min_detection_confidence=0.3, min_tracking_confidence=0.3) as holistic:
    while cap.isOpened():

        # Read feed
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # FPS calculation
        now = cv2.getTickCount()
        elapsed = (now - fps_timer) / cv2.getTickFrequency()
        if elapsed > 0.5:
            fps_display = int(frame_count / elapsed)
            frame_count = 0
            fps_timer = now

        # Make detections
        image, results = mediapipe_detection(frame, holistic)
        
        # Draw landmarks (no face mesh — saves rendering time)
        draw_styled_landmarks(image, results)
        
        # 2. Prediction logic - only predict when at least one hand is visible
        hand_detected = (results.left_hand_landmarks is not None or 
                         results.right_hand_landmarks is not None)
        
        if hand_detected:
            idle_frames = 0
            hand_lost_frames = 0
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-30:]
            
            if len(sequence) == 30 and frame_count % PREDICT_EVERY_N == 0:
                # Use model() direct call instead of model.predict() — much faster
                input_tensor = tf.convert_to_tensor(
                    np.expand_dims(sequence, axis=0).astype(np.float32)
                )
                raw_res = model(input_tensor, training=False)[0].numpy()
                
                # Apply exponential moving average smoothing
                if smoothed_res is None:
                    smoothed_res = raw_res.copy()
                else:
                    smoothed_res = SMOOTH_ALPHA * raw_res + (1 - SMOOTH_ALPHA) * smoothed_res
                last_res = smoothed_res.copy()
            
            # Use cached result for display
            if last_res is not None:
                res = last_res
                predictions.append(np.argmax(res))
                
                # Only print/display when confidence is above threshold
                if res[np.argmax(res)] > threshold:
                    print(f"{actions[np.argmax(res)]}: {res[np.argmax(res)]:.2f}")
                
                # Check if last 8 frames are consistent (stricter — was 5)
                if len(predictions) >= 8:
                    if len(np.unique(predictions[-8:])) == 1 and np.unique(predictions[-8:])[0] == np.argmax(res): 
                        if res[np.argmax(res)] > threshold: 
                            if len(sentence) > 0: 
                                if actions[np.argmax(res)] != sentence[-1]:
                                    sentence.append(actions[np.argmax(res)])
                            else:
                                sentence.append(actions[np.argmax(res)])

                if len(sentence) > 5: 
                    sentence = sentence[-5:]
        else:
            # No hands detected — grace period before resetting
            hand_lost_frames += 1
            idle_frames += 1
            
            if hand_lost_frames > HAND_GRACE_FRAMES:
                # Grace period expired — reset state
                sequence = []
                predictions = []
                smoothed_res = None
                last_res = None

            if idle_frames > IDLE_CLEAR_THRESHOLD:
                sentence = []

        # === ON-SCREEN DISPLAY ===
        
        # Top bar: sentence history
        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # FPS counter
        cv2.putText(image, f"FPS: {fps_display}", (550, 470), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Current prediction display
        if hand_detected and last_res is not None:
            res = last_res
            # Show the CURRENT detected sign in large text
            detected_sign = actions[np.argmax(res)]
            confidence = res[np.argmax(res)]
            
            # Color based on confidence: green if high, yellow if medium, red if low
            if confidence > 0.6:
                color = (0, 255, 0)      # Green - confident
            elif confidence > threshold:
                color = (0, 255, 255)    # Yellow - medium
            else:
                color = (0, 0, 255)      # Red - low confidence
            
            # Large current sign display
            cv2.putText(image, f"Sign: {detected_sign}", (3, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
            cv2.putText(image, f"Confidence: {confidence:.0%}", (3, 115), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
            
            # Confidence bars for all actions (right side)
            bar_x = 480
            bar_y_start = 50
            bar_spacing = 22
            
            # Draw background directly (no expensive overlay copy)
            cv2.rectangle(image, (bar_x - 80, bar_y_start - 5), 
                         (640, bar_y_start + len(actions) * bar_spacing + 5), (0, 0, 0), -1)
            
            for i, (action, prob) in enumerate(zip(actions, res)):
                y = bar_y_start + i * bar_spacing
                bar_width = int(prob * 120)
                bar_color = (0, 255, 0) if i == np.argmax(res) else (100, 100, 100)
                cv2.rectangle(image, (bar_x, y), (bar_x + bar_width, y + 16), bar_color, -1)
                cv2.rectangle(image, (bar_x, y), (bar_x + 120, y + 16), (255, 255, 255), 1)
                label = action[:8] if len(action) > 8 else action
                cv2.putText(image, label, (bar_x - 75, y + 13), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        
        elif not hand_detected:
            cv2.putText(image, "No hands detected - show a sign!", (3, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2, cv2.LINE_AA)
        else:
            cv2.putText(image, "Collecting frames...", (3, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        
        # Show to screen
        cv2.imshow('OpenCV Feed', image)

        # Break gracefully
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
