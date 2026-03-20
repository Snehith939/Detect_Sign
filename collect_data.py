
import cv2
import numpy as np
import os
import time
import mediapipe as mp

mp_holistic = mp.solutions.holistic # Holistic model
mp_drawing = mp.solutions.drawing_utils # Drawing utilities

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = model.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image, results

def draw_styled_landmarks(image, results):
    # Draw face connections
    mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
                             mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                             mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
                             ) 
    # Draw pose connections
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
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

# Path for exported data
DATA_PATH = os.path.join('MP_Data') 

# All 5 actions in the project
ALL_ACTIONS = np.array(['chair', 'drink', 'eat', 'father', 'good', 'hello', 'mother', 'no', 'please', 'sit', 'sorry', 'thank you', 'yes'])

# Number of sequences to collect per sign per session
NO_SEQUENCES = 30

# Videos are going to be 30 frames in length
SEQUENCE_LENGTH = 30


def get_existing_sequence_count(action):
    """Find how many sequences already exist for this action, so we append."""
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        return 0
    existing = [d for d in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, d))]
    if not existing:
        return 0
    # Find the highest numbered folder + 1
    max_num = max(int(d) for d in existing if d.isdigit())
    return max_num + 1


def select_actions():
    """Let user choose which signs to collect data for."""
    print("\n" + "="*50)
    print("  SIGN LANGUAGE DATA COLLECTION")
    print("="*50)
    print("\nAvailable signs:")
    for i, action in enumerate(ALL_ACTIONS):
        existing = get_existing_sequence_count(action)
        print(f"  [{i+1}] {action} ({existing} sequences already collected)")
    
    print(f"\n  [A] All signs")
    print(f"  [Q] Quit\n")
    
    choice = input("Enter sign numbers (comma-separated) or 'A' for all: ").strip()
    
    if choice.upper() == 'Q':
        return None
    if choice.upper() == 'A':
        return ALL_ACTIONS
    
    try:
        indices = [int(c.strip()) - 1 for c in choice.split(',')]
        selected = [ALL_ACTIONS[i] for i in indices if 0 <= i < len(ALL_ACTIONS)]
        if not selected:
            print("No valid selections!")
            return None
        return np.array(selected)
    except (ValueError, IndexError):
        print("Invalid input!")
        return None


if __name__ == '__main__':
    actions = select_actions()
    if actions is None:
        print("Exiting.")
        exit()
    
    print(f"\nWill collect {NO_SEQUENCES} sequences each for: {list(actions)}")
    print("Press 'q' at any time to stop collection.\n")
    
    # Create directories
    for action in actions:
        start = get_existing_sequence_count(action)
        for sequence in range(start, start + NO_SEQUENCES):
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        quit_flag = False
        
        for action in actions:
            if quit_flag:
                break
                
            start_seq = get_existing_sequence_count(action) - NO_SEQUENCES  # We just created them
            
            for sequence in range(NO_SEQUENCES):
                if quit_flag:
                    break
                    
                actual_seq_num = start_seq + sequence
                
                for frame_num in range(SEQUENCE_LENGTH):
                    ret, frame = cap.read()
                    if not ret:
                        print("Camera error!")
                        quit_flag = True
                        break

                    image, results = mediapipe_detection(frame, holistic)
                    draw_styled_landmarks(image, results)
                    
                    # Check hand detection quality
                    hand_detected = (results.left_hand_landmarks is not None or 
                                     results.right_hand_landmarks is not None)
                    
                    # Status bar at top
                    cv2.rectangle(image, (0, 0), (640, 50), (50, 50, 50), -1)
                    
                    if frame_num == 0: 
                        # Show "get ready" screen on first frame
                        cv2.putText(image, f'GET READY: "{action.upper()}"', (80, 200), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 4, cv2.LINE_AA)
                        cv2.putText(image, f'Video {sequence + 1}/{NO_SEQUENCES}', (180, 250), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.putText(image, f'Sign: {action}  |  Video {sequence+1}/{NO_SEQUENCES}', (10, 35), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.imshow('Data Collection', image)
                        cv2.waitKey(2000)
                    else: 
                        # Recording indicator
                        color = (0, 255, 0) if hand_detected else (0, 0, 255)
                        status = "HANDS OK" if hand_detected else "NO HANDS!"
                        
                        cv2.putText(image, f'Sign: {action}  |  Video {sequence+1}/{NO_SEQUENCES}  |  Frame {frame_num+1}/30', 
                                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.putText(image, status, (530, 25), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
                        
                        # Recording dot (blinking)
                        if frame_num % 6 < 3:
                            cv2.circle(image, (620, 40), 8, (0, 0, 255), -1)
                        
                        cv2.imshow('Data Collection', image)
                    
                    # Save keypoints
                    keypoints = extract_keypoints(results)
                    npy_path = os.path.join(DATA_PATH, action, str(actual_seq_num), str(frame_num))
                    np.save(npy_path, keypoints)

                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        quit_flag = True
                        break
            
            if not quit_flag:
                existing_now = get_existing_sequence_count(action)
                print(f"  ✅ {action}: Now has {existing_now} total sequences")
        
        cap.release()
        cv2.destroyAllWindows()
    
    print("\n" + "="*50)
    print("  COLLECTION COMPLETE!")
    print("="*50)
    print("\nSequence counts:")
    for action in ALL_ACTIONS:
        count = get_existing_sequence_count(action)
        print(f"  {action}: {count} sequences")
    print("\nNext steps:")
    print("  1. Run: python train_lstm.py")
    print("  2. Test: python predict_realtime.py")
