import cv2
import numpy as np
import os
import mediapipe as mp

# Initialize MediaPipe
mp_holistic = mp.solutions.holistic 
mp_drawing = mp.solutions.drawing_utils 

# Configuration
RAW_DATA_PATH = os.path.join('Raw_Dataset') 
EXPORT_PATH = os.path.join('MP_Data')

# Model
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5)

def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
    image.flags.writeable = False                  
    results = model.process(image)                 
    image.flags.writeable = True                   
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
    return image, results

def extract_keypoints(results):
    pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(33*4)
    face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten() if results.face_landmarks else np.zeros(468*3)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([pose, face, lh, rh])

def get_next_sequence_num(action):
    """Get the next available sequence number for an action."""
    action_path = os.path.join(EXPORT_PATH, action)
    if not os.path.exists(action_path):
        return 0
    existing = [d for d in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, d)) and d.isdigit()]
    if not existing:
        return 0
    return max(int(d) for d in existing) + 1

def process_video(video_path, action, sequence_num):
    """Process a video file into 30 frames of keypoints."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    if len(frames) == 0:
        print(f"    WARNING: Empty video: {video_path}")
        return False
    
    if len(frames) < 10:
        print(f"    WARNING: Very short video ({len(frames)} frames): {video_path}")
        
    # We need exactly 30 frames
    # Strategy: sample evenly if > 30, pad if < 30
    if len(frames) >= 30:
        indices = np.linspace(0, len(frames) - 1, 30, dtype=int)
        selected_frames = [frames[i] for i in indices]
    else:
        selected_frames = list(frames)
        while len(selected_frames) < 30:
            selected_frames.append(selected_frames[-1])
        
    # Create directory for this sequence
    sequence_dir = os.path.join(EXPORT_PATH, action, str(sequence_num))
    os.makedirs(sequence_dir, exist_ok=True)
    
    hand_frames = 0
    for i, frame in enumerate(selected_frames):
        image, results = mediapipe_detection(frame, holistic)
        keypoints = extract_keypoints(results)
        np.save(os.path.join(sequence_dir, str(i)), keypoints)
        if results.left_hand_landmarks or results.right_hand_landmarks:
            hand_frames += 1
    
    hand_pct = hand_frames / 30 * 100
    if hand_pct < 30:
        print(f"    LOW QUALITY: {os.path.basename(video_path)} - hands in only {hand_pct:.0f}% of frames")
    
    return True

def process_image(image_path, action, sequence_num):
    """Process a static image into 30 repeated frames of keypoints."""
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"    WARNING: Could not read image: {image_path}")
        return False

    image, results = mediapipe_detection(frame, holistic)
    keypoints = extract_keypoints(results)
    
    sequence_dir = os.path.join(EXPORT_PATH, action, str(sequence_num))
    os.makedirs(sequence_dir, exist_ok=True)
    
    for i in range(30):
        np.save(os.path.join(sequence_dir, str(i)), keypoints)
    
    return True

if __name__ == '__main__':
    if not os.path.exists(RAW_DATA_PATH):
        print(f"Error: Directory '{RAW_DATA_PATH}' not found.")
        exit()
    
    actions = sorted([d for d in os.listdir(RAW_DATA_PATH) if os.path.isdir(os.path.join(RAW_DATA_PATH, d))])
    
    print(f"\nFound {len(actions)} sign classes: {actions}")
    print("=" * 60)
    
    total_processed = 0
    total_failed = 0
    
    for action in actions:
        action_path = os.path.join(RAW_DATA_PATH, action)
        
        files = [f for f in os.listdir(action_path) 
                 if f.split('.')[-1].lower() in ['mp4', 'avi', 'mov', 'mkv', 'jpg', 'jpeg', 'png', 'bmp']]
        
        # Per-action sequence counter (starts after existing sequences)
        seq_num = get_next_sequence_num(action)
        start_seq = seq_num
        
        print(f"\nProcessing '{action}': {len(files)} files (starting at sequence {seq_num})")
        
        for file in sorted(files):
            file_path = os.path.join(action_path, file)
            extension = file.split('.')[-1].lower()
            
            # Check if this video was already processed (skip re-processing)
            seq_dir = os.path.join(EXPORT_PATH, action, str(seq_num))
            check_file = os.path.join(seq_dir, '0.npy')
            
            success = False
            if extension in ['mp4', 'avi', 'mov', 'mkv']:
                success = process_video(file_path, action, seq_num)
            elif extension in ['jpg', 'jpeg', 'png', 'bmp']:
                success = process_image(file_path, action, seq_num)
            
            if success:
                seq_num += 1
                total_processed += 1
            else:
                total_failed += 1
        
        print(f"  -> {action}: {seq_num - start_seq} new sequences (total: {seq_num})")
    
    print("\n" + "=" * 60)
    print(f"PROCESSING COMPLETE!")
    print(f"  Processed: {total_processed} files")
    print(f"  Failed: {total_failed} files")
    print(f"\nSequence counts per sign:")
    for action in actions:
        count = get_next_sequence_num(action)
        print(f"  {action}: {count} sequences")
    print(f"\nNext step: python train_lstm.py")
