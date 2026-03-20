"""Analyze the quality of the training data - output to file."""
import numpy as np
import os

DATA_PATH = 'MP_Data'
actions = np.load('actions.npy')

with open('analysis_results.txt', 'w') as f:
    f.write(f'Actions: {actions}\n')
    
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        folders = sorted([fld for fld in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, fld))])
        
        f.write(f'\n=== {action} ({len(folders)} sequences) ===\n')
        
        hand_present_count = 0
        total_frames = 0
        
        for seq_folder in folders[:10]:
            for frame_num in range(30):
                try:
                    frame = np.load(os.path.join(action_path, seq_folder, f'{frame_num}.npy'))
                    lh = frame[132+1404:132+1404+63]
                    rh = frame[132+1404+63:]
                    has_hand = np.any(lh != 0) or np.any(rh != 0)
                    if has_hand:
                        hand_present_count += 1
                    total_frames += 1
                except:
                    pass
        
        hand_pct = hand_present_count / total_frames * 100 if total_frames > 0 else 0
        f.write(f'  Hand detected in {hand_present_count}/{total_frames} frames ({hand_pct:.0f}%)\n')
    
    # Inter-class similarity
    f.write('\n=== INTER-CLASS SIMILARITY ===\n')
    means = {}
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        folders = sorted([fld for fld in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, fld))])
        
        all_frames = []
        for seq_folder in folders[:10]:
            try:
                for frame_num in range(30):
                    frame = np.load(os.path.join(action_path, seq_folder, f'{frame_num}.npy'))
                    all_frames.append(frame)
            except:
                pass
        means[action] = np.mean(all_frames, axis=0)
    
    for i, a1 in enumerate(actions):
        for j, a2 in enumerate(actions):
            if j <= i:
                continue
            h1 = means[a1][132+1404:]
            h2 = means[a2][132+1404:]
            cos = np.dot(h1, h2) / (np.linalg.norm(h1) * np.linalg.norm(h2) + 1e-8)
            f.write(f'  {a1} vs {a2}: hand cosine sim = {cos:.4f}\n')
            
            # Full feature similarity
            cos_full = np.dot(means[a1], means[a2]) / (np.linalg.norm(means[a1]) * np.linalg.norm(means[a2]) + 1e-8)
            f.write(f'  {a1} vs {a2}: full cosine sim = {cos_full:.4f}\n')

print('Analysis saved to analysis_results.txt')
