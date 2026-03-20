import numpy as np
import os

def augment_sequence(frames, aug_type):
    """Apply a single augmentation to a sequence of keypoint frames.
    
    Frame layout: pose(132) | face(1404) | lh(63) | rh(63) = 1662 features
    """
    aug = frames.copy()
    
    if aug_type == 'noise':
        # Small coordinate jitter
        noise = np.random.normal(0, 0.015, aug.shape)
        aug = aug + noise
        
    elif aug_type == 'scale':
        # Spatial scaling around center (0.5, 0.5)
        scale = np.random.uniform(0.85, 1.15)
        # Scale x,y coordinates (every 3rd or 4th value depending on section)
        for i in range(aug.shape[0]):
            # Pose: 33 landmarks × 4 (x,y,z,visibility) = 132
            for j in range(0, 132, 4):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5      # x
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5  # y
            # Face: 468 landmarks × 3 (x,y,z) = 1404
            for j in range(132, 132+1404, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            # Left hand: 21 landmarks × 3 = 63
            for j in range(132+1404, 132+1404+63, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            # Right hand: 21 landmarks × 3 = 63
            for j in range(132+1404+63, 1662, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
                
    elif aug_type == 'mirror':
        # Mirror x-coordinates (flip left/right) and swap hand landmarks
        for i in range(aug.shape[0]):
            # Flip x coords for pose
            for j in range(0, 132, 4):
                aug[i, j] = 1.0 - aug[i, j]
            # Flip x coords for face
            for j in range(132, 132+1404, 3):
                aug[i, j] = 1.0 - aug[i, j]
            # Flip x coords for left hand
            for j in range(132+1404, 132+1404+63, 3):
                aug[i, j] = 1.0 - aug[i, j]
            # Flip x coords for right hand
            for j in range(132+1404+63, 1662, 3):
                aug[i, j] = 1.0 - aug[i, j]
            
            # Swap left and right hand data
            lh = aug[i, 132+1404:132+1404+63].copy()
            rh = aug[i, 132+1404+63:1662].copy()
            aug[i, 132+1404:132+1404+63] = rh
            aug[i, 132+1404+63:1662] = lh
            
    elif aug_type == 'temporal_jitter':
        # Randomly drop 2-3 frames and duplicate neighbors
        n_drops = np.random.randint(2, 4)
        drop_indices = np.random.choice(range(1, 29), size=n_drops, replace=False)
        for idx in sorted(drop_indices, reverse=True):
            # Replace dropped frame with interpolation of neighbors
            if idx > 0 and idx < 29:
                aug[idx] = (aug[idx-1] + aug[idx+1]) / 2.0
                
    elif aug_type == 'speed':
        # Speed variation: resample the sequence to simulate faster/slower signing
        speed_factor = np.random.uniform(0.8, 1.2)
        n_frames = aug.shape[0]
        new_indices = np.linspace(0, n_frames - 1, int(n_frames * speed_factor))
        new_indices = np.clip(new_indices, 0, n_frames - 1)
        
        # Interpolate to get new frames
        resampled = np.zeros_like(aug)
        target_indices = np.linspace(0, len(new_indices) - 1, n_frames)
        
        for feat in range(aug.shape[1]):
            new_values = np.interp(new_indices, np.arange(n_frames), aug[:, feat])
            resampled[:, feat] = np.interp(target_indices, np.arange(len(new_values)), new_values)
        aug = resampled
        
    elif aug_type == 'combined_noise_scale':
        # Combine noise + scale for more diversity
        scale = np.random.uniform(0.9, 1.1)
        for i in range(aug.shape[0]):
            for j in range(0, 132, 4):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            for j in range(132+1404, 132+1404+63, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            for j in range(132+1404+63, 1662, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
        noise = np.random.normal(0, 0.01, aug.shape)
        aug = aug + noise
    
    return aug


def augment_data():
    DATA_PATH = os.path.join('MP_Data')
    if not os.path.exists(DATA_PATH):
        print("MP_Data not found.")
        return

    actions = sorted([f for f in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, f))])
    
    # Augmentation types to apply
    aug_types = ['noise', 'scale', 'mirror', 'temporal_jitter', 'speed', 'combined_noise_scale']
    
    # Target at least 150 sequences per class
    TARGET_COUNT = 150
    
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        sequences = sorted(
            [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))],
            key=lambda x: int(x) if x.isdigit() else x
        )
        
        current_count = len(sequences)
        if current_count == 0:
            continue
        
        # Calculate how many augmentations we need
        needed = max(0, TARGET_COUNT - current_count)
        if needed == 0:
            print(f"  {action}: already has {current_count} sequences, skipping.")
            continue
            
        print(f"Augmenting {action}: {current_count} -> {current_count + needed}+ sequences")
        
        # Find next available sequence index
        max_idx = max([int(s) for s in sequences if s.isdigit()], default=0)
        new_seq_idx = max_idx + 1
        
        # Load all original sequences
        original_sequences = []
        for seq in sequences:
            seq_path = os.path.join(action_path, seq)
            frames = []
            valid = True
            for frame_num in range(30):
                npy_path = os.path.join(seq_path, f"{frame_num}.npy")
                if not os.path.exists(npy_path):
                    valid = False
                    break
                frames.append(np.load(npy_path))
            if valid:
                original_sequences.append(np.array(frames))
        
        if not original_sequences:
            print(f"  WARNING: No valid sequences found for {action}")
            continue
        
        # Generate augmented sequences
        generated = 0
        aug_idx = 0
        while generated < needed:
            # Pick a random original sequence and a random augmentation
            orig = original_sequences[np.random.randint(len(original_sequences))]
            aug_type = aug_types[aug_idx % len(aug_types)]
            aug_idx += 1
            
            aug_frames = augment_sequence(orig, aug_type)
            
            # Save the augmented sequence
            new_seq_path = os.path.join(action_path, str(new_seq_idx))
            os.makedirs(new_seq_path, exist_ok=True)
            
            for i, frame_data in enumerate(aug_frames):
                np.save(os.path.join(new_seq_path, str(i)), frame_data)
            
            new_seq_idx += 1
            generated += 1
        
        print(f"  {action}: generated {generated} augmented sequences (total: {current_count + generated})")
    
    print("\nAugmentation Complete!")


if __name__ == "__main__":
    augment_data()
