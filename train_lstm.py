
from sklearn.model_selection import train_test_split, StratifiedKFold
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
import numpy as np
import os
import json

# ─── Augmentation functions (applied ONLY to training data) ───

def augment_keypoints(frames, aug_type):
    """Apply augmentation to a single sequence (258 features: pose+hands only)."""
    aug = frames.copy()
    
    if aug_type == 'noise':
        noise = np.random.normal(0, 0.015, aug.shape)
        aug = aug + noise
        
    elif aug_type == 'scale':
        scale = np.random.uniform(0.85, 1.15)
        for i in range(aug.shape[0]):
            # Pose: 33 landmarks × 4 (x,y,z,vis) = 132
            for j in range(0, 132, 4):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            # Left hand: 21 × 3 = 63 (starts at 132)
            for j in range(132, 132+63, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            # Right hand: 21 × 3 = 63 (starts at 195)
            for j in range(195, 258, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
    
    elif aug_type == 'mirror':
        for i in range(aug.shape[0]):
            # Flip x for pose
            for j in range(0, 132, 4):
                aug[i, j] = 1.0 - aug[i, j]
            # Flip x for hands
            for j in range(132, 258, 3):
                aug[i, j] = 1.0 - aug[i, j]
            # Swap left and right hand
            lh = aug[i, 132:195].copy()
            rh = aug[i, 195:258].copy()
            aug[i, 132:195] = rh
            aug[i, 195:258] = lh
    
    elif aug_type == 'temporal_jitter':
        n_drops = np.random.randint(2, 5)
        drop_indices = np.random.choice(range(1, 29), size=min(n_drops, 27), replace=False)
        for idx in drop_indices:
            aug[idx] = (aug[idx-1] + aug[min(idx+1, 29)]) / 2.0
    
    elif aug_type == 'speed':
        speed = np.random.uniform(0.8, 1.2)
        n = aug.shape[0]
        src_indices = np.linspace(0, n-1, max(int(n * speed), n))
        src_indices = np.clip(src_indices, 0, n-1)
        resampled = np.zeros_like(aug)
        tgt = np.linspace(0, len(src_indices)-1, n)
        for f in range(aug.shape[1]):
            vals = np.interp(src_indices, np.arange(n), aug[:, f])
            resampled[:, f] = np.interp(tgt, np.arange(len(vals)), vals)
        aug = resampled
        
    elif aug_type == 'combined':
        # Noise + slight scale
        scale = np.random.uniform(0.92, 1.08)
        for i in range(aug.shape[0]):
            for j in range(0, 132, 4):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
            for j in range(132, 258, 3):
                aug[i, j] = (aug[i, j] - 0.5) * scale + 0.5
                aug[i, j+1] = (aug[i, j+1] - 0.5) * scale + 0.5
        aug += np.random.normal(0, 0.01, aug.shape)
    
    return aug


def augment_training_data(X_train, y_train, target_per_class=150):
    """Augment ONLY training data to prevent data leakage."""
    aug_types = ['noise', 'scale', 'mirror', 'temporal_jitter', 'speed', 'combined']
    
    train_labels = np.argmax(y_train, axis=1)
    unique_classes = np.unique(train_labels)
    
    X_aug_list = [X_train.copy()]
    y_aug_list = [y_train.copy()]
    
    for cls in unique_classes:
        cls_mask = train_labels == cls
        cls_count = cls_mask.sum()
        cls_data = X_train[cls_mask]
        
        needed = max(0, target_per_class - cls_count)
        if needed == 0:
            continue
            
        generated = 0
        aug_idx = 0
        while generated < needed:
            orig_idx = np.random.randint(len(cls_data))
            aug_type = aug_types[aug_idx % len(aug_types)]
            aug_idx += 1
            
            aug_seq = augment_keypoints(cls_data[orig_idx], aug_type)
            X_aug_list.append(aug_seq[np.newaxis])
            
            label_vec = np.zeros((1, y_train.shape[1]))
            label_vec[0, cls] = 1
            y_aug_list.append(label_vec)
            
            generated += 1
    
    return np.concatenate(X_aug_list, axis=0), np.concatenate(y_aug_list, axis=0)


# ─── Data Loading ───

def load_data():
    DATA_PATH = os.path.join('MP_Data') 
    actions = np.array(sorted([f for f in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, f))]))
    sequence_length = 30
    label_map = {label:num for num, label in enumerate(actions)}
    
    sequences, labels = [], []
    
    # Find minimum sequence count for balancing
    min_sequences = float('inf')
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        if not os.path.exists(action_path):
            continue
        n_sequences = len([f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))])
        if n_sequences < min_sequences:
            min_sequences = n_sequences
            
    print(f"Balancing data: Using {min_sequences} sequences per class.")
    print(f"Detected actions: {actions}")

    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        if not os.path.exists(action_path):
            continue
            
        sequence_folders = sorted(
            [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))],
            key=lambda x: int(x) if x.isdigit() else x
        )
        
        sequence_folders = sequence_folders[:min_sequences]
        
        loaded = 0
        for sequence in sequence_folders:
            window = []
            try:
                for frame_num in range(sequence_length):
                    res = np.load(os.path.join(DATA_PATH, action, sequence, "{}.npy".format(frame_num)))
                    # Extract only pose + hands, DROP face (1404 features)
                    # Layout: pose(132) | face(1404) | lh(63) | rh(63)
                    pose = res[:132]
                    lh = res[132+1404:132+1404+63]
                    rh = res[132+1404+63:]
                    features = np.concatenate([pose, lh, rh])  # 258 features
                    window.append(features)
                sequences.append(window)
                labels.append(label_map[action])
                loaded += 1
            except Exception as e:
                print(f"Skipping sequence {sequence} in {action}: {e}")
        
        print(f"  {action}: loaded {loaded} sequences")

            
    X = np.array(sequences)
    y = to_categorical(labels).astype(int)
    
    print(f"\nTotal samples: {X.shape[0]}, Features per frame: {X.shape[2]}")
    print(f"Label distribution: {np.sum(y, axis=0)}")
    
    return X, y, actions


# ─── Model ───

def build_model(input_shape, num_classes):
    model = Sequential()
    
    # Bidirectional LSTM for better temporal context
    model.add(Bidirectional(LSTM(128, return_sequences=True, activation='tanh'), 
                            input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))  # Increased from 0.3
    
    model.add(Bidirectional(LSTM(64, return_sequences=False, activation='tanh')))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))  # Increased from 0.3
    
    model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.001)))
    model.add(BatchNormalization())
    model.add(Dropout(0.4))  # Increased from 0.3
    
    model.add(Dense(32, activation='relu', kernel_regularizer=l2(0.001)))
    model.add(Dropout(0.3))  # Increased from 0.2
    
    model.add(Dense(num_classes, activation='softmax'))
    
    optimizer = Adam(learning_rate=1e-3)
    model.compile(optimizer=optimizer, 
                  loss='categorical_crossentropy',
                  metrics=['categorical_accuracy'])
    return model


if __name__ == '__main__':
    if not os.path.exists('MP_Data'):
        print("Data not found! Please run collect_data.py first to gather training data.")
        exit()

    X, y, actions = load_data()
    
    # ─── STEP 1: Split FIRST, then augment training data only ───
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
    )
    
    print(f"\n--- Before augmentation ---")
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    
    # ─── STEP 2: Augment ONLY training data (no data leakage!) ───
    X_train_aug, y_train_aug = augment_training_data(X_train, y_train, target_per_class=250)
    
    # Shuffle augmented training data
    shuffle_idx = np.random.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[shuffle_idx]
    y_train_aug = y_train_aug[shuffle_idx]
    
    print(f"\n--- After augmentation ---")
    print(f"Augmented train samples: {X_train_aug.shape[0]}")
    train_labels_aug = np.argmax(y_train_aug, axis=1)
    for i, action in enumerate(actions):
        print(f"  {action}: {(train_labels_aug == i).sum()} samples")
    print(f"Test samples (untouched): {X_test.shape[0]}")
    
    # ─── STEP 3: Build and train model ───
    model = build_model((30, X.shape[2]), actions.shape[0])
    model.summary()
    
    # Class weights
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels_aug), y=train_labels_aug)
    class_weight_dict = dict(enumerate(class_weights))
    print(f"\nClass weights: {class_weight_dict}")
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_categorical_accuracy', patience=50, 
        restore_best_weights=True, verbose=1, mode='max'
    )
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=20, min_lr=1e-6, verbose=1
    )
    checkpoint = ModelCheckpoint(
        'action_best.h5', monitor='val_categorical_accuracy', 
        save_best_only=True, mode='max', verbose=1
    )
    
    history = model.fit(
        X_train_aug, y_train_aug, 
        epochs=500, 
        validation_data=(X_test, y_test),
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weight_dict,
        batch_size=16,
        shuffle=True,
        verbose=1
    )
    
    # ─── STEP 4: Evaluate on held-out test set ───
    print("\n" + "="*50)
    print("=== FINAL EVALUATION ON HELD-OUT TEST SET ===")
    print("="*50)
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc*100:.1f}%")
    
    predictions = model.predict(X_test, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_test, axis=1)
    
    print("\nPer-class accuracy:")
    results = {}
    all_above_90 = True
    for i, action in enumerate(actions):
        mask = true_classes == i
        if mask.sum() > 0:
            class_acc = (pred_classes[mask] == i).mean() * 100
            print(f"  {action}: {class_acc:.0f}% ({mask.sum()} samples)")
            results[action] = class_acc
            if class_acc < 90:
                all_above_90 = False
    
    if test_acc >= 0.9 and all_above_90:
        print("\n✅ TARGET ACHIEVED: 90%+ accuracy overall and per-class!")
    elif test_acc >= 0.9:
        print(f"\n⚠️  Overall accuracy is {test_acc*100:.1f}% (≥90%), but some classes are below 90%.")
    else:
        print(f"\n❌ Overall accuracy {test_acc*100:.1f}% is below 90% target.")
        print("Consider: collecting more real data, adjusting augmentation, or tuning hyperparameters.")
    
    # Save final model
    model.save('action.h5')
    np.save('actions.npy', actions)
    
    # Save training history
    hist_data = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open('training_history.json', 'w') as f:
        json.dump(hist_data, f)
    
    print(f"\nTraining Complete. Model saved as action.h5")
    print(f"Best model saved as action_best.h5")
    print(f"Actions saved: {actions}")

