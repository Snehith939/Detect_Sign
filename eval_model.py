"""Evaluate model on all data with detailed classification report."""
import numpy as np
import os
from tensorflow.keras.models import load_model
from collections import Counter
from sklearn.metrics import classification_report

# Load best model if available, else standard model
if os.path.exists('action_best.h5'):
    print("Loading best checkpoint model (action_best.h5)...")
    model = load_model('action_best.h5')
else:
    print("Loading standard model (action.h5)...")
    model = load_model('action.h5')

actions = np.load('actions.npy')

DATA_PATH = 'MP_Data'
label_map = {label:num for num, label in enumerate(actions)}
sequences, labels = [], []

min_sequences = min(
    len([f for f in os.listdir(os.path.join(DATA_PATH, a)) if os.path.isdir(os.path.join(DATA_PATH, a, f))])
    for a in actions
)

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    folders = sorted(
        [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))],
        key=lambda x: int(x) if x.isdigit() else x
    )[:min_sequences]
    
    for seq_folder in folders:
        try:
            window = []
            for frame_num in range(30):
                res = np.load(os.path.join(action_path, seq_folder, f'{frame_num}.npy'))
                # Match training: pose + hands only
                pose = res[:132]
                lh = res[132+1404:132+1404+63]
                rh = res[132+1404+63:]
                features = np.concatenate([pose, lh, rh])
                window.append(features)
            sequences.append(window)
            labels.append(label_map[action])
        except:
            pass

X = np.array(sequences)
y_labels = np.array(labels)

predictions = model.predict(X, verbose=0)
pred_classes = np.argmax(predictions, axis=1)

overall_acc = (pred_classes == y_labels).mean() * 100

# Write results to file
with open('eval_results.txt', 'w') as f:
    f.write(f'Actions: {actions}\n')
    f.write(f'Total samples: {len(y_labels)}\n')
    f.write(f'Overall accuracy: {overall_acc:.1f}%\n\n')
    
    f.write('Per-class results:\n')
    for i, action in enumerate(actions):
        mask = y_labels == i
        acc = (pred_classes[mask] == i).mean() * 100 if mask.sum() > 0 else 0
        pred_dist = Counter(pred_classes[mask].tolist())
        pred_names = {actions[k]: v for k, v in pred_dist.items()}
        f.write(f'  {action}: {acc:.0f}% accuracy - predicted as {pred_names}\n')
    
    f.write('\nConfusion matrix:\n')
    f.write(f'{"":>10}')
    for a in actions:
        f.write(f'{a:>10}')
    f.write('\n')
    for i, action in enumerate(actions):
        mask = y_labels == i
        f.write(f'{action:>10}')
        for j in range(len(actions)):
            f.write(f'{(pred_classes[mask] == j).sum():>10}')
        f.write('\n')
    
    # Classification report
    f.write('\n\nClassification Report:\n')
    report = classification_report(y_labels, pred_classes, target_names=actions, digits=3)
    f.write(report)

print(f'Overall accuracy: {overall_acc:.1f}%')
print(f'\n{report}')
print('Full results saved to eval_results.txt')
