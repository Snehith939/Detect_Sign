"""Remove augmented data folders from MP_Data, keeping only original sequences."""
import os
import shutil

DATA_PATH = 'MP_Data'
# Original counts before augmentation
ORIGINAL_COUNTS = {
    'chair': 55,
    'father': 64,
    'hello': 64,
    'mother': 72,
    'sit': 54
}

for action, orig_count in ORIGINAL_COUNTS.items():
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        continue
    
    folders = sorted(
        [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))],
        key=lambda x: int(x) if x.isdigit() else x
    )
    
    # Keep only the first orig_count folders
    to_remove = folders[orig_count:]
    print(f'{action}: {len(folders)} total, keeping {orig_count}, removing {len(to_remove)}')
    
    for folder in to_remove:
        folder_path = os.path.join(action_path, folder)
        shutil.rmtree(folder_path)

print('\nDone! Augmented data removed.')

# Verify
for action in ORIGINAL_COUNTS:
    action_path = os.path.join(DATA_PATH, action)
    n = len([f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))])
    print(f'  {action}: {n} sequences')
