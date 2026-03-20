import os
import pandas as pd
import shutil
import argparse

def filter_asl_citizen(csv_path, videos_dir, output_dir, target_glosses):
    """
    Filters ASL Citizen videos based on target glosses and moves them to the output directory.
    
    Args:
    csv_path (str): Path to the dataset CSV file (e.g., 'train.csv', 'val.csv', or 'test.csv').
    videos_dir (str): Directory containing the video files.
    output_dir (str): Directory where the filtered videos will be saved (e.g., 'Raw_Dataset').
    target_glosses (list): List of glosses (words) to extract.
    """
    
    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at {csv_path}")
        return

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # Attempt to identify the correct columns
    # Common variations: 'Gloss', 'gloss', 'Label', 'label' for the word
    # 'Video', 'video', 'File', 'file', 'filename' for the video file
    
    gloss_col = None
    file_col = None
    
    possible_gloss_cols = ['Gloss', 'gloss', 'Label', 'label', 'Sign', 'sign']
    possible_file_cols = ['Video', 'video', 'File', 'file', 'Filename', 'filename', 'video_file']

    for col in df.columns:
        if col in possible_gloss_cols:
            gloss_col = col
        if col in possible_file_cols:
            file_col = col
            
    if not gloss_col or not file_col:
        print("Could not automatically identify 'Gloss' or 'Filename' columns.")
        print(f"Available columns: {list(df.columns)}")
        print("Please edit the script to specify the correct column names.")
        return

    print(f"Detected columns - Gloss: '{gloss_col}', Filename: '{file_col}'")
    
    # Normalize target glosses to lowercase for matching
    targets = [t.lower() for t in target_glosses]
    
    # Filter metadata
    # We check if the gloss (lowercased) is in our target list
    df['gloss_lower'] = df[gloss_col].astype(str).str.lower()
    filtered_df = df[df['gloss_lower'].isin(targets)]
    
    print(f"Found {len(filtered_df)} matches for {target_glosses}.")
    
    for index, row in filtered_df.iterrows():
        gloss = row[gloss_col]
        filename = row[file_col]
        
        # Some datasets just give the ID, need to append .mp4
        if not str(filename).lower().endswith('.mp4'):
            filename = str(filename) + ".mp4"
            
        source_path = os.path.join(videos_dir, filename)
        
        # Create destination folder for this gloss
        # e.g. Raw_Dataset/Mother/
        dest_folder = os.path.join(output_dir, gloss)
        os.makedirs(dest_folder, exist_ok=True)
        
        dest_path = os.path.join(dest_folder, filename)
        
        if os.path.exists(source_path):
            shutil.copy2(source_path, dest_path)
            # print(f"Copied {filename} to {dest_path}")
        else:
            print(f"Warning: Video file not found: {source_path}")

    print("Extraction complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter ASL Citizen Dataset")
    parser.add_argument("--csv", required=True, help="Path to the CSV file (e.g., train.csv)")
    parser.add_argument("--videos", required=True, help="Path to the folder containing video files")
    parser.add_argument("--output", default="Raw_Dataset", help="Output directory (default: Raw_Dataset)")
    parser.add_argument("--words", nargs='+', required=True, help="List of words to extract (e.g. Mother Father)")
    
    args = parser.parse_args()
    
    filter_asl_citizen(args.csv, args.videos, args.output, args.words)
