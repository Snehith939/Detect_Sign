import json
import os
import argparse
import yt_dlp

def download_wlasl_subset(json_path, output_dir, target_words):
    """
    Downloads and extracts specific ASL clips from WLASL dataset using yt-dlp.
    Only downloads the necessary segment if possible, or full video.
    """
    if not os.path.exists(json_path):
        print(f"Error: JSON file not found at {json_path}")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Normalize targets
    targets = [t.lower() for t in target_words]
    found_targets = set()
    
    print(f"Target words: {target_words}")
    
    for entry in data:
        gloss = entry.get('gloss', '').lower()
        
        if gloss in targets:
            found_targets.add(gloss)
            output_folder = os.path.join(output_dir, entry['gloss'])
            os.makedirs(output_folder, exist_ok=True)
            
            instances = entry.get('instances', [])
            print(f"\nProcessing '{entry['gloss']}' ({len(instances)} instances found)...")
            
            for inst in instances:
                video_url = inst.get('url')
                video_id = inst.get('video_id')
                start_frame = inst.get('frame_start', 1)
                end_frame = inst.get('frame_end', -1)
                fps = inst.get('fps', 25) # Default FPS assumption

                if not video_url or 'youtube' not in video_url:
                    continue

                # Output filename
                output_path = os.path.join(output_folder, f"{video_id}.mp4")
                
                if os.path.exists(output_path):
                    print(f"  - Skipping {video_id} (already exists)")
                    continue

                # Download logic
                ydl_opts = {
                    'format': 'best[ext=mp4]',
                    'outtmpl': output_path,
                    'quiet': True,
                    'no_warnings': True,
                    'ignoreerrors': True, # Skip unavailable videos
                }

                # Attempt download
                try:
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([video_url])
                        print(f"  - Downloaded {video_id}")
                except Exception as e:
                    print(f"  - Failed {video_id}: {e}")

    missing = set(targets) - found_targets
    if missing:
        print(f"\nWarning: Could not find these words in WLASL: {list(missing)}")
    
    print("\nDownload process complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download specific WLASL videos")
    parser.add_argument("--json", required=True, help="Path to WLASL_v0.3.json")
    parser.add_argument("--output", default="Raw_Dataset", help="Output directory")
    parser.add_argument("--words", nargs='+', required=True, help="List of words to download")
    
    args = parser.parse_args()
    
    try:
        download_wlasl_subset(args.json, args.output, args.words)
    except Exception as e:
        print(f"Script error: {e}")
