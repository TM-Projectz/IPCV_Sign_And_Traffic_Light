import random
from pathlib import Path
from PIL import Image

# 1. Define your source and destination folders
source_dir = Path("../Raw_Day1Frames/frames")
dest_dir = Path("../Processed_Frames")
num_to_process = 900

dest_dir.mkdir(parents=True, exist_ok=True)

# 2. Find all .jpg and .jpeg files (case-insensitive)
jpg_files = [
    f for f in source_dir.iterdir()
    if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg"}
]

# 3. Verify there are enough files before proceeding
if len(jpg_files) < num_to_process:
    print(f"Only found {len(jpg_files)} JPG files, which is fewer than {num_to_process}.")
    print("Aborting.")
else:
    # 4. Randomly select 900 unique files
    selected_files = random.sample(jpg_files, num_to_process)

    # 5. Convert, save to destination, and delete the original
    for file_path in selected_files:
        # Change the file extension to .png for the destination path
        new_file_path = dest_dir / f"{file_path.stem}.png"
        
        with Image.open(file_path) as img:
            # Convert to RGB to prevent errors with CMYK or grayscale JPGs
            img.convert("RGB").save(new_file_path, format="PNG")
        
        # Remove the original JPG to complete the "move"
        file_path.unlink()

    print(f"Successfully converted and moved {num_to_process} files to '{dest_dir}'.")