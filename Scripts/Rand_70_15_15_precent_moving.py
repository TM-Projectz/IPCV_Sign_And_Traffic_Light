import random
import shutil
from pathlib import Path

source_dir = Path("../Processed_Frames")
dest_1 = Path("../Light_Data_Testing")
dest_2 = Path("../Light_Data_Training")
dest_3 = Path("../Light_Data_Validation")

num_to_process = 900
dest1 = int(num_to_process * 0.15)  # 135
dest2 = int(num_to_process * 0.70)  # 630
dest3 = int(num_to_process * 0.15)  # 135

png_files = [
    f for f in source_dir.iterdir()
    if f.is_file() and f.suffix.lower() in {".png", ".jpeg"}
]

selected_files = random.sample(png_files, num_to_process)

# 1. Slice the 900 selected files into 3 non-overlapping lists
split_1 = selected_files[:dest1]
split_2 = selected_files[dest1 : dest1 + dest2]
split_3 = selected_files[dest1 + dest2 :]

# 2. Pair each destination with its slice and move the files
for dest, files in [(dest_1, split_1), (dest_2, split_2), (dest_3, split_3)]:
    dest.mkdir(parents=True, exist_ok=True)
    for file_path in files:
        shutil.move(str(file_path), str(dest / file_path.name))
    print(f"Moved {len(files)} files to {dest.name}")