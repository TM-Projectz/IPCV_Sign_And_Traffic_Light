import pandas as pd 
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
output = BASE / "CSV_Files"
signs_path = BASE / "CSV_Files" / "annotations.csv"
stoplight_path = BASE / "CSV_Files" / "frameAnnotationsBOX.csv"


stoplight_df = pd.read_csv(stoplight_path, sep=";") 
signs_df = pd.read_csv(signs_path)

'''
Both need work = the signs_df has no extra column so first I will remove all
uneeded infomation from the stoplight_df and propperly change the filename as well
to match the correct naming convention.

After this both only given the x and y positions of the corner but the YOLOv8
model needs the center of the bounding box along with the width and the hight so 
each df will have the correct calculations and changes needed to process
'''

lights = stoplight_df[['Filename', 'Annotation tag', 
                                    'Upper left corner X', 'Upper left corner Y',
                                    'Lower right corner X', 'Lower right corner Y']].copy()
lights.columns = ["filename", "class", "xmin", "ymin", "xmax", "ymax"]

# This is removing the dayTest part of the file name along with changing the
# jpg to png name, also makes stop and go seperate from the sign stop and go
lights['filename'] = lights['filename'].str.replace(".jpg", ".png", regex=True)
lights['filename'] = lights['filename'].str.replace("dayTest/", "", regex=True)
lights["class"] = "light_" + lights["class"] 

#doing the same for the sign vs the light
signs = signs_df.rename(columns={"x1": "xmin", "y1": "ymin", "x2": "xmax", "y2": "ymax"})
signs = signs[["filename", "class", "xmin", "ymin", "xmax", "ymax"]].copy()
signs["class"] = "sign_" + signs["class"]  

#combineds them together then outputs them as labels.csv
combined = pd.concat([signs, lights], ignore_index=True)
combined.to_csv(output / "labels.csv", index=False)

print(combined["class"].value_counts())

