# IPCV_Sign_And_Traffic_Light
This repository holds the Image Processing and Computer Vision, Sign and Traffic Light classifier project
# The data is coming from LISA data set -> 
All the sign data come from ->  https://www.kaggle.com/datasets/mmontiel/tiny-lisa-traffic-sign-detection-dataset?resource=download
                                They also asked for a citing of thier paper which is as follows - 

                                M. Lopez-Montiel, U. Orozco-Rosas, M. Sánchez-Adame, K. Picos and O. H. M. Ross, "Evaluation Method of Deep Learning-Based Embedded Systems for Traffic Sign Detection," in IEEE Access, vol. 9, pp. 101217-101238, 2021, doi: 10.1109/ACCESS.2021.3097969.

All the given stop light data comes from LISA TrafficLight data set in which we are only using Day Clip 1, which is then split into the 
3 given sections, Testing, Training, and Validation -> https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset
                                                       They alsoasked for a given citation as well

                                                       Jensen MB, Philipsen MP, Møgelmose A, Moeslund TB, Trivedi MM. Vision for Looking at Traffic Lights: Issues, Survey, and Perspectives. I E E E Transactions on Intelligent Transportation Systems. 2016 Feb 3;17(7):1800-1815. Available from, DOI: 10.1109/TITS.2015.2509509

                                                       Philipsen, M. P., Jensen, M. B., Møgelmose, A., Moeslund, T. B., & Trivedi, M. M. (2015, September). Traffic light detection: A learning algorithm and evaluations on challenging dataset. In intelligent transportation systems (ITSC), 2015 IEEE 18th international conference on (pp. 2341-2345). IEEE.


To Keep all data sizes the same, each set has been changed to a png + both have been trimmed to 900 total samples

## Project summary

The goal of this project is to detect and label 9 traffic sign and 5 traffic light states in dash cam frames. Each frame is analyzed by the YOLOv8 model, and each detection is then cropped and verified by a second method, either the ResNet18 or the HSV/Harris+NNDR pipeline. 

## Video

https://drive.google.com/file/d/17efspQyEiuwbQHILQp0JTBHggyt4f_MY/view?usp=sharing

## Setup

Requires Python 3.12 and an NVIDIA GPU with CUDA.

```bash
git clone https://github.com/TM-Projectz/IPCV_Sign_And_Traffic_Light.git
cd IPCV_Sign_And_Traffic_Light
python -m venv .venv
.venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

Run all commands from the repository root.

**Inference (all three pipelines on 5 example images, saved to `models/compare_5/`):**
```bash
python Scripts/compare_5.py
```

**Evaluation: YOLOv8 only vs. YOLOv8 + HSV / Harris & NNDR:**
```bash
python Scripts/splitPipeline.py
```

**Evaluation: YOLOv8 + ResNet18:**
```bash
python Scripts/Yolov8toResnet18.py
```

## Main results (test set)

| Pipeline | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLOv8 only (baseline) | 0.821 | 0.951 | 0.899 | 0.655 |
| YOLOv8 + ResNet18 | 0.826 | 0.964 | 0.898 | 0.655 |
| YOLOv8 + HSV / Harris & NNDR | 0.579 | 0.673 | 0.526 | 0.384 |

## Use of AI
Our use of AI mostly contributed to making sure that our scripts were working as expected and then writing the script for the comparison of our approaches. Apart from that, it was useful in applying the concepts learned in class to our project case. AI was also applied to the organization of our presentation.
