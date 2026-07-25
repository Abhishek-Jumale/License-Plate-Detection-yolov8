# Driving License Plate Detection

A computer vision project that detects vehicle license plates in images using **YOLOv8** and extracts the plate text using **Tesseract OCR**.

## Overview

The pipeline has two stages:

1. **Detection** — a YOLOv8 model (`yolov8n.pt`) fine-tuned on annotated car images locates the license plate and draws a bounding box around it.
2. **Recognition** — the cropped plate region is passed to `pytesseract` to read the characters.

Training was done on the [Car License Plate Detection dataset](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) by Andrew M. V. Dadario, which contains ~433 annotated car images in Pascal VOC XML format.

## Dataset

- **Source:** Kaggle — `andrewmvd/car-plate-detection`
- **Format:** Images (`.png`) with matching Pascal VOC annotations (`.xml`)
- **Split:** 80% train / 10% validation / 10% test
- **Not included in this repo** — download it from Kaggle before running the notebook.

Preprocessing converts the XML annotations into YOLO format and organizes the files into the standard folder layout that Ultralytics expects:

```
datasets/cars_license_plate_new/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

## Model

- **Architecture:** YOLOv8 nano (`yolov8n.pt`)
- **Classes:** 1 (`license_plate`)
- **Epochs:** 100
- **Batch size:** 16
- **Image size:** 640
- **Device:** CUDA

### Training metrics

Training metrics tracked include mAP@0.5 and mAP@0.5:0.95, plotted across epochs:

![Accuracy over epochs](assets/Accuracy_over_epochs.png)

The model reaches **~0.9 mAP@0.5** and **~0.55 mAP@0.5:0.95** after roughly 10 epochs and stays stable through epoch 100.

## Requirements

```bash
pip install -r requirements.txt
```

You will also need Tesseract installed on your system for OCR:

- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
- **macOS:** `brew install tesseract`
- **Windows:** [download the installer](https://github.com/UB-Mannheim/tesseract/wiki)

## How to run

1. Download the dataset from Kaggle and place it under `datasets/` (or update the `dataset_path` variable in the notebook).
2. Open `driving-license-plate-detection.ipynb` in Jupyter, VS Code, or Colab.
3. Run the cells in order — parse annotations, split the data, train, then evaluate on a sample image.

The trained weights are saved as `best_license_plate_model.pt`.

## Project structure

```
├── driving-license-plate-detection.ipynb   # Main notebook
├── requirements.txt                        # Python dependencies
├── assets/                                 # Images used in the README
├── README.md                               # You are here
└── .gitignore
```

## Results

The model produces bounding boxes around detected plates with a confidence score, and Tesseract reads the plate text from the cropped region.

<p align="center">
  <img src="assets/results.png" alt="Detection on a red Polo" width="45%"/>
  <img src="assets/results_.png" alt="Detection on a blue Polo with OCR label" width="45%"/>
</p>

Left: detection with confidence score.
Right: detection with the plate text (`MH01AV8866`) read by Tesseract and shown in the label.

## Notes

- The notebook was developed on Kaggle, so some paths (`/kaggle/input/...`) will need to be updated when running locally.
- OCR accuracy on license plates can be finicky — for cleaner results consider preprocessing the crop (grayscale, threshold, deskew) before passing it to Tesseract.

## License

MIT — feel free to use this for learning or as a starting point for your own projects.
