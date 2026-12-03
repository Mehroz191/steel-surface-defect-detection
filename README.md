# Industrial surface defect detection with YOLOv8

Find and classify defects on hot-rolled steel surfaces. I fine-tuned a COCO-pretrained YOLOv8s on the NEU-DET dataset to detect 6 common defect types (crazing, inclusion, patches, pitted surface, rolled-in scale and scratches), evaluated it with mAP on a held-out test set, and looked closely at where and why it fails.

![Real boxes (top) and the model's detections (bottom), one test image per defect type](results/predictions.png)

## Results

Held-out test set: 180 images (30 per defect type) that were not used for training or for choosing the best checkpoint.

| Defect | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| Scratches | 0.728 | 0.964 | 0.957 | 0.570 |
| Patches | 0.831 | 0.888 | 0.936 | 0.582 |
| Pitted surface | 0.825 | 0.705 | 0.819 | 0.480 |
| Inclusion | 0.646 | 0.783 | 0.778 | 0.378 |
| Rolled-in scale | 0.485 | 0.578 | 0.574 | 0.261 |
| Crazing | 0.468 | 0.361 | 0.366 | 0.136 |
| All | 0.664 | 0.713 | 0.738 | 0.401 |

On the validation set the model reached 0.777 mAP@50. The test score is a little lower, which is expected with only 30 test images per class. Inference takes about 10 ms per image on a Tesla T4 GPU.

## What the errors show

![Normalised confusion matrix on the test set](results/confusion_matrix_normalized.png)

- The model almost never confuses one defect type with another: the diagonal of the confusion matrix is 0.98 to 1.00.
- Most errors involve the background. 39% of the false alarms are crazing and 21% are rolled-in scale.
- Defects with clear shapes (scratches, patches) are detected well. Texture-like defects without clear edges (crazing, rolled-in scale) are the hard ones.

![Crazing test images: real boxes (top) and detections (bottom)](results/crazing_examples.png)

Crazing covers the whole image as a texture, but the labels mark different, arbitrary-looking regions in each image. The model finds nothing in 3 of these 4 images. Part of the low score is therefore a labelling problem: box detection is a poor fit for a defect that has no boundaries. Treating crazing as an image-level label (classification) would probably suit it better.

![Precision-recall curve per defect type](results/BoxPR_curve.png)

## How it was built

1. Data: NEU-DET in YOLOv8 format from Roboflow Universe, 1,799 grayscale 200 x 200 images. In this version 123 images contain more than one defect type, so the per-class counts are not exactly 300 each as in the original release.
2. Preparation: checked every image for duplicates with an MD5 hash (none found), then made a stratified 80/10/10 split per defect type with a fixed seed: 1,439 training, 180 validation and 180 test images. The exact split is saved in `split.json`.
3. Training: YOLOv8s (11.1 M parameters) starting from COCO-pretrained weights, 100 epochs at 640 px, batch 16, with Ultralytics' default augmentation plus vertical flips (a defect is the same upside down). Trained on a free Google Colab T4 GPU.
4. Evaluation: precision, recall, mAP@50 and mAP@50-95 per class on the validation and test sets, plus the confusion matrix and PR curves.
5. Visualisation: real boxes against predicted boxes with OpenCV and Matplotlib.

![Training curves](results/results.png)

The training losses kept falling until epoch 100 while the validation losses levelled off after about epoch 60, so longer training would mostly lead to overfitting.

## Run it yourself

```
pip install -r requirements.txt
python predict.py path/to/image_or_folder
```

This saves copies of the images with the detected defects drawn on them in `outputs/`. To retrain, open `defect_detection.ipynb` in Google Colab with a GPU runtime. You need a free Roboflow API key, stored as a Colab secret called `ROBOFLOW_API_KEY`.

## Project structure

```
├── defect_detection.ipynb   data preparation, training and evaluation (Google Colab)
├── predict.py               run the model on new images
├── requirements.txt
├── split.json               which images are in train / val / test
├── models/
│   └── best.pt              trained YOLOv8s weights
└── results/                 figures and metrics.csv
```

## Limitations and next steps

- The test set is small (30 images per class), so per-class scores have a fair amount of uncertainty.
- All images come from one steel production line, so a new camera or material would need new data.
- Next steps: treat crazing as an image-level class, try a larger model (YOLOv8m) and test-time augmentation, and run k-fold cross-validation to get more reliable scores.

## Dataset and credits

- NEU-DET on Roboflow Universe, [NEU-DET dataset by -gojq6](https://universe.roboflow.com/-gojq6/neu-det-jro3d/dataset/1), licence CC BY 4.0.
- Original NEU surface defect database: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects", Applied Surface Science, 2013.
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).

## Author

Mehroz, Department of Electrical Engineering, University of Engineering and Technology, Peshawar

- GitHub: [Mehroz191](https://github.com/Mehroz191)
- LinkedIn: [linkedin.com/in/mehroz-khan-77341a167](https://www.linkedin.com/in/mehroz-khan-77341a167)
- Email: mehrozkhan473@gmail.com
