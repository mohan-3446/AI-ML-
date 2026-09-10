# FER2013 Dataset — exactly what to download

## Recommended

Download a FER2013 image-folder release containing `train/`, `val/` and `test/` folders. A current Kaggle mirror matching this layout is listed in the project README/reference notes.

Expected class folders:

```text
train/angry
train/disgust
train/fear
train/happy
train/neutral
train/sad
train/surprise
```

The same seven folders should exist under `val/` and `test/` when those splits are supplied.

## Also supported

The original FER2013 CSV (`fer2013.csv`) containing `emotion`, `pixels`, and optionally `Usage` columns. Put it at:

```text
data/raw/fer2013.csv
```

The loader converts each 48×48 pixel row to a grayscale tensor and normalizes it to `[0, 1]`.

## Dataset size / split note

The supplied report states 28,709 training images and 7,178 test images. The 7,178 test examples correspond to the commonly described combined public and private test portions; some public mirrors expose only the 3,589-image public test portion. The code supports either a complete CSV with all non-training examples as the test set or a folder-based train/val/test dataset.

## Group-image testing data

FER2013 is primarily an individual-face expression dataset. After training, use a separate collection of **ordinary group photographs containing multiple visible faces** for the real-world group-image stage. Keep these images out of training so the group demo measures the intended deployment scenario.
