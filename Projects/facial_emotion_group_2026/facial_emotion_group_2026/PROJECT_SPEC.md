# Project Specification & Source Mapping

## Primary supplied project report

The project report frames the system as statistical analysis of facial expressions and emotion recognition in groups. It specifies: group-image emotion analysis, facial detection followed by per-person emotion classification, aggregation/statistical analysis, FER2013, 48×48 grayscale preprocessing, and a 13-layer Sequential CNN. It also lists OpenCV, Keras/TensorFlow, NumPy, Pandas, Matplotlib and Seaborn in the implementation stack.

### Architecture extracted from the report

The algorithm section specifies an input shape of `(48, 48, 1)`; Conv2D layers with 32, 64 and 128 filters; 2×2 max-pooling; dropout; Flatten; Dense(1024, ReLU); Dropout(0.5); and Dense(7, Softmax). The report states this is a 13-layer CNN. The implementation counts the three dropout(0.25) stages as separate layers so the complete sequence is exactly 13 layers.

### Group pipeline extracted from the report

The module division is: Input Image → Image Preprocessing → Pre-training → Emotional Face Detection using Sequential CNN → Output. The output is expected to include emotion labels plus statistical metrics/confidence measures, and the report emphasizes aggregation of individual emotional states for a group.

### Dataset extracted from the report

FER2013 is described as seven emotion classes, grayscale 48×48 images, with 28,709 training images and 7,178 test images in the report.

## Supporting SCNN paper

`SCNN_Sequential_convolutional_neural_network_for_human_action_recognition_in_videos.pdf` describes an SCNN that combines convolutional and recurrent operations to preserve spatial structure while modeling temporal dependencies in video feature maps. It explicitly differs from flattening feature maps into vectors before recurrence.

This is useful as conceptual support for the report's Sequential CNN terminology, but the current project uses a static-image 13-layer Sequential Keras CNN because the resume/project specification is for group images rather than recurrent video recognition.

## Supporting group-level emotion paper

`1709.01688.pdf` describes a group-level pipeline using face detection, deep face features and classifier ensembles. It reports using OpenCV Haar cascades as a fallback after a DLIB frontal detector and highlights practical challenges such as differing face scales, illumination changes, occlusion and global context. Our implementation retains the Haar detector requested in the project specification and keeps inference face-by-face before aggregation.

## Dataset references found during verification

Kaggle currently exposes a FER-2013 dataset with 48×48 grayscale faces, seven labels and 28,709 training examples. A folder-based Kaggle mirror exposes train/val/test directories. These are external references; the project itself remains dataset-agnostic and can consume either folder-form data or the standard CSV.
