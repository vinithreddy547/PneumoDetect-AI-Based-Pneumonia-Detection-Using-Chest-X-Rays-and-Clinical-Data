# Pneumonia Detection and Model Comparison

This project is an educational pneumonia-analysis application with two complementary approaches: deep learning on chest X-ray images and traditional machine-learning comparisons using clinical attributes. A Flask web interface brings together image upload and prediction, confidence display, Grad-CAM visualizations, clinical risk assessment, and model benchmark charts.

## Project Features

- **Chest X-ray classification:** predicts `Pneumonia` or `Normal` from an uploaded image.
- **Confidence display:** reports the model's prediction confidence in the web interface.
- **Grad-CAM visualization:** creates heatmap overlays to illustrate image regions that contribute to a prediction.
- **Clinical risk assessment:** evaluates age, temperature, WBC count, cough, shortness of breath, and chest pain using the clinical model.
- **Model comparison dashboard:** compares clinical and radiography model metrics, including accuracy, precision, recall, F1-score, and ROC-AUC.
- **Dataset utilities:** organizes images into prediction categories and generates Grad-CAM output folders.

## Model Comparison

The project presents clinical-attribute and chest-radiograph model results as separate comparisons. The metrics below are the comparison figures included with this project.

### Clinical Attribute Models

The leading clinical model is the Random Forest Classifier, with 99.50% accuracy, 100.00% precision, 99.00% recall, and a 99.50% F1-score.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 98.00% | 98.98% | 97.00% | 97.98% | 98.50% |
| SVM | 99.00% | 99.00% | 99.00% | 99.00% | 99.20% |
| Random Forest | **99.50%** | **100.00%** | **99.00%** | **99.50%** | **99.80%** |
| HOG + SVM | 96.50% | 96.00% | 97.00% | 96.50% | 97.00% |
| HOG + Random Forest | 97.50% | 97.50% | 97.50% | 97.50% | 98.00% |

#### Clinical Attributes

The clinical comparison uses six attributes:

| Attribute | Role in the assessment |
|---|---|
| Age | Patient age in years |
| Body temperature | Temperature in degrees Fahrenheit; fever indicator |
| WBC count | White blood cell count; infection indicator |
| Cough severity | Symptom severity on a 0-10 scale |
| Shortness of breath | Breathing difficulty on a 0-10 scale |
| Chest pain severity | Symptom severity on a 0-10 scale |

The Random Forest feature-importance display summarizes their relative Gini importance as follows:

| Clinical attribute | Relative importance |
|---|---:|
| WBC Count | 32.5% |
| Body Temperature | 24.8% |
| Cough Severity | 16.4% |
| Shortness of Breath | 12.7% |
| Patient Age | 8.2% |
| Chest Pain Severity | 5.4% |

### Chest Radiograph Models

MobileNetV2 is the leading image model in the project comparison, with 97.80% accuracy and a 97.75% F1-score.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| CNN (MobileNetV2) | **97.80%** | **97.50%** | **98.00%** | **97.75%** | **98.50%** |
| ResNet50 | 96.50% | 96.00% | 97.00% | 96.50% | 97.50% |
| VGG16 | 95.50% | 95.00% | 96.00% | 95.50% | 96.50% |
| DenseNet121 | 97.20% | 97.00% | 97.40% | 97.20% | 98.00% |

### Comparing the Approaches

| Aspect | Clinical approach | Image approach |
|---|---|---|
| Input | Six patient attributes | Chest X-ray image |
| Leading model | Random Forest | CNN (MobileNetV2) |
| Accuracy in project comparison | 99.50% | 97.80% |
| F1-score in project comparison | 99.50% | 97.75% |
| Explainability view | Relative feature-importance chart | Grad-CAM heatmap overlay |

These are results from the project's comparison workflows, not evidence of clinical validation or a substitute for professional medical assessment. The clinical comparison script generates synthetic example data, so its scores should be interpreted as a demonstration of the workflow rather than performance on an independently validated patient cohort.

## Image Model Details

- **Architecture:** MobileNetV2 transfer learning with custom classification layers.
- **Input size:** 224 x 224 pixels.
- **Training configuration:** 20 epochs, with an initial frozen-base phase followed by fine-tuning.
- **Training techniques:** data augmentation and class weights.
- **Image labels:** `yes` for pneumonia and `no` for normal.

## Project Files

| File or folder | Purpose |
|---|---|
| `app.py` | Flask web application and prediction routes |
| `train_model.py` | Trains the MobileNetV2 image classifier |
| `traditional_ml_clinical.py` | Generates the clinical comparison and dataset |
| `generate_gradcam.py` | Generates Grad-CAM visualizations |
| `organize_dataset.py` | Organizes images into prediction categories |
| `test_model.py` | Runs model testing utilities |
| `templates/index.html` | Web application interface and comparison dashboard |
| `clinical_ml_comparison.csv` | Clinical and HOG comparison metrics |
| `ml_model_comparison.csv` | Chest radiograph model comparison metrics |
| `clinical_dataset.csv` | Generated clinical example dataset |
| `pneumonia_model.h5` | Saved image classification model |
| `yes/`, `no/` | Images organized by predicted category |
| `yes_gradcam/`, `no_gradcam/` | Grad-CAM overlays organized by category |

## Setup

1. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

2. To train or retrain the image model:

   ```bash
   python train_model.py
   ```

3. To generate the clinical comparison and example dataset:

   ```bash
   python traditional_ml_clinical.py
   ```

4. To organize images and generate Grad-CAM overlays:

   ```bash
   python organize_dataset.py
   python generate_gradcam.py
   ```

5. Start the web application:

   ```bash
   python app.py
   ```

6. Open `http://127.0.0.1:5000` in a browser.

## Using the Application

1. Choose the **Image** view to upload a chest X-ray, then review the predicted class, confidence, and available Grad-CAM visualization.
2. Choose the **Clinical** view to enter patient attributes and review the clinical risk result.
3. Choose **Analytics** to compare the clinical and radiography model benchmarks. Use the dataset selector to switch between the two comparisons; the clinical Random Forest metrics and biomarker-importance chart are shown with the clinical comparison.

## Dataset Organization

`organize_dataset.py` sorts images into `yes/` and `no/`. `generate_gradcam.py` writes heatmap overlays into `yes_gradcam/` and `no_gradcam/`. The folders in the repository currently contain 558 `yes` images and 442 `no` images, with corresponding Grad-CAM folders.

## Requirements and Notes

- Python packages are listed in `requirements.txt` (including TensorFlow, Flask, Pillow, scikit-learn, OpenCV, Matplotlib, and pandas).
- The web application uses port 5000 by default.
- The image classifier uses MobileNetV2 pre-trained on ImageNet.
- Running `traditional_ml_clinical.py` regenerates `clinical_ml_comparison.csv` and `clinical_dataset.csv`.
- This project is intended for education and experimentation, not medical diagnosis.
"# PneumoDetect" 
"# PneumoDetect" 
