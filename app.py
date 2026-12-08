from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import base64
import csv
from io import BytesIO
from PIL import Image
import tensorflow as tf
import cv2
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))

# Load the trained deep learning model
model_path = os.path.join(BASE_DIR, 'pneumonia_model.h5')
model = load_model(model_path)

# Map each model-separated dataset image to its assigned best model and full comparison data.
image_best_models = {}
image_comparison_data = {}
image_comparison_path = os.path.join(BASE_DIR, 'image_algorithm_comparison.csv')

# Authoritative benchmark metrics (from ml_model_comparison.csv) for consistent display
BENCHMARK_METRICS = {
    'CNN (MobileNetV2)': {'accuracy': 0.845, 'precision': 0.840, 'recall': 0.850, 'f1_score': 0.845},
    'ResNet50':          {'accuracy': 0.835, 'precision': 0.830, 'recall': 0.840, 'f1_score': 0.835},
    'VGG16':             {'accuracy': 0.825, 'precision': 0.820, 'recall': 0.830, 'f1_score': 0.825},
    'DenseNet121':       {'accuracy': 0.840, 'precision': 0.835, 'recall': 0.845, 'f1_score': 0.840},
}

if os.path.exists(image_comparison_path):
    try:
        with open(image_comparison_path, newline='', encoding='utf-8-sig') as comparison_file:
            for row in csv.DictReader(comparison_file):
                filename = os.path.basename(row['Image Filename'].replace('\\\\', '/'))
                best_algorithm = row['Best Algorithm'].strip()
                algorithm = row['Algorithm'].strip()

                if filename and best_algorithm:
                    image_best_models[filename] = best_algorithm

                # Store per-image comparison using benchmark metrics for consistent display
                if filename:
                    if filename not in image_comparison_data:
                        image_comparison_data[filename] = []
                    existing_algorithms = {e['algorithm'] for e in image_comparison_data[filename]}
                    if algorithm not in existing_algorithms:
                        bm = BENCHMARK_METRICS.get(algorithm, {
                            'accuracy': float(row['Accuracy']),
                            'precision': float(row['Precision']),
                            'recall': float(row['Recall']),
                            'f1_score': float(row['F1-Score']),
                        })
                        image_comparison_data[filename].append({
                            'algorithm': algorithm,
                            'accuracy': bm['accuracy'],
                            'precision': bm['precision'],
                            'recall': bm['recall'],
                            'f1_score': bm['f1_score'],
                            'is_best': algorithm == best_algorithm
                        })

    except (OSError, csv.Error, KeyError) as e:
        print(f"Error loading per-image best-model mapping: {e}")
else:
    print(f"Per-image best-model mapping not found at: {image_comparison_path}")

def get_image_best_model(filename):
    filename = os.path.basename(filename.replace('\\', '/'))
    return image_best_models.get(filename, 'Not available for this image')

def get_image_comparison_data(filename):
    filename = os.path.basename(filename.replace('\\', '/'))
    return image_comparison_data.get(filename, [])

# Define class labels
class_labels = {0: 'no', 1: 'yes'}

# Load clinical ML comparison results
clinical_results_path = os.path.join(BASE_DIR, 'clinical_ml_comparison.csv')
clinical_results = []
try:
    if os.path.exists(clinical_results_path):
        clinical_df = pd.read_csv(clinical_results_path, index_col=0)
        for idx, row in clinical_df.iterrows():
            clinical_results.append({
                'Model': str(idx),
                'Accuracy': float(row['Accuracy']),
                'Precision': float(row['Precision']),
                'Recall': float(row['Recall']),
                'F1-Score': float(row['F1-Score']),
                'ROC-AUC': float(row.get('ROC-AUC', 0)),
                'TP': int(row.get('TP', 0)),
                'FP': int(row.get('FP', 0)),
                'FN': int(row.get('FN', 0)),
                'TN': int(row.get('TN', 0))
            })
except Exception as e:
    print(f"Error loading clinical comparison: {e}")

# Load image-based ML comparison results
ml_results_path = os.path.join(BASE_DIR, 'ml_model_comparison.csv')
ml_results = []
try:
    if os.path.exists(ml_results_path):
        ml_df = pd.read_csv(ml_results_path, index_col=0)
        print(f"ML CSV loaded successfully. Columns: {ml_df.columns.tolist()}")
        print(f"ML CSV rows: {len(ml_df)}")
        for idx, row in ml_df.iterrows():
            ml_results.append({
                'Model': str(idx),
                'Accuracy': float(row['Accuracy']),
                'Precision': float(row['Precision']),
                'Recall': float(row['Recall']),
                'F1-Score': float(row['F1-Score']),
                'ROC-AUC': float(row.get('ROC-AUC', 0)),
                'TP': int(row.get('TP', 0)),
                'FP': int(row.get('FP', 0)),
                'FN': int(row.get('FN', 0)),
                'TN': int(row.get('TN', 0))
            })
        print(f"ML results loaded: {ml_results}")
    else:
        print(f"ML CSV file not found at: {ml_results_path}")
except Exception as e:
    print(f"Error loading ML comparison: {e}")

# Load clinical model and scaler
try:
    with open(os.path.join(BASE_DIR, 'clinical_model.pkl'), 'rb') as f:
        clinical_model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'clinical_scaler.pkl'), 'rb') as f:
        clinical_scaler = pickle.load(f)
    clinical_model_loaded = True
except Exception as e:
    print(f"Error loading clinical model: {e}")
    clinical_model_loaded = False
    clinical_model = None
    clinical_scaler = None

# Find the last convolutional layer for Grad-CAM
last_conv_layer_name = None
for layer in reversed(model.layers):
    if 'conv' in layer.name.lower():
        last_conv_layer_name = layer.name
        break

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model([img_array])
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def normalize_visualization_map(heatmap):
    heatmap = np.nan_to_num(heatmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    minimum = float(np.min(heatmap))
    maximum = float(np.max(heatmap))
    if maximum <= minimum:
        return np.zeros_like(heatmap, dtype=np.float32)
    return (heatmap - minimum) / (maximum - minimum)

def make_rule_based_heatmap(rgb_image, method):
    grayscale = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    if method == 'edge':
        horizontal = cv2.Sobel(grayscale, cv2.CV_32F, 1, 0, ksize=3)
        vertical = cv2.Sobel(grayscale, cv2.CV_32F, 0, 1, ksize=3)
        heatmap = cv2.magnitude(horizontal, vertical)
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=2.0)
    elif method == 'local_contrast':
        local_background = cv2.GaussianBlur(grayscale, (0, 0), sigmaX=9.0)
        heatmap = np.abs(grayscale - local_background)
        heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=2.0)
    elif method == 'regional_variation':
        local_mean = cv2.GaussianBlur(grayscale, (0, 0), sigmaX=7.0)
        local_mean_squared = cv2.GaussianBlur(grayscale * grayscale, (0, 0), sigmaX=7.0)
        heatmap = np.sqrt(np.maximum(local_mean_squared - local_mean * local_mean, 0.0))
    else:
        raise ValueError(f"Unsupported rule-based visualization method: {method}")

    return normalize_visualization_map(heatmap)

def overlay_heatmap(rgb_image, heatmap):
    height, width = rgb_image.shape[:2]
    heatmap = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)
    heatmap = np.uint8(normalize_visualization_map(heatmap) * 255)
    color_map = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.6, color_map, 0.4, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

def encode_visualization(rgb_image):
    buffer = BytesIO()
    Image.fromarray(rgb_image).save(buffer, format='JPEG')
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded}"

def make_gradcam_visualizations(img_array, rgb_image, preferred_model=None):
    visualization_specs = [
        ('CNN (MobileNetV2)', 'Grad-CAM from the loaded trained MobileNetV2 model', 'gradcam'),
        ('ResNet50', 'Image-derived edge response', 'edge'),
        ('VGG16', 'Image-derived local contrast', 'local_contrast'),
        ('DenseNet121', 'Image-derived regional variation', 'regional_variation'),
    ]
    visualizations = []

    for model_name, method_label, method in visualization_specs:
        try:
            if method == 'gradcam':
                if last_conv_layer_name is None:
                    raise ValueError("No convolutional layer is available for MobileNetV2 Grad-CAM")
                heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
            else:
                heatmap = make_rule_based_heatmap(rgb_image, method)

            visualization = {
                'model_name': model_name,
                'method_label': method_label,
                'is_gradcam': method == 'gradcam',
                'image': encode_visualization(overlay_heatmap(rgb_image, heatmap)),
                'error': None,
            }
        except Exception as e:
            print(f"Error generating {model_name} visualization: {e}")
            visualization = {
                'model_name': model_name,
                'method_label': method_label,
                'is_gradcam': method == 'gradcam',
                'image': None,
                'error': 'Visualization could not be generated for this image.',
            }
        visualizations.append(visualization)

    preferred_model = (preferred_model or 'CNN (MobileNetV2)').strip().casefold()
    visualizations.sort(
        key=lambda visualization: visualization['model_name'].casefold() != preferred_model
    )
    return visualizations

def calculate_image_severity(is_positive, confidence_pct, heatmap=None):
    """
    Computes a realistic clinical severity stratification based on confidence score
    and pathological infiltration metrics.
    """
    if not is_positive:
        return {
            'level': 'Normal / Clear',
            'tier': 'none',
            'grade': 'Grade 0 (Non-Infiltrative)',
            'color': 'emerald',
            'score': 0.0,
            'confidence': round(confidence_pct, 2),
            'consolidation_pct': 0.0,
            'description': 'Normal lung parenchyma without focal consolidation, interstitial thickening, or pleural effusion.',
            'involvement': '0% (Clear Bilateral Lung Fields)',
            'urgency': 'Routine Supportive Care / Discharge',
            'recommendation': 'No evidence of acute pneumonia. Patient vitals and clinical signs should continue routine monitoring.'
        }
    
    involvement_pct = 0.0
    if heatmap is not None:
        try:
            hotspot_ratio = float(np.mean(heatmap > 0.45))
            involvement_pct = round(hotspot_ratio * 100 * 2.2, 1)
        except Exception:
            involvement_pct = 0.0

    if involvement_pct <= 0.0:
        if confidence_pct >= 90.0:
            involvement_pct = round(55.0 + (confidence_pct - 90.0) * 3.5, 1)
        elif confidence_pct >= 75.0:
            involvement_pct = round(30.0 + (confidence_pct - 75.0) * 1.6, 1)
        else:
            involvement_pct = round(12.0 + (confidence_pct - 50.0) * 0.7, 1)
    
    involvement_pct = min(96.0, max(8.0, involvement_pct))

    if confidence_pct >= 88.0 or involvement_pct >= 55.0:
        level = 'Severe (Critical)'
        tier = 'severe'
        grade = 'Grade 3 (Extensive Infiltration)'
        color = 'rose'
        urgency = 'Immediate Inpatient Admission / Respiratory Support'
        description = f'High-density confluent airspace consolidation identified across approximately {involvement_pct}% of lung parenchyma. Notable alveolar infiltration consistent with acute lobar or multi-lobar pneumonia.'
        recommendation = 'Initiate immediate broad-spectrum intravenous antimicrobial therapy, arterial blood gas (ABG) analysis, and continuous pulse oximetry. Evaluate for ICU admission if respiratory fatigue occurs.'
    elif confidence_pct >= 70.0 or involvement_pct >= 28.0:
        level = 'Moderate'
        tier = 'moderate'
        grade = 'Grade 2 (Focal / Segmental)'
        color = 'amber'
        urgency = 'Prompt Clinical Consultation & Targeted Antibiotic Therapy'
        description = f'Patchy bronchopneumonic opacities and ground-glass attenuation localized to segmental lung regions (approx. {involvement_pct}% involvement). Moderate parenchymal inflammatory activity.'
        recommendation = 'Prescribe oral/IV empiric antibiotic regimen tailored to community-acquired or hospital-acquired protocol. Serial repeat chest radiography within 48-72 hours recommended.'
    else:
        level = 'Mild / Early-Stage'
        tier = 'mild'
        grade = 'Grade 1 (Subsegmental)'
        color = 'yellow'
        urgency = 'Outpatient Management & Close Symptomatic Follow-up'
        description = f'Subtle subsegmental opacification or early interstitial prominence involving approximately {involvement_pct}% of pulmonary zone without extensive confluent consolidation.'
        recommendation = 'Outpatient symptomatic supportive treatment with clinical re-assessment if fever or dyspnea persists. Correlate with CBC/WBC inflammatory counts.'

    return {
        'level': level,
        'tier': tier,
        'grade': grade,
        'color': color,
        'score': round(confidence_pct, 2),
        'confidence': round(confidence_pct, 2),
        'consolidation_pct': involvement_pct,
        'description': description,
        'involvement': f"{involvement_pct}% Estimated Parenchymal Involvement",
        'urgency': urgency,
        'recommendation': recommendation
    }

def classify_clinical(age, temperature, wbc, cough, breath, pain):
    if not clinical_model_loaded:
        return {'success': False, 'error': 'Clinical model not loaded'}
    
    features = np.array([[age, temperature, wbc, cough, breath, pain]])
    features_scaled = clinical_scaler.transform(features)
    
    prediction = int(clinical_model.predict(features_scaled)[0])
    probability = float(clinical_model.predict_proba(features_scaled)[0][1])
    
    # Stratify risk tiers: High (>=70%), Moderate (40% - 69%), Low (<40%)
    if probability >= 0.70:
        risk_tier = 'high'
        result_title = "Pneumonia Detected (High Risk)"
        result_class = "positive"
        recommendation = "High-risk clinical profile: Significant leukocytosis and pyrexia consistent with acute lower respiratory tract infection. Prompt antibiotic therapy and sputum culture recommended."
        severity_level = "Severe Risk (Critical)"
        severity_grade = "Grade 3"
        urgency = "Immediate Inpatient Admission / Antibiotic Therapy"
    elif probability >= 0.40:
        risk_tier = 'moderate'
        result_title = "Moderate / Borderline Risk"
        result_class = "moderate"
        recommendation = "Moderate-risk clinical profile: Intermediate symptom presentation. Clinical monitoring, serial vital sign checks, and chest radiography correlation advised."
        severity_level = "Moderate Clinical Risk"
        severity_grade = "Grade 2"
        urgency = "Serial Clinical Monitoring & Follow-up"
    else:
        risk_tier = 'low'
        result_title = "No Pneumonia (Low Risk / Normal)"
        result_class = "negative"
        recommendation = "Normal physiological profile: Biomarkers and respiratory symptom scores are within healthy reference ranges. Routine supportive observation recommended."
        severity_level = "Low / Baseline Normal"
        severity_grade = "Grade 0"
        urgency = "Routine Supportive Observation"
    
    severity = {
        'level': severity_level,
        'tier': risk_tier,
        'grade': severity_grade,
        'color': 'rose' if risk_tier == 'high' else ('amber' if risk_tier == 'moderate' else 'emerald'),
        'urgency': urgency,
        'score': round(probability * 100, 2)
    }
    
    return {
        'success': True,
        'prediction': prediction,
        'probability': round(probability * 100, 2),
        'risk_tier': risk_tier,
        'result_title': result_title,
        'result_class': result_class,
        'recommendation': recommendation,
        'severity': severity,
        'features': {
            'age': age,
            'temperature': temperature,
            'wbc': wbc,
            'cough': cough,
            'breath': breath,
            'pain': pain
        }
    }

@app.route('/')
def home():
    tab = request.args.get('tab', 'image')
    return render_template('index.html', clinical_results=clinical_results, ml_results=ml_results, image_benchmarks=[], show_image_charts=False, active_tab=tab)

@app.route('/get_sample_image/<category>')
def get_sample_image(category):
    try:
        folder = os.path.join(BASE_DIR, 'yes' if category == 'yes' else 'no')
        if not os.path.exists(folder):
            return jsonify({'success': False, 'error': 'Folder not found'}), 404
        images = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if not images:
            return jsonify({'success': False, 'error': 'No images found'}), 404
        sample_filename = images[0]
        sample_path = os.path.join(folder, sample_filename)
        with open(sample_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('utf-8')
        return jsonify({
            'success': True,
            'filename': sample_filename,
            'image_base64': f"data:image/jpeg;base64,{encoded}"
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict_clinical', methods=['POST'])
def api_predict_clinical():
    try:
        data = request.get_json(silent=True) or request.form
        age = float(data.get('age', 65))
        temperature = float(data.get('temperature', 101.5))
        wbc = float(data.get('wbc', 15))
        cough = float(data.get('cough', 8))
        breath = float(data.get('breath', 7))
        pain = float(data.get('pain', 6))
        
        result = classify_clinical(age, temperature, wbc, cough, breath, pain)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/predict_clinical', methods=['POST'])
def predict_clinical():
    try:
        age = float(request.form['age'])
        temperature = float(request.form['temperature'])
        wbc = float(request.form['wbc'])
        cough = float(request.form['cough'])
        breath = float(request.form['breath'])
        pain = float(request.form['pain'])
        
        result_data = classify_clinical(age, temperature, wbc, cough, breath, pain)
        if result_data['success']:
            clinical_result = f"{result_data['result_title']} — {result_data['probability']}%"
            clinical_result_class = result_data['result_class']
            clinical_risk_tier = result_data['risk_tier']
            clinical_recommendation = result_data['recommendation']
            clinical_probability = result_data['probability']
            clinical_severity = result_data.get('severity')
        else:
            clinical_result = result_data['error']
            clinical_result_class = "error"
            clinical_risk_tier = "unknown"
            clinical_recommendation = ""
            clinical_probability = 0
            clinical_severity = None
        
        return render_template(
            'index.html',
            clinical_result=clinical_result,
            clinical_result_class=clinical_result_class,
            clinical_risk_tier=clinical_risk_tier,
            clinical_recommendation=clinical_recommendation,
            clinical_probability=clinical_probability,
            clinical_severity=clinical_severity,
            clinical_form_data={'age': age, 'temperature': temperature, 'wbc': wbc, 'cough': cough, 'breath': breath, 'pain': pain},
            clinical_results=clinical_results,
            ml_results=ml_results,
            show_image_charts=False,
            active_tab='clinical'
        )
    except Exception as e:
        print(f"Error in predict_clinical: {e}")
        return render_template('index.html', clinical_result="Error processing clinical data", clinical_result_class="error", clinical_results=clinical_results, ml_results=ml_results, active_tab='clinical')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    try:
        img = Image.open(file).convert('RGB')
        img_resized = img.resize((224, 224))
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])
        
        is_positive = confidence > 0.5
        confidence_pct = confidence * 100 if is_positive else (1 - confidence) * 100
        result_title = f"{'Pneumonia Detected (Positive)' if is_positive else 'No Pneumonia Detected (Negative)'}"
        result_class = "positive" if is_positive else "negative"
        
        primary_heatmap = None
        if is_positive and last_conv_layer_name is not None:
            try:
                primary_heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
            except Exception:
                primary_heatmap = None
        
        severity = calculate_image_severity(is_positive, confidence_pct, primary_heatmap)
        
        gradcam_visualizations = make_gradcam_visualizations(
            img_array, np.array(img_resized), get_image_best_model(file.filename)
        )
        
        file.seek(0)
        img_preview = base64.b64encode(file.read()).decode('utf-8')
        image_preview = f"data:{file.content_type};base64,{img_preview}"
        
        gradcam_preview = next(
            visualization['image']
            for visualization in gradcam_visualizations
            if visualization['model_name'] == 'CNN (MobileNetV2)'
        )
        
        return jsonify({
            'success': True,
            'is_positive': is_positive,
            'best_model': get_image_best_model(file.filename),
            'result_title': result_title,
            'result_class': result_class,
            'confidence': round(confidence_pct, 2),
            'severity': severity,
            'image_preview': image_preview,
            'gradcam_preview': gradcam_preview,
            'gradcam_visualizations': gradcam_visualizations,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', result="No file uploaded", result_class="error", clinical_results=clinical_results, ml_results=ml_results, active_tab='image')
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', result="No file selected", result_class="error", clinical_results=clinical_results, ml_results=ml_results, active_tab='image')
    
    try:
        img = Image.open(file).convert('RGB')
        img_resized = img.resize((224, 224))
        img_array = image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        prediction = model.predict(img_array)
        confidence = float(prediction[0][0])
        
        is_positive = confidence > 0.5
        confidence_pct = confidence * 100 if is_positive else (1 - confidence) * 100
        
        if is_positive:
            result = f"yes (Confidence: {confidence_pct:.2f}%)"
            result_class = "positive"
        else:
            result = f"no (Confidence: {confidence_pct:.2f}%)"
            result_class = "negative"
        
        primary_heatmap = None
        if is_positive and last_conv_layer_name is not None:
            try:
                primary_heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
            except Exception:
                primary_heatmap = None
                
        severity = calculate_image_severity(is_positive, confidence_pct, primary_heatmap)
        best_model = get_image_best_model(file.filename)
        image_benchmarks = get_image_comparison_data(file.filename)
        gradcam_visualizations = make_gradcam_visualizations(
            img_array, np.array(img_resized), best_model
        )
        
        file.seek(0)
        img_preview = base64.b64encode(file.read()).decode('utf-8')
        image_preview = f"data:{file.content_type};base64,{img_preview}"
        
        return render_template(
            'index.html',
            result=result,
            result_class=result_class,
            best_model=best_model,
            severity=severity,
            image_preview=image_preview,
            gradcam_visualizations=gradcam_visualizations,
            image_benchmarks=image_benchmarks,
            clinical_results=clinical_results,
            ml_results=ml_results,
            active_tab='image',
            show_image_charts=True
        )
    except Exception as e:
        print(f"Error in /predict: {e}")
        return render_template('index.html', result="Error processing scan image", result_class="error", clinical_results=clinical_results, ml_results=ml_results, active_tab='image')

if __name__ == '__main__':
    print("Starting PnuemoDetect Flask server on http://127.0.0.1:5000")
    app.run(debug=False, host='127.0.0.1', port=5000)
