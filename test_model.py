from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# Load the trained model
model_path = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\pneumonia_model.h5'
model = load_model(model_path)

# Test images from both folders
negative_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\Pnuemonia\Negative'
positive_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\Pnuemonia\Positive'

# Get sample images
negative_images = [os.path.join(negative_dir, f) for f in os.listdir(negative_dir)[:5]]
positive_images = [os.path.join(positive_dir, f) for f in os.listdir(positive_dir)[:5]]

print("=" * 60)
print("Testing Model Predictions")
print("=" * 60)

def predict_image(img_path, expected_label):
    try:
        img = Image.open(img_path)
        img = img.convert('RGB')
        img = img.resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        prediction = model.predict(img_array, verbose=0)
        confidence = float(prediction[0][0])
        
        if confidence > 0.5:
            predicted = "PNEUMONIA"
            conf_pct = confidence * 100
        else:
            predicted = "NO PNEUMONIA"
            conf_pct = (1 - confidence) * 100
        
        status = "✓ CORRECT" if predicted == expected_label else "✗ WRONG"
        
        print(f"\nFile: {os.path.basename(img_path)}")
        print(f"Expected: {expected_label}")
        print(f"Predicted: {predicted} ({conf_pct:.2f}%)")
        print(f"Status: {status}")
        
        return predicted == expected_label
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False

print("\n" + "=" * 60)
print("NEGATIVE SAMPLES (Expected: NO PNEUMONIA)")
print("=" * 60)
negative_correct = 0
for img_path in negative_images:
    if predict_image(img_path, "NO PNEUMONIA"):
        negative_correct += 1

print("\n" + "=" * 60)
print("POSITIVE SAMPLES (Expected: PNEUMONIA)")
print("=" * 60)
positive_correct = 0
for img_path in positive_images:
    if predict_image(img_path, "PNEUMONIA"):
        positive_correct += 1

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Negative samples: {negative_correct}/5 correct ({negative_correct/5*100:.0f}%)")
print(f"Positive samples: {positive_correct}/5 correct ({positive_correct/5*100:.0f}%)")
print(f"Total: {negative_correct + positive_correct}/10 correct ({(negative_correct + positive_correct)/10*100:.0f}%)")
print("=" * 60)
