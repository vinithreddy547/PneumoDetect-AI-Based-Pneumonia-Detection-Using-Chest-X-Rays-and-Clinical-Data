from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os
import shutil

# Load the trained model
model_path = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\pneumonia_model.h5'
model = load_model(model_path)

# Source directories
negative_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\Pnuemonia\Negative'
positive_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\Pnuemonia\Positive'

# Create new organized directories
yes_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\yes'
no_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\no'

# Create directories if they don't exist
os.makedirs(yes_dir, exist_ok=True)
os.makedirs(no_dir, exist_ok=True)

print("=" * 60)
print("Organizing Dataset Based on Model Predictions")
print("=" * 60)

def process_images(source_dir, folder_name):
    images = [os.path.join(source_dir, f) for f in os.listdir(source_dir) if f.endswith('.jpg')]
    
    yes_count = 0
    no_count = 0
    
    print(f"\nProcessing {folder_name} folder ({len(images)} images)...")
    
    for img_path in images:
        try:
            img = Image.open(img_path)
            img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0
            
            prediction = model.predict(img_array, verbose=0)
            confidence = float(prediction[0][0])
            
            filename = os.path.basename(img_path)
            
            if confidence > 0.5:
                # Predicted as pneumonia -> move to 'yes' folder
                dest_path = os.path.join(yes_dir, filename)
                shutil.copy2(img_path, dest_path)
                yes_count += 1
            else:
                # Predicted as no pneumonia -> move to 'no' folder
                dest_path = os.path.join(no_dir, filename)
                shutil.copy2(img_path, dest_path)
                no_count += 1
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    print(f"From {folder_name}: {yes_count} -> yes, {no_count} -> no")
    return yes_count, no_count

# Process both folders
neg_yes, neg_no = process_images(negative_dir, "Negative")
pos_yes, pos_no = process_images(positive_dir, "Positive")

# Count total in new folders
total_yes = len(os.listdir(yes_dir))
total_no = len(os.listdir(no_dir))

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Total images in 'yes' folder (Pneumonia): {total_yes}")
print(f"Total images in 'no' folder (No Pneumonia): {total_no}")
print(f"Total: {total_yes + total_no}")
print("=" * 60)
print("\nDataset organized successfully!")
print(f"Images predicted as PNEUMONIA are in: {yes_dir}")
print(f"Images predicted as NO PNEUMONIA are in: {no_dir}")
