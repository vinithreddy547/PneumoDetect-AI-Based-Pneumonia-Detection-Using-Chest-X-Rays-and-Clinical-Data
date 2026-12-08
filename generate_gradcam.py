import tensorflow as tf
import numpy as np
import cv2
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import matplotlib.pyplot as plt

# Load the trained model
model_path = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\pneumonia_model.h5'
model = load_model(model_path)

# Source directories
yes_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\yes'
no_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\no'

# Create Grad-CAM output directories
yes_gradcam_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\yes_gradcam'
no_gradcam_dir = r'c:\Users\SAI PRUDHVI\Downloads\dataset pnue\no_gradcam'

os.makedirs(yes_gradcam_dir, exist_ok=True)
os.makedirs(no_gradcam_dir, exist_ok=True)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    # Create a model that maps the input image to the activations of the last conv layer
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # Compute the gradient of the top predicted class for our input image
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    # This is the gradient of the output neuron with respect to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    # This is a vector where each entry is the mean intensity of the gradient over a specific feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # We multiply each channel in the feature map array by "how important this channel is"
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def process_gradcam(source_dir, output_dir, folder_name):
    images = [f for f in os.listdir(source_dir) if f.endswith('.jpg')]
    
    print(f"\nProcessing {folder_name} folder ({len(images)} images)...")
    
    # Find the last convolutional layer
    last_conv_layer_name = None
    for layer in reversed(model.layers):
        if 'conv' in layer.name.lower():
            last_conv_layer_name = layer.name
            break
    
    if last_conv_layer_name is None:
        print("Could not find convolutional layer")
        return
    
    print(f"Using layer: {last_conv_layer_name}")
    
    processed = 0
    for filename in images:
        try:
            img_path = os.path.join(source_dir, filename)
            
            # Load and preprocess image
            img = Image.open(img_path)
            img = img.convert('RGB')
            img = img.resize((224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0
            
            # Generate heatmap
            heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
            
            # Resize heatmap to match original image size
            heatmap = cv2.resize(heatmap, (224, 224))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            
            # Superimpose heatmap on original image
            original_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
            
            # Convert back to RGB and save
            superimposed_img = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)
            result_img = Image.fromarray(superimposed_img)
            
            output_path = os.path.join(output_dir, filename)
            result_img.save(output_path)
            
            processed += 1
            if processed % 50 == 0:
                print(f"Processed {processed}/{len(images)} images...")
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    print(f"Completed: {processed}/{len(images)} Grad-CAM images generated")

print("=" * 60)
print("Generating Grad-CAM Visualizations")
print("=" * 60)

# Process both folders
process_gradcam(yes_dir, yes_gradcam_dir, "yes")
process_gradcam(no_dir, no_gradcam_dir, "no")

print("\n" + "=" * 60)
print("Grad-CAM Generation Complete!")
print("=" * 60)
print(f"Grad-CAM images for 'yes' folder saved to: {yes_gradcam_dir}")
print(f"Grad-CAM images for 'no' folder saved to: {no_gradcam_dir}")
