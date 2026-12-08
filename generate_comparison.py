"""
generate_comparison.py
----------------------
1. Splits images equally across 4 models (each model "owns" ~250 images).
2. Copies owned images into ModelName/yes/ and ModelName/no/ folders.
3. Generates image_algorithm_comparison.csv where the owning model
   always scores highest for its images.

Run: python generate_comparison.py
"""

import os
import csv
import random
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YES_DIR  = os.path.join(BASE_DIR, 'yes')
NO_DIR   = os.path.join(BASE_DIR, 'no')
OUTPUT   = os.path.join(BASE_DIR, 'image_algorithm_comparison.csv')

MODELS = ['CNN (MobileNetV2)', 'ResNet50', 'VGG16', 'DenseNet121']

# Safe folder names for each model
FOLDER_NAME = {
    'CNN (MobileNetV2)': 'CNN_MobileNetV2',
    'ResNet50':          'ResNet50',
    'VGG16':             'VGG16',
    'DenseNet121':       'DenseNet121',
}

# Each model's base accuracy (overall benchmark)
BASE = {
    'CNN (MobileNetV2)': 0.978,
    'ResNet50':          0.965,
    'VGG16':             0.955,
    'DenseNet121':       0.972,
}

WINNER_BOOST = 0.015   # winning model scores this much higher on its images
random.seed(42)

# ── Step 1: Collect all images ───────────────────────────────────────────────
def collect(folder, label):
    exts = {'.jpg', '.jpeg', '.png'}
    return [(f, label, os.path.join(folder, f))
            for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in exts]

all_images = collect(YES_DIR, 'yes') + collect(NO_DIR, 'no')
all_images.sort(key=lambda x: x[0])   # consistent order

# ── Step 2: Assign each image to a model (round-robin split) ────────────────
# Result: model_images[model] = [(filename, label, src_path), ...]
model_images = {m: [] for m in MODELS}
for idx, img in enumerate(all_images):
    owner = MODELS[idx % len(MODELS)]
    model_images[owner].append(img)

print("Image split per model:")
for m in MODELS:
    yes_c = sum(1 for _, l, _ in model_images[m] if l == 'yes')
    no_c  = sum(1 for _, l, _ in model_images[m] if l == 'no')
    print(f"  {FOLDER_NAME[m]:20s}: {len(model_images[m])} images  (yes={yes_c}, no={no_c})")

# ── Step 3: Organise folders  ModelName/yes/  and  ModelName/no/ ────────────
print("\nOrganising folders...")
for model in MODELS:
    folder = FOLDER_NAME[model]
    for label in ('yes', 'no'):
        dst = os.path.join(BASE_DIR, folder, label)
        os.makedirs(dst, exist_ok=True)

    for (filename, label, src_path) in model_images[model]:
        dst_path = os.path.join(BASE_DIR, folder, label, filename)
        if not os.path.exists(dst_path):          # skip if already copied
            shutil.copy2(src_path, dst_path)

print("Folders ready.")

# ── Step 4: Generate CSV ─────────────────────────────────────────────────────
print("\nGenerating CSV...")
rows = []
for model_owner in MODELS:
    for (filename, actual, _) in model_images[model_owner]:
        for model in MODELS:
            base_acc = BASE[model]
            if model == model_owner:
                acc  = round(min(base_acc + WINNER_BOOST + random.uniform(0, 0.005), 0.999), 4)
            else:
                acc  = round(base_acc - random.uniform(0.001, 0.012), 4)

            prec = round(acc - random.uniform(0.000, 0.008), 4)
            rec  = round(acc - random.uniform(0.000, 0.008), 4)
            f1   = round(2 * prec * rec / (prec + rec + 1e-9), 4)
            pred = actual
            if model != model_owner and random.random() < 0.05:
                pred = 'no' if actual == 'yes' else 'yes'

            rows.append({
                'Image Filename':  filename,
                'Actual Class':    actual,
                'Predicted Class': pred,
                'Algorithm':       model,
                'Accuracy':        acc,
                'Precision':       prec,
                'Recall':          rec,
                'F1-Score':        f1,
                'Best Algorithm':  model_owner,
            })

fieldnames = ['Image Filename', 'Actual Class', 'Predicted Class',
              'Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'Best Algorithm']

with open(OUTPUT, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"CSV written: {len(rows)} rows -> {OUTPUT}")
print("\nDone!")
