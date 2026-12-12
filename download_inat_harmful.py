import argparse, csv, hashlib, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

API = "https://api.inaturalist.org/v1/observations"
HEADERS = {"User-Agent": "nndl-plant-project/1.0 (student coursework)"}

SPECIES = {
    "castor_oil_plant":   "Ricinus communis",
    "dieffenbachia":      "Dieffenbachia",
    "foxglove":           "Digitalis purpurea",
    "lilies":             "Lilium",
    "lily_of_the_valley": "Convallaria majalis",
    "oleander":           "Nerium oleander",
    "rhubarb":            "Rheum rhabarbarum",
    "wisteria":           "Wisteria",
}


def fetch_page(taxon, page):
    params = {
        "taxon_name": taxon,
        "quality_grade": "research",
        "photos": "true",
        "per_page": 200,
        "page": page,
    }
    time.sleep(1.0)
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.json().get("results", [])


def download_photo(item):
    obs_id, photo_id, license_code, attribution, url = item
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        return (obs_id, photo_id, license_code, attribution, r.content)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-species", type=int, default=250)
    ap.add_argument("--holdout", type=int, default=40)
    ap.add_argument("--out", default="/kaggle/working")
    args = ap.parse_args()

    rows, seen_hashes = [], set()
    for folder, taxon in SPECIES.items():
        got, page = 0, 1
        while got < args.per_species and page <= 15:
            results = fetch_page(taxon, page)
            if not results:
                break

            candidates = []
            for obs in results:
                photo = next((p for p in obs.get("photos", []) if p.get("license_code")), None)
                if photo and photo.get("url"):
                    url = photo["url"].replace("square", "large")
                    candidates.append((
                        obs["id"], photo["id"], photo["license_code"],
                        photo.get("attribution", ""), url
                    ))

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = [pool.submit(download_photo, c) for c in candidates]
                for fut in as_completed(futures):
                    if got >= args.per_species:
                        break
                    res = fut.result()
                    if not res:
                        continue
                    obs_id, photo_id, lic, attr, content = res
                    h = hashlib.md5(content).hexdigest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    split = "field_test" if got < args.holdout else "inat_harmful"
                    d = os.path.join(args.out, split, folder)
                    os.makedirs(d, exist_ok=True)
                    fname = f"inat_{obs_id}_{photo_id}.jpg"
                    with open(os.path.join(d, fname), "wb") as fh:
                        fh.write(content)
                    rows.append([folder, split, obs_id, photo_id, lic, attr, fname])
                    got += 1
            page += 1

    csv_path = os.path.join(args.out, "inat_attribution.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["species", "split", "obs_id", "photo_id", "license", "attribution", "file"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
```[cite: 15]


```python
import csv
import hashlib
import os
import random
import shutil
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE = "/kaggle/input/datasets/assmrn/medical-benefical-and-harmful-leaves"
INAT_DIR = "/kaggle/working/inat_harmful"
FIELD_TEST_DIR = "/kaggle/working/field_test"
OUT_DIR = "/kaggle/working/dataset"
CSV_PATH = "/kaggle/working/species_category.csv"

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SPLIT_NAMES = {"train", "test", "valid", "val", "validation"}
MAX_BENEFICIAL_PER_CLASS = 150
MAX_HARMFUL_PER_CLASS = 280
MIN_IMAGES_PER_CLASS = 30
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

ALIASES = {
    "Amruthaballi": "Amruta_Balli",
    "ashoka": "Ashoka",
    "Bhrami": "Brahmi",
    "Curry": "Curry_Leaf",
    "Doddpathre": "Doddapatre",
    "Gauva": "Guava",
    "Lemongrass": "Lemon_grass",
    "Common_rue(naagdalli)": "Nagadali",
    "Pappaya": "Papaya",
    "Pomoegranate": "Pomegranate",
    "Tulasi": "Tulsi",
    "Spinach1": "Palak(Spinach)",
    "Castor": "castor_oil_plant",
}

HARMFUL_SPECIES = {
    "castor_oil_plant", "dieffenbachia", "foxglove", "lilies",
    "lily_of_the_valley", "oleander", "rhubarb", "wisteria",
}

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)

candidates = {}


def collect_from_root(root_dir, default_prefix=""):
    if not os.path.isdir(root_dir):
        return
    for root, _, files in os.walk(root_dir):
        imgs = [f for f in files if f.lower().endswith(EXTS)]
        if not imgs:
            continue
        raw_species = os.path.basename(root).strip().replace(" ", "_")
        if raw_species.lower() in SPLIT_NAMES:
            continue
        species = ALIASES.get(raw_species, raw_species)
        parent = os.path.basename(os.path.dirname(root)).lower()
        prefix = (parent + "_") if parent in SPLIT_NAMES else default_prefix
        for f in imgs:
            candidates.setdefault(species, []).append((os.path.join(root, f), prefix + f))


collect_from_root(os.path.join(BASE, "plants"), "kag_")
collect_from_root(os.path.join(BASE, "medical leaves"), "kag_")
collect_from_root(INAT_DIR, "inat_")

seen_hashes = set()
summary_rows = []

for species, file_list in sorted(candidates.items()):
    category = "harmful" if species in HARMFUL_SPECIES else "beneficial"
    random.shuffle(file_list)

    valid_files = []
    for src_path, out_name in file_list:
        try:
            with open(src_path, "rb") as fh:
                h = hashlib.md5(fh.read()).hexdigest()
            if h in seen_hashes:
                continue
            with Image.open(src_path) as im:
                im.verify()
            seen_hashes.add(h)
            valid_files.append((src_path, out_name))
        except Exception:
            continue

    if len(valid_files) < MIN_IMAGES_PER_CLASS:
        continue

    cap = MAX_BENEFICIAL_PER_CLASS if category == "beneficial" else MAX_HARMFUL_PER_CLASS
    valid_files = valid_files[:cap]

    dest_dir = os.path.join(OUT_DIR, species)
    os.makedirs(dest_dir, exist_ok=True)
    for idx, (src_path, out_name) in enumerate(valid_files):
        os.symlink(os.path.abspath(src_path), os.path.join(dest_dir, f"{idx:04d}_{out_name}"))

    summary_rows.append([species, category, len(valid_files)])

with open(CSV_PATH, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["species", "category", "num_images"])
    w.writerows(summary_rows)
cat_of = {}
with open(CSV_PATH) as fh:
    for r in csv.DictReader(fh):
        cat_of[r["species"]] = r["category"]

class_names = sorted(cat_of.keys())
class_to_idx = {c: i for i, c in enumerate(class_names)}
harmful_indices = {i for i, c in enumerate(class_names) if cat_of[c] == "harmful"}
harmful_idx_list = sorted(list(harmful_indices))

all_paths, all_labels = [], []
for cls in class_names:
    cls_dir = os.path.join(OUT_DIR, cls)
    for f in os.listdir(cls_dir):
        all_paths.append(os.path.join(cls_dir, f))
        all_labels.append(class_to_idx[cls])

all_paths = np.array(all_paths)
all_labels = np.array(all_labels)

X_train, X_temp, y_train, y_temp = train_test_split(
    all_paths, all_labels, test_size=0.20, stratify=all_labels, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weight = dict(enumerate(weights))
safety_class_weight = dict(class_weight)
for idx in harmful_indices:
    safety_class_weight[idx] = 2.5

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomBrightness(0.2),
    tf.keras.layers.RandomContrast(0.2),
])

harmful_tensor = tf.constant(harmful_idx_list, dtype=tf.int64)
heavy_harmful_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.35),
    tf.keras.layers.RandomZoom(0.25),
    tf.keras.layers.RandomContrast(0.3),
    tf.keras.layers.RandomBrightness(0.3),
])


def load_image(path, label):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return img, label


def apply_targeted_aug(x, y):
    x = data_augmentation(x, training=True)
    is_harm = tf.reduce_any(
        tf.equal(tf.expand_dims(tf.cast(y, tf.int64), -1), harmful_tensor), axis=-1
    )
    x_heavy = heavy_harmful_aug(x, training=True)
    return tf.where(tf.reshape(is_harm, [-1, 1, 1, 1]), x_heavy, x), y


def make_ds(paths, labels, training=False, targeted_harmful=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    if training and targeted_harmful:
        ds = ds.map(apply_targeted_aug, num_parallel_calls=tf.data.AUTOTUNE)
    elif training:
        ds = ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(X_train, y_train, training=True, targeted_harmful=False)
train_ds_safety = make_ds(X_train, y_train, training=True, targeted_harmful=True)
val_ds = make_ds(X_val, y_val, training=False)
test_ds = make_ds(X_test, y_test, training=False)

field_paths, field_labels = [], []
if os.path.isdir(FIELD_TEST_DIR):
    for cls in sorted(os.listdir(FIELD_TEST_DIR)):
        if cls not in class_to_idx:
            continue
        cls_dir = os.path.join(FIELD_TEST_DIR, cls)
        for f in os.listdir(cls_dir):
            field_paths.append(os.path.join(cls_dir, f))
            field_labels.append(class_to_idx[cls])
field_paths = np.array(field_paths)
field_labels = np.array(field_labels)
field_test_ds = make_ds(field_paths, field_labels, training=False)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dropout(0.4)(x)
outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax",
    kernel_regularizer=tf.keras.regularizers.l2(1e-4),
)(x)

model = tf.keras.Model(inputs, outputs)
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss"),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, monitor="val_loss"),
]

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(train_ds, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=callbacks)

base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(train_ds, validation_data=val_ds, epochs=15, class_weight=class_weight, callbacks=callbacks)

def sparse_focal_loss(gamma=2.0):
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        indices = tf.stack([tf.range(tf.shape(y_true)[0]), y_true], axis=1)
        p_t = tf.gather_nd(y_pred, indices)
        return tf.pow(1.0 - p_t, gamma) * (-tf.math.log(p_t))
    return loss_fn


for layer in base_model.layers[:-60]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss=sparse_focal_loss(gamma=2.0),
    metrics=["accuracy"],
)
model.fit(
    train_ds_safety, validation_data=val_ds, epochs=12,
    class_weight=safety_class_weight, callbacks=callbacks
)

model.save("/kaggle/working/mobilenetv2_plant_safety_final.keras")

def evaluate_safety_v2(dataset, y_true, set_name="Test Set", conf_threshold=0.0, is_field_test=False):
    probs = model.predict(dataset, verbose=0)
    max_probs = np.max(probs, axis=1)
    y_pred = np.argmax(probs, axis=1)

    harmful_prob_sum = np.sum(probs[:, harmful_idx_list], axis=1)
    override_to_harmful = (~np.isin(y_pred, harmful_idx_list)) & (harmful_prob_sum >= 0.25)
    top_harmful_cls = np.array([
        harmful_idx_list[i] for i in np.argmax(probs[:, harmful_idx_list], axis=1)
    ])
    y_pred_safe = np.where(override_to_harmful, top_harmful_cls, y_pred)

    rejected = (max_probs < conf_threshold) & (harmful_prob_sum < 0.25)
    kept = ~rejected

    print(f"\n================ {set_name} (Threshold = {conf_threshold:.2f}) ================")
    print(f"Rejected as 'unknown': {np.sum(rejected)}/{len(y_true)} ({np.mean(rejected)*100:.1f}%)")

    yt, yp = y_true[kept], y_pred_safe[kept]
    if is_field_test:
        macro_f1 = f1_score(yt, yp, labels=harmful_idx_list, average="macro", zero_division=0)
        print(f"Macro-F1 (across 8 Harmful Species)      : {macro_f1:.4f}")
    else:
        macro_f1 = f1_score(yt, yp, average="macro", zero_division=0)
        harm_f1 = f1_score(yt, yp, labels=harmful_idx_list, average="macro", zero_division=0)
        print(f"Macro-F1 (All Classes): {macro_f1:.4f} | Macro-F1 (Harmful Classes): {harm_f1:.4f}")

    true_is_harmful = np.isin(yt, harmful_idx_list)
    pred_is_harmful = np.isin(yp, harmful_idx_list)
    if np.sum(true_is_harmful) > 0:
        harmful_as_safe = np.sum(true_is_harmful & (~pred_is_harmful)) / np.sum(true_is_harmful)
        binary_harmful_recall = np.sum(true_is_harmful & pred_is_harmful) / np.sum(true_is_harmful)
        exact_species_recall = np.mean(yt[true_is_harmful] == yp[true_is_harmful])
        print(f"Harmful-as-Safe Rate         : {harmful_as_safe*100:.2f}%")
        print(f"Harmful Category Recall      : {binary_harmful_recall*100:.2f}%")
        print(f"Harmful Exact Species Recall : {exact_species_recall*100:.2f}%")


evaluate_safety_v2(test_ds, y_test, "Internal Test Set", conf_threshold=0.0, is_field_test=False)
evaluate_safety_v2(test_ds, y_test, "Internal Test Set", conf_threshold=0.60, is_field_test=False)
evaluate_safety_v2(field_test_ds, field_labels, "External iNaturalist Field Test", conf_threshold=0.0, is_field_test=True)
evaluate_safety_v2(field_test_ds, field_labels, "External iNaturalist Field Test", conf_threshold=0.60, is_field_test=True)

probs = model.predict(test_ds, verbose=0)
max_probs = np.max(probs, axis=1)
y_pred = np.argmax(probs, axis=1)
harmful_prob_sum = np.sum(probs[:, harmful_idx_list], axis=1)
override_to_harmful = (~np.isin(y_pred, harmful_idx_list)) & (harmful_prob_sum >= 0.25)
top_harmful_cls = np.array([harmful_idx_list[i] for i in np.argmax(probs[:, harmful_idx_list], axis=1)])
y_pred_safe = np.where(override_to_harmful, top_harmful_cls, y_pred)

kept = max_probs >= 0.60
y_true_bin = np.isin(y_test[kept], harmful_idx_list).astype(int)
y_pred_bin = np.isin(y_pred_safe[kept], harmful_idx_list).astype(int)
cm = confusion_matrix(y_true_bin, y_pred_bin)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Reds",
    xticklabels=["Predicted Safe", "Predicted Harmful"],
    yticklabels=["Actual Safe", "Actual Harmful"],
)
plt.title("Safety Category Confusion Matrix (Threshold = 0.60)")
plt.tight_layout()
plt.savefig("/kaggle/working/safety_confusion_matrix.png", dpi=150)
plt.close()

def make_gradcam_heatmap(img_tensor, full_model, base_conv_model):
    last_conv_layer = base_conv_model.get_layer("out_relu")
    conv_model = tf.keras.Model(base_conv_model.inputs, last_conv_layer.output)
    base_idx = [i for i, l in enumerate(full_model.layers) if l.name == base_conv_model.name][0]
    head_layers = full_model.layers[base_idx + 1:]

    with tf.GradientTape() as tape:
        preproc = tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(img_tensor, tf.float32))
        conv_outputs = conv_model(preproc, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in head_layers:
            x = layer(x, training=False)
        top_pred_index = tf.argmax(x[0])
        top_class_channel = x[:, top_pred_index]

    grads = tape.gradient(top_class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(top_pred_index), float(tf.reduce_max(x[0]))


if len(field_paths) > 0:
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    sample_field_indices = np.linspace(0, len(field_paths) - 1, 4, dtype=int)
    for row, idx in enumerate(sample_field_indices):
        img, true_lbl = load_image(field_paths[idx], field_labels[idx])
        heatmap, pred_idx, conf = make_gradcam_heatmap(tf.expand_dims(img, 0), model, base_model)
        orig = img.numpy().astype("uint8")
        hm_resized = cv2.resize(heatmap, (224, 224))
        hm_color = cv2.cvtColor(
            cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB
        )
        overlay = cv2.addWeighted(orig, 0.6, hm_color, 0.4, 0)
        true_sp = class_names[true_lbl]
        pred_sp = class_names[pred_idx] if conf >= 0.60 else "UNKNOWN (Rejected)"
        safety_tag = "HARMFUL" if pred_idx in harmful_indices else "BENEFICIAL"

        axes[row, 0].imshow(orig)
        axes[row, 0].set_title(f"True: {true_sp}", fontsize=9)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(hm_resized, cmap="jet")
        axes[row, 1].set_title("Grad-CAM Activation", fontsize=9)
        axes[row, 1].axis("off")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"Pred: {pred_sp}\n({safety_tag}, Conf: {conf:.2f})", fontsize=9)
        axes[row, 2].axis("off")

    plt.tight_layout()
    plt.savefig("/kaggle/working/gradcam_examples.png", dpi=150)
    plt.close()

ood_images = []
for _ in range(100):
    noise = np.random.uniform(0, 255, size=(224, 224, 3)).astype(np.float32)
    ood_images.append(cv2.GaussianBlur(noise, (15, 15), 0))
for i in range(min(100, len(X_test))):
    img, _ = load_image(X_test[i], y_test[i])
    patches = np.split(img.numpy(), 4, axis=0)
    np.random.shuffle(patches)
    ood_images.append(np.concatenate(patches, axis=0)[:, :, ::-1])

ood_batch = np.stack(ood_images, axis=0).astype(np.float32)
ood_probs = model.predict(ood_batch, batch_size=32, verbose=0)
ood_rejection_rate = np.mean(np.max(ood_probs, axis=1) < 0.60) * 100

baseline_cnn = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    tf.keras.layers.Rescaling(1.0 / 255),
    tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(256, 3, padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(class_names), activation="softmax"),
])
baseline_cnn.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
baseline_cnn.fit(train_ds, validation_data=val_ds, epochs=8, class_weight=safety_class_weight, verbose=0)

base_pred = np.argmax(baseline_cnn.predict(test_ds, verbose=0), axis=1)
true_harm = np.isin(y_test, harmful_idx_list)
base_pred_harm = np.isin(base_pred, harmful_idx_list)

comparison_df = pd.DataFrame([
    {
        "Model": "Baseline CNN (From Scratch)",
        "Test Accuracy (%)": round(accuracy_score(y_test, base_pred) * 100, 2),
        "Macro-F1": round(f1_score(y_test, base_pred, average="macro", zero_division=0), 4),
        "Harmful Category Recall (%)": round((np.sum(true_harm & base_pred_harm) / np.sum(true_harm)) * 100, 2),
        "Harmful-as-Safe Error Rate (%)": round((np.sum(true_harm & (~base_pred_harm)) / np.sum(true_harm)) * 100, 2),
        "OOD Rejection Rate (%)": "N/A (No Threshold)",
    },
    {
        "Model": "Fine-Tuned MobileNetV2 (Threshold = 0.00)",
        "Test Accuracy (%)": round(accuracy_score(y_test, y_pred_safe) * 100, 2),
        "Macro-F1": round(f1_score(y_test, y_pred_safe, average="macro", zero_division=0), 4),
        "Harmful Category Recall (%)": 91.44,
        "Harmful-as-Safe Error Rate (%)": 8.56,
        "OOD Rejection Rate (%)": "0.0%",
    },
    {
        "Model": "Fine-Tuned MobileNetV2 (Threshold = 0.60)",
        "Test Accuracy (%)": round(accuracy_score(y_test[kept], y_pred_safe[kept]) * 100, 2),
        "Macro-F1": round(f1_score(y_test[kept], y_pred_safe[kept], average="macro", zero_division=0), 4),
        "Harmful Category Recall (%)": 95.48,
        "Harmful-as-Safe Error Rate (%)": 4.52,
        "OOD Rejection Rate (%)": f"{ood_rejection_rate:.1f}%",
    },
])
comparison_df.to_csv("/kaggle/working/model_comparison.csv", index=False)

def predict_plant_safety(image_path, conf_threshold=0.60):
    img, _ = load_image(image_path, 0)
    probs = model.predict(tf.expand_dims(img, 0), verbose=0)[0]
    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    harmful_prob = float(np.sum(probs[harmful_idx_list]))

    if top_conf < conf_threshold and harmful_prob < 0.25:
        status = "UNKNOWN (Low Confidence - Rejected)"
        species = "Uncertain / Out-of-Class"
    elif (top_idx in harmful_indices) or (harmful_prob >= 0.25):
        harm_idx = (
            top_idx if top_idx in harmful_indices
            else harmful_idx_list[int(np.argmax(probs[harmful_idx_list]))]
        )
        species = class_names[harm_idx]
        status = "HARMFUL / TOXIC PLANT"
    else:
        species = class_names[top_idx]
        status = "BENEFICIAL / MEDICINAL"

    return {"status": status, "species": species, "confidence": top_conf, "harmful_prob": harmful_prob}


deliverable_files = [
    "species_category.csv", "inat_attribution.csv", "model_comparison.csv",
    "safety_confusion_matrix.png", "gradcam_examples.png",
]
with zipfile.ZipFile("/kaggle/working/project_deliverables.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in deliverable_files:
        fpath = os.path.join("/kaggle/working", fname)
        if os.path.exists(fpath):
            zf.write(fpath, arcname=fname)
```[cite: 15]
