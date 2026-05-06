import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image_dataset_from_directory
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.metrics import matthews_corrcoef, cohen_kappa_score
import seaborn as sns
import cv2
import os
from pathlib import Path
from scipy import ndimage
from lime import lime_image
from skimage.segmentation import mark_boundaries, felzenszwalb
import warnings

warnings.filterwarnings('ignore')

output_dir = "XAI_Results"
os.makedirs(output_dir, exist_ok=True)
print(f"Output directory created: {output_dir}/")

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 50
NUM_CLASSES = 5

train_dir = r'F:\Eye Disease\Eye_Disease_DataSet\Train'
val_dir = r'F:\Eye Disease\Eye_Disease_DataSet\Val'

print("Loading training data...")
train_ds = image_dataset_from_directory(
    train_dir,
    image_size=(224, 224),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

print("Loading validation data...")
val_ds = image_dataset_from_directory(
    val_dir,
    image_size=(224, 224),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_ds.class_names
print(f"Classes: {class_names}")


def preprocess(x, y):
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    return x, y


train_ds = train_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess).prefetch(tf.data.AUTOTUNE)

print("\n" + "=" * 50)
print("Building Hybrid CNN-Transformer Model...")
print("=" * 50)

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False


def transformer_block(x, num_heads=8, key_dim=32, ff_dim=512):
    x_norm = layers.LayerNormalization(epsilon=1e-6)(x)
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim
    )(x_norm, x_norm)
    x_attn = layers.Add()([x, attn_output])
    x_norm2 = layers.LayerNormalization(epsilon=1e-6)(x_attn)
    ff_output = layers.Dense(ff_dim, activation="gelu")(x_norm2)
    ff_output = layers.Dropout(0.1)(ff_output)
    ff_output = layers.Dense(x.shape[-1])(ff_output)
    x_out = layers.Add()([x_attn, ff_output])
    return x_out


class ReshapeLayer(layers.Layer):
    def __init__(self, **kwargs):
        super(ReshapeLayer, self).__init__(**kwargs)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        height = tf.shape(x)[1]
        width = tf.shape(x)[2]
        channels = tf.shape(x)[3]
        return tf.reshape(x, (batch_size, height * width, channels))

    def compute_output_shape(self, input_shape):
        batch_size, height, width, channels = input_shape
        return (batch_size, height * width, channels)


inputs = layers.Input(shape=(224, 224, 3), name="input_images")
cnn_features = base_model(inputs)
x = ReshapeLayer(name="reshape_for_transformer")(cnn_features)
x = layers.Dense(256, activation="relu", name="feature_projection")(x)

for i in range(4):
    x = transformer_block(x, num_heads=8, key_dim=32, ff_dim=512)

x = layers.GlobalAveragePooling1D(name="global_pool")(x)
x = layers.Dense(128, activation="relu", name="classifier_dense")(x)
x = layers.Dropout(0.3, name="classifier_dropout")(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

model = models.Model(inputs=inputs, outputs=outputs, name="HybridCNNTransformer")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

print("\n" + "=" * 50)
print("Training Model...")
print("=" * 50)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

print("\n" + "=" * 50)
print("Generating Visualizations...")
print("=" * 50)

train_predictions = []
train_true_labels = []
train_predictions_proba = []

print("Computing predictions on training set...")
for images, labels in train_ds:
    preds = model.predict(images, verbose=0)
    train_predictions.extend(np.argmax(preds, axis=1))
    train_predictions_proba.extend(preds)
    train_true_labels.extend(np.argmax(labels, axis=1))

train_predictions = np.array(train_predictions)
train_predictions_proba = np.array(train_predictions_proba)
train_true_labels = np.array(train_true_labels)


print("\n1. Generating Confusion Matrix...")
cm_matrix = confusion_matrix(train_true_labels, train_predictions)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, ax=ax, annot_kws={'size': 11})
ax.set_title("Confusion Matrix - Training Set", fontsize=14, fontweight='bold', pad=20)
ax.set_ylabel("True Label", fontsize=12, fontweight='bold')
ax.set_xlabel("Predicted Label", fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{output_dir}/01_confusion_matrix.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/01_confusion_matrix.png")
plt.close()


print("\n2. Generating Training/Validation Curves...")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2.5, marker='o', markersize=6, color='#1f77b4')
axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2.5, marker='s', markersize=6, color='#ff7f0e')
axes[0].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold', pad=15)
axes[0].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Loss', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=11, loc='upper right')
axes[0].grid(True, alpha=0.3, linestyle='--')

axes[1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2.5, marker='o', markersize=6, color='#2ca02c')
axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2.5, marker='s', markersize=6, color='#d62728')
axes[1].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold', pad=15)
axes[1].set_xlabel('Epoch', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=11, loc='lower right')
axes[1].grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/02_training_validation_curves.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/02_training_validation_curves.png")
plt.close()


print("\n3. Generating ROC Curves...")

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.Set1(np.linspace(0, 1, NUM_CLASSES))

for i, color in enumerate(colors):
    y_true_binary = (train_true_labels == i).astype(int)
    y_pred_binary = train_predictions_proba[:, i]
    fpr, tpr, _ = roc_curve(y_true_binary, y_pred_binary)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc:.3f})', linewidth=2.5, color=color)

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curves - One-vs-Rest Classification (Training Set)', fontsize=14, fontweight='bold', pad=15)
ax.legend(fontsize=10, loc='lower right')
ax.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/03_roc_curves.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/03_roc_curves.png")
plt.close()


print("\n4. Generating Classification Report...")

report = classification_report(train_true_labels, train_predictions,
                               target_names=class_names, output_dict=True)

metrics = ['precision', 'recall', 'f1-score']
class_metrics = {}

for metric in metrics:
    class_metrics[metric] = [report[class_name][metric] for class_name in class_names]

fig, ax = plt.subplots(figsize=(10, 6))
data_matrix = np.array([class_metrics[m] for m in metrics])
sns.heatmap(data_matrix, annot=True, fmt='.3f', cmap='RdYlGn', cbar_kws={'label': 'Score'},
            xticklabels=class_names, yticklabels=metrics, ax=ax,
            annot_kws={'size': 11}, vmin=0, vmax=1)
ax.set_title('Classification Report - Detailed Metrics (Training Set)', fontsize=14, fontweight='bold', pad=15)
ax.set_ylabel('Metrics', fontsize=12, fontweight='bold')
ax.set_xlabel('Classes', fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{output_dir}/04_classification_report.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/04_classification_report.png")
plt.close()

print("\nClassification Report (Text):")
print(classification_report(train_true_labels, train_predictions, target_names=class_names))


print("\n5. Generating Specificity, MCC & Kappa...")

specificity_per_class = []
for i in range(NUM_CLASSES):
    tn = np.delete(np.delete(cm_matrix, i, axis=0), i, axis=1).sum()
    fp = np.delete(cm_matrix, i, axis=0)[:, i].sum()
    specificity_per_class.append(tn / (tn + fp + 1e-10))

mcc = matthews_corrcoef(train_true_labels, train_predictions)
kappa = cohen_kappa_score(train_true_labels, train_predictions)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bars = axes[0].bar(class_names, specificity_per_class,
                   color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
axes[0].set_title('Specificity Per Class (Training Set)', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Specificity', fontsize=12, fontweight='bold')
axes[0].set_ylim([0, 1.05])
axes[0].grid(True, alpha=0.3, linestyle='--')
plt.setp(axes[0].get_xticklabels(), rotation=30, ha='right')
for bar, val in zip(bars, specificity_per_class):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                 f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')

axes[1].bar(['MCC', "Cohen's Kappa"], [mcc, kappa], color=['#17becf', '#bcbd22'], width=0.4)
axes[1].set_title("MCC & Cohen's Kappa (Training Set)", fontsize=13, fontweight='bold')
axes[1].set_ylabel('Score', fontsize=12, fontweight='bold')
axes[1].set_ylim([0, 1.05])
axes[1].grid(True, alpha=0.3, linestyle='--')
for i, val in enumerate([mcc, kappa]):
    axes[1].text(i, val + 0.01, f'{val:.4f}', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/05_specificity_mcc_kappa.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {output_dir}/05_specificity_mcc_kappa.png")
plt.close()

print(f"\n   MCC:           {mcc:.4f}")
print(f"   Cohen's Kappa: {kappa:.4f}")
for i, cls in enumerate(class_names):
    print(f"   Specificity ({cls}): {specificity_per_class[i]:.4f}")


def get_last_conv_layer_name(base_model):
    conv_layers = [layer.name for layer in base_model.layers
                   if 'conv' in layer.name.lower()]
    if conv_layers:
        return conv_layers[-1]
    else:
        return 'out_relu'


last_conv_layer_name = get_last_conv_layer_name(base_model)


def generate_activation_map(img_array, model, base_model, class_idx):
    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    activation_model = models.Model(
        inputs=base_model.input,
        outputs=last_conv_layer.output
    )

    activations = activation_model.predict(img_array, verbose=0)
    predictions = model.predict(img_array, verbose=0)
    confidence = predictions[0, class_idx]

    heatmap = tf.reduce_mean(activations, axis=-1)[0]
    heatmap = heatmap * confidence
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)

    return heatmap.numpy()


def generate_gradcam_plus_plus(img_array, model, base_model, class_idx):
    last_conv_layer = base_model.get_layer(last_conv_layer_name)

    conv_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=last_conv_layer.output
    )

    img_tensor = tf.cast(img_array, tf.float32)
    conv_outputs = conv_model(img_tensor, training=False)

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        preds = model(img_tensor, training=False)
        loss = preds[:, class_idx]

    img_grads = tape.gradient(loss, img_tensor)

    h = tf.shape(conv_outputs)[1]
    w = tf.shape(conv_outputs)[2]

    img_grads_resized = tf.image.resize(img_grads, [h, w])[0]
    img_grads_mono    = tf.reduce_mean(img_grads_resized, axis=-1)

    conv_out = conv_outputs[0]
    channel_weights = tf.reduce_mean(
        conv_out * img_grads_mono[..., tf.newaxis], axis=(0, 1)
    )

    heatmap = tf.reduce_sum(conv_out * channel_weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-10

    return heatmap.numpy()


def generate_lime_explanation(img_path, img_array_original, model, class_idx, class_names):
    img_original = cv2.imread(img_path)
    img_original = cv2.resize(img_original, (224, 224))
    img_rgb = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)

    def predict_fn(images):
        processed_images = []
        for img in images:
            img_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img.copy())
            processed_images.append(img_preprocessed)
        processed_images = np.array(processed_images)
        predictions = model.predict(processed_images, verbose=0)
        return predictions

    explainer = lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        img_rgb,
        predict_fn,
        top_labels=3,
        hide_color=0,
        num_samples=1000
    )

    image_lime, mask = explanation.get_image_and_mask(
        class_idx,
        positive_only=True,
        num_features=10,
        hide_rest=False
    )

    return image_lime, mask, img_rgb


def create_xai_comparison(img_path, model, base_model, class_names, output_name):
    print(f"\n   Creating XAI comparison: {output_name}")

    img_pil = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img_original = cv2.imread(img_path)
    img_original = cv2.resize(img_original, (224, 224))

    img_array = np.array(img_pil, dtype=np.float32)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    img_array_preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_array_expanded.copy())

    predictions = model.predict(img_array_preprocessed, verbose=0)
    pred_class_idx = np.argmax(predictions[0])
    pred_class = class_names[pred_class_idx]
    confidence = predictions[0][pred_class_idx]

    print(f"      Generating Activation Map...")
    activation_heatmap = generate_activation_map(img_array_preprocessed, model, base_model, pred_class_idx)
    activation_heatmap = cv2.resize(activation_heatmap, (224, 224))

    print(f"      Generating Grad-CAM++...")
    gradcam_pp_heatmap = generate_gradcam_plus_plus(
        img_array_preprocessed, model, base_model, pred_class_idx
    )
    gradcam_pp_heatmap = cv2.resize(gradcam_pp_heatmap, (224, 224))

    print(f"      Generating LIME Explanation...")
    lime_image_viz, lime_mask, img_rgb = generate_lime_explanation(
        img_path, img_array_preprocessed, model, pred_class_idx, class_names
    )

    print(f"      Computing Saliency Map...")
    img_tensor = tf.convert_to_tensor(img_array_preprocessed, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        predictions_tape = model(img_tensor, training=False)
        target_class_pred = predictions_tape[0, pred_class_idx]

    grads = tape.gradient(target_class_pred, img_tensor)
    saliency_map = tf.reduce_max(tf.abs(grads), axis=-1)[0].numpy()
    saliency_map = cv2.resize(saliency_map, (224, 224))
    saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-10)

    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 5, hspace=0.35, wspace=0.3, top=0.93, bottom=0.05)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    ax1.set_title('Original Fundus Image', fontsize=12, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(activation_heatmap, cmap='hot')
    ax2.set_title('Activation Heatmap', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(gs[0, 2])
    activation_colored = cv2.applyColorMap(np.uint8(255 * activation_heatmap), cv2.COLORMAP_HOT)
    activation_overlay = cv2.addWeighted(img_original, 0.6, activation_colored, 0.4, 0)
    ax3.imshow(cv2.cvtColor(activation_overlay, cv2.COLOR_BGR2RGB))
    ax3.set_title('Activation Overlay', fontsize=12, fontweight='bold')
    ax3.axis('off')

    ax_grad = fig.add_subplot(gs[0, 3])
    im_grad = ax_grad.imshow(gradcam_pp_heatmap, cmap='jet')
    ax_grad.set_title('Grad-CAM++ Heatmap', fontsize=12, fontweight='bold')
    ax_grad.axis('off')
    plt.colorbar(im_grad, ax=ax_grad, fraction=0.046, pad=0.04)

    ax4 = fig.add_subplot(gs[1, 3])
    im4 = ax4.imshow(saliency_map, cmap='inferno')
    ax4.set_title('Saliency Map', fontsize=12, fontweight='bold')
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    ax5 = fig.add_subplot(gs[1, 0])
    ax5.imshow(lime_image_viz)
    ax5.set_title('LIME Explanation', fontsize=12, fontweight='bold')
    ax5.axis('off')

    ax6 = fig.add_subplot(gs[1, 1])
    im6 = ax6.imshow(lime_mask, cmap='RdYlGn')
    ax6.set_title('LIME Positive Regions', fontsize=12, fontweight='bold')
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

    ax7 = fig.add_subplot(gs[1, 2])
    segments = felzenszwalb(img_rgb, scale=100, sigma=0.5, min_size=50)
    ax7.imshow(mark_boundaries(img_rgb.astype(np.float32) / 255, segments))
    ax7.set_title('LIME Segmentation', fontsize=12, fontweight='bold')
    ax7.axis('off')

    ax8 = fig.add_subplot(gs[1, 4])
    saliency_colored = cv2.applyColorMap(np.uint8(255 * saliency_map), cv2.COLORMAP_INFERNO)
    saliency_overlay = cv2.addWeighted(img_original, 0.6, saliency_colored, 0.4, 0)
    ax8.imshow(cv2.cvtColor(saliency_overlay, cv2.COLOR_BGR2RGB))
    ax8.set_title('Saliency Overlay', fontsize=12, fontweight='bold')
    ax8.axis('off')

    ax_grad_overlay = fig.add_subplot(gs[2, 2])
    gradcam_color = cv2.applyColorMap(np.uint8(255 * gradcam_pp_heatmap), cv2.COLORMAP_JET)
    gradcam_overlay = cv2.addWeighted(img_original, 0.6, gradcam_color, 0.4, 0)
    ax_grad_overlay.imshow(cv2.cvtColor(gradcam_overlay, cv2.COLOR_BGR2RGB))
    ax_grad_overlay.set_title('Grad-CAM++ Overlay', fontsize=12, fontweight='bold')
    ax_grad_overlay.axis('off')

    ax9 = fig.add_subplot(gs[2, 0:2])
    sorted_idx = np.argsort(predictions[0])[::-1]
    top_5_classes = [class_names[i] for i in sorted_idx[:5]]
    top_5_probs = predictions[0][sorted_idx[:5]]

    bars = ax9.barh(top_5_classes, top_5_probs,
                    color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(top_5_classes)])
    ax9.set_xlabel('Probability', fontsize=11, fontweight='bold')
    ax9.set_title('Top 5 Predictions', fontsize=12, fontweight='bold')
    ax9.set_xlim([0, 1])
    ax9.invert_yaxis()

    for i, (bar, prob) in enumerate(zip(bars, top_5_probs)):
        ax9.text(prob + 0.02, i, f'{prob * 100:.2f}%', va='center', fontsize=10, fontweight='bold')

    ax10 = fig.add_subplot(gs[2, 3])
    colors_pie = plt.cm.Set3(np.linspace(0, 1, NUM_CLASSES))
    wedges, texts, autotexts = ax10.pie(predictions[0], autopct='%1.1f%%',
                                        colors=colors_pie, startangle=90)
    ax10.set_title('Class Distribution', fontsize=12, fontweight='bold')

    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontsize(9)
        autotext.set_fontweight('bold')

    ax11 = fig.add_subplot(gs[2, 4])
    ax11.axis('off')

    info_text = f"""
    Prediction: {pred_class}
    Confidence: {confidence * 100:.2f}%

    XAI Methods Used:
    ✓ Grad-CAM++
    ✓ Activation Maps
    ✓ LIME
    ✓ Saliency Maps
    """

    ax11.text(0.05, 0.5, info_text, fontsize=10, verticalalignment='center',
              fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue',
                                                alpha=0.8, edgecolor='navy', linewidth=2))

    fig.suptitle(f'XAI Analysis: {pred_class} ({confidence * 100:.1f}%)',
                 fontsize=16, fontweight='bold', y=0.98)

    plt.savefig(f'{output_dir}/{output_name}.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_dir}/{output_name}.png")
    plt.close()

    return pred_class, confidence, activation_heatmap


def create_roi_visualization(img_path, heatmap, output_name):
    print(f"   Creating ROI visualization: {output_name}")

    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))

    binary_map = (heatmap > 0.5).astype(np.uint8)
    labeled_array, num_features = ndimage.label(binary_map)

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3, top=0.92, bottom=0.08)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax1.set_title('Original Fundus Image', fontsize=12, fontweight='bold')
    ax1.axis('off')

    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(heatmap, cmap='hot')
    ax2.set_title('Activation Heatmap', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(binary_map, cmap='gray')
    ax3.set_title(f'Binary Mask ({num_features} regions)', fontsize=12, fontweight='bold')
    ax3.axis('off')

    img_roi = img.copy()
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]

    roi_info = []
    for i in range(1, min(num_features + 1, 7)):
        region_mask = (labeled_array == i)
        coords = np.where(region_mask)
        if len(coords[0]) > 0:
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            color = colors[(i - 1) % len(colors)]
            cv2.rectangle(img_roi, (x_min, y_min), (x_max, y_max), color, 2)
            cv2.putText(img_roi, f"R{i}", (x_min + 5, y_min + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            importance = heatmap[y_min:y_max, x_min:x_max].mean()
            area = (x_max - x_min) * (y_max - y_min)
            roi_info.append({
                'region': i,
                'importance': importance,
                'area': area
            })

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(cv2.cvtColor(img_roi, cv2.COLOR_BGR2RGB))
    ax4.set_title('ROI Detection (Bounding Boxes)', fontsize=12, fontweight='bold')
    ax4.axis('off')

    ax5 = fig.add_subplot(gs[1, 1])
    im5 = ax5.imshow(labeled_array, cmap='nipy_spectral')
    ax5.set_title('Labeled Regions', fontsize=12, fontweight='bold')
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')

    roi_text = f"REGIONS OF INTEREST\n{'─' * 25}\n"
    for idx, roi in enumerate(sorted(roi_info, key=lambda x: x['importance'], reverse=True)[:5], 1):
        roi_text += f"\n{idx}. Region {roi['region']}:\n"
        roi_text += f"   Importance: {roi['importance']:.4f}\n"
        roi_text += f"   Area: {roi['area']} px²\n"

    ax6.text(0.05, 0.5, roi_text, fontsize=9.5, verticalalignment='center',
             fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow',
                                               alpha=0.8, edgecolor='orange', linewidth=2))

    fig.suptitle('Region of Interest (ROI) Analysis', fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(f'{output_dir}/{output_name}.png', dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: {output_dir}/{output_name}.png")
    plt.close()


print("\n" + "=" * 80)
print("GENERATING XAI VISUALIZATIONS")
print("=" * 80)

sample_path = r"F:\Eye Disease\images.jpg"

if os.path.exists(sample_path):
    print(f"\nProcessing: {os.path.basename(sample_path)}")

    try:
        pred_class, confidence, activation_heatmap = create_xai_comparison(
            sample_path, model, base_model, class_names,
            "06_XAI_Comprehensive_Comparison"
        )

        create_roi_visualization(sample_path, activation_heatmap, "07_ROI_Analysis")

        print(f"\n✓ All XAI visualizations generated successfully!")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"Image not found at: {sample_path}")


print("\n" + "=" * 80)
print("SAVING MODEL")
print("=" * 80)

model.save(f'{output_dir}/hybrid_cnn_transformer_model.keras')
print(f"✓ Model saved: {output_dir}/hybrid_cnn_transformer_model.keras")

model.save(f'{output_dir}/hybrid_cnn_transformer_model.h5')
print(f"✓ Model saved: {output_dir}/hybrid_cnn_transformer_model.h5")

with open(f'{output_dir}/classification_report.txt', 'w') as f:
    f.write(classification_report(train_true_labels, train_predictions, target_names=class_names))
print(f"✓ Classification report saved: {output_dir}/classification_report.txt")

print("\n" + "=" * 80)
print(f"ALL RESULTS SAVED IN: {output_dir}/")
print("=" * 80)

print("\nGenerated Files:")
for i, file in enumerate(sorted(os.listdir(output_dir)), 1):
    file_path = os.path.join(output_dir, file)
    file_size = os.path.getsize(file_path) / (1024 * 1024)
    print(f"  {i}. {file:<50s} ({file_size:>6.2f} MB)")

print("\n✓ ANALYSIS COMPLETE!\n")