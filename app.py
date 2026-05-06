import os
import io
import base64
import uuid
import threading
import numpy as np
import tensorflow as tf
import cv2
from flask import Flask, request, jsonify, render_template
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

app = Flask(__name__)

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "hybrid_cnn_transformer_model.h5")
IMG_SIZE     = 224
CLASS_LABELS = [
    "diabetic_retinopathy",
    "glaucoma",
    "healthy",
    "pterygium",
    "retinal_detachment",
]

DISEASE_INFO = {
    "diabetic_retinopathy": {
        "display": "Diabetic Retinopathy",
        "severity": "High Risk",
        "color": "#e74c3c",
        "icon": "fa-eye-slash",
        "description": (
            "Diabetic retinopathy is a diabetes complication that affects the eyes, "
            "caused by damage to the blood vessels of the retina. It can lead to "
            "blindness if left untreated."
        ),
        "recommendation": (
            "Consult an ophthalmologist immediately. Regular blood sugar control, "
            "laser therapy, or anti-VEGF injections may be required."
        ),
    },
    "glaucoma": {
        "display": "Glaucoma",
        "severity": "High Risk",
        "color": "#e67e22",
        "icon": "fa-exclamation-circle",
        "description": (
            "Glaucoma is a group of eye conditions that damage the optic nerve, "
            "often due to elevated intraocular pressure. It is a leading cause "
            "of irreversible blindness worldwide."
        ),
        "recommendation": (
            "Immediate ophthalmology referral is advised. Treatment options include "
            "eye drops, laser therapy, or surgery to reduce eye pressure."
        ),
    },
    "healthy": {
        "display": "Healthy Eye",
        "severity": "Normal",
        "color": "#27ae60",
        "icon": "fa-check-circle",
        "description": (
            "No signs of eye disease were detected. The retinal structures "
            "appear normal and healthy."
        ),
        "recommendation": (
            "Continue regular eye check-ups every 1–2 years. Maintain a healthy "
            "lifestyle and protect eyes from UV exposure."
        ),
    },
    "pterygium": {
        "display": "Pterygium",
        "severity": "Moderate Risk",
        "color": "#f39c12",
        "icon": "fa-eye",
        "description": (
            "Pterygium is a non-cancerous growth of the conjunctiva that can extend "
            "onto the cornea, potentially affecting vision if it grows large enough."
        ),
        "recommendation": (
            "See an ophthalmologist for monitoring. Artificial tears may relieve "
            "symptoms. Surgical removal is recommended if vision is affected."
        ),
    },
    "retinal_detachment": {
        "display": "Retinal Detachment",
        "severity": "Critical",
        "color": "#c0392b",
        "icon": "fa-ambulance",
        "description": (
            "Retinal detachment is a medical emergency where the retina separates "
            "from the underlying tissue. Without prompt treatment, permanent vision "
            "loss can occur."
        ),
        "recommendation": (
            "URGENT: Seek emergency ophthalmological care immediately. "
            "Surgical reattachment (vitrectomy, scleral buckle, or pneumatic "
            "retinopexy) is required urgently."
        ),
    },
}

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
ANALYSIS_JOBS = {}


class ReshapeLayer(layers.Layer):
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        channels = tf.shape(inputs)[3]
        return tf.reshape(inputs, (batch_size, height * width, channels))

    def compute_output_shape(self, input_shape):
        batch_size, height, width, channels = input_shape
        return (batch_size, height * width, channels)


def get_base_model(root_model):
    for layer in root_model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer
    raise ValueError("Could not locate the MobileNetV2 backbone in the loaded model.")


def get_last_conv_layer_name(backbone_model):
    conv_layers = [layer.name for layer in backbone_model.layers if "conv" in layer.name.lower()]
    if conv_layers:
        return conv_layers[-1]
    return "out_relu"


def decode_uploaded_image(img_bytes: bytes) -> np.ndarray:
    img_buffer = np.frombuffer(img_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(img_buffer, cv2.IMREAD_COLOR)
    if decoded is not None:
        decoded = cv2.resize(decoded, (IMG_SIZE, IMG_SIZE))
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.array(pil_img, dtype=np.uint8)


def encode_image(image_array: np.ndarray) -> str:
    image_obj = Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image_obj.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def preprocess_rgb(original_rgb: np.ndarray) -> np.ndarray:
    return preprocess_input(np.expand_dims(original_rgb.astype(np.float32), axis=0))


def colorize_heatmap(heatmap: np.ndarray, colormap: int) -> np.ndarray:
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def create_overlay(original_rgb: np.ndarray, heatmap: np.ndarray, colormap: int) -> np.ndarray:
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), colormap)
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(original_bgr, 0.6, colored, 0.4, 0)
    return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)


def generate_activation_map(input_tensor: np.ndarray, class_index: int) -> np.ndarray:
    activation_model = tf.keras.Model(inputs=base_model.input, outputs=last_conv_layer.output)

    activations = activation_model.predict(input_tensor, verbose=0)
    predictions = model.predict(input_tensor, verbose=0)
    confidence = predictions[0, class_index]

    heatmap = tf.reduce_mean(activations, axis=-1)[0].numpy()
    heatmap = heatmap * float(confidence)
    # BatchNorm outputs are centered at 0, so ReLU would zero everything out.
    # Use min-max normalization to preserve the full activation signal.
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))


def generate_gradcam_plus_plus(input_tensor: np.ndarray, class_index: int) -> np.ndarray:
    conv_model = tf.keras.Model(inputs=base_model.input, outputs=last_conv_layer.output)

    img_tensor = tf.cast(input_tensor, tf.float32)
    conv_outputs = conv_model(img_tensor, training=False)

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        preds = model(img_tensor, training=False)
        loss = preds[:, class_index]

    img_grads = tape.gradient(loss, img_tensor)

    height = tf.shape(conv_outputs)[1]
    width = tf.shape(conv_outputs)[2]

    img_grads_resized = tf.image.resize(img_grads, [height, width])[0]
    img_grads_mono = tf.reduce_mean(img_grads_resized, axis=-1)

    conv_outputs = conv_outputs[0]
    channel_weights = tf.reduce_mean(
        conv_outputs * img_grads_mono[..., tf.newaxis], axis=(0, 1)
    )

    heatmap = tf.reduce_sum(conv_outputs * channel_weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
    return cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))


def generate_lime_explanation(original_rgb: np.ndarray, class_index: int):
    from lime import lime_image
    from skimage.segmentation import felzenszwalb, mark_boundaries

    explainer = lime_image.LimeImageExplainer()

    def predict_fn(images):
        processed_images = []
        for img in images:
            img_preprocessed = preprocess_input(img.copy().astype(np.float32))
            processed_images.append(img_preprocessed)
        processed_images = np.array(processed_images)
        return model.predict(processed_images, verbose=0)

    explanation = explainer.explain_instance(
        original_rgb,
        predict_fn,
        top_labels=3,
        hide_color=0,
        num_samples=1000,
    )

    image_lime, mask = explanation.get_image_and_mask(
        class_index,
        positive_only=True,
        num_features=10,
        hide_rest=False,
    )

    segments = felzenszwalb(original_rgb, scale=100, sigma=0.5, min_size=50)
    segmentation_image = mark_boundaries(original_rgb.astype(np.float32) / 255.0, segments)
    positive_regions = colorize_heatmap(mask.astype(np.float32), cv2.COLORMAP_SUMMER)

    return (
        encode_image(np.uint8(np.clip(image_lime, 0, 255))),
        encode_image(positive_regions),
        encode_image(segmentation_image * 255.0),
    )


def generate_saliency_map(input_tensor: np.ndarray, class_index: int) -> np.ndarray:
    img_tensor = tf.convert_to_tensor(input_tensor, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        predictions_tape = model(img_tensor, training=False)
        target_class_pred = predictions_tape[0, class_index]

    grads = tape.gradient(target_class_pred, img_tensor)
    saliency_map = tf.reduce_max(tf.abs(grads), axis=-1)[0].numpy()
    saliency_map = cv2.resize(saliency_map, (IMG_SIZE, IMG_SIZE))
    # Normalize by absolute max to avoid epsilon domination when variance is near-zero
    saliency_map = saliency_map / (saliency_map.max() + 1e-8)
    # Gamma boost (< 1) to enhance weak gradient signals (transformers diffuse gradients)
    saliency_map = np.power(saliency_map, 0.4)
    return saliency_map


def build_analysis_result(original_rgb: np.ndarray, input_tensor: np.ndarray):
    preds = model.predict(input_tensor, verbose=0)[0]

    top_idx = int(np.argmax(preds))
    top_label = CLASS_LABELS[top_idx]
    top_conf = float(preds[top_idx])
    info = DISEASE_INFO[top_label]
    all_probs = {CLASS_LABELS[i]: float(round(preds[i] * 100, 2)) for i in range(len(CLASS_LABELS))}

    activation_heatmap = generate_activation_map(input_tensor, top_idx)
    gradcam_heatmap = generate_gradcam_plus_plus(input_tensor, top_idx)
    saliency_map = generate_saliency_map(input_tensor, top_idx)

    activation_overlay = create_overlay(original_rgb, activation_heatmap, cv2.COLORMAP_HOT)
    gradcam_overlay = create_overlay(original_rgb, gradcam_heatmap, cv2.COLORMAP_JET)
    saliency_overlay = create_overlay(original_rgb, saliency_map, cv2.COLORMAP_INFERNO)

    lime_image, lime_positive_regions, lime_segmentation = generate_lime_explanation(original_rgb, top_idx)

    return {
        "prediction": top_label,
        "display_name": info["display"],
        "confidence": round(top_conf * 100, 2),
        "severity": info["severity"],
        "color": info["color"],
        "icon": info["icon"],
        "description": info["description"],
        "recommendation": info["recommendation"],
        "all_probabilities": all_probs,
        "activation_heatmap": f"data:image/png;base64,{encode_image(colorize_heatmap(activation_heatmap, cv2.COLORMAP_HOT))}",
        "activation_overlay": f"data:image/png;base64,{encode_image(activation_overlay)}",
        "gradcam_heatmap": f"data:image/png;base64,{encode_image(colorize_heatmap(gradcam_heatmap, cv2.COLORMAP_JET))}",
        "gradcam_overlay": f"data:image/png;base64,{encode_image(gradcam_overlay)}",
        "lime_image": f"data:image/png;base64,{lime_image}",
        "lime_positive_regions": f"data:image/png;base64,{lime_positive_regions}",
        "lime_segmentation": f"data:image/png;base64,{lime_segmentation}",
        "saliency_map": f"data:image/png;base64,{encode_image(colorize_heatmap(saliency_map, cv2.COLORMAP_INFERNO))}",
        "saliency_overlay": f"data:image/png;base64,{encode_image(saliency_overlay)}",
    }


def run_analysis_job(job_id: str, original_rgb: np.ndarray, input_tensor: np.ndarray):
    try:
        ANALYSIS_JOBS[job_id] = {
            "status": "running",
            "result": None,
            "error": None,
        }
        result = build_analysis_result(original_rgb, input_tensor)
        ANALYSIS_JOBS[job_id] = {
            "status": "completed",
            "result": result,
            "error": None,
        }
    except Exception as exc:
        ANALYSIS_JOBS[job_id] = {
            "status": "error",
            "result": None,
            "error": f"Prediction failed: {str(exc)}",
        }

# ── Load model once at startup ─────────────────────────────────────────────────
print("Loading model …")
model = load_model(MODEL_PATH, custom_objects={"ReshapeLayer": ReshapeLayer}, compile=False)
base_model = get_base_model(model)
last_conv_layer_name = get_last_conv_layer_name(base_model)
last_conv_layer = base_model.get_layer(last_conv_layer_name)
model.predict(preprocess_input(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)), verbose=0)
print("Model ready.")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess(img_bytes: bytes) -> np.ndarray:
    original_rgb = decode_uploaded_image(img_bytes)
    input_tensor = preprocess_rgb(original_rgb)
    return original_rgb, input_tensor


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict/<job_id>", methods=["GET"])
def get_prediction(job_id):
    job = ANALYSIS_JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "Analysis job not found."}), 404

    if job["status"] == "completed":
        return jsonify({"status": "completed", **job["result"]})

    if job["status"] == "error":
        return jsonify({"status": "error", "error": job["error"]}), 500

    return jsonify({"status": job["status"]}), 202


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use PNG, JPG, JPEG, BMP, or WEBP."}), 400

    try:
        img_bytes = file.read()
        original_rgb, input_tensor = preprocess(img_bytes)
        job_id = str(uuid.uuid4())
        ANALYSIS_JOBS[job_id] = {
            "status": "queued",
            "result": None,
            "error": None,
        }

        worker = threading.Thread(
            target=run_analysis_job,
            args=(job_id, original_rgb.copy(), input_tensor.copy()),
            daemon=True,
        )
        worker.start()

        return jsonify({"job_id": job_id, "status": "queued"}), 202

    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
