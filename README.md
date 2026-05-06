# IriScan - Eye Disease Detection System

A hybrid CNN-Transformer deep learning application for detecting eye diseases from retinal fundus images.

## Features

- **5-Class Detection**: Diabetic Retinopathy, Glaucoma, Healthy, Pterygium, Retinal Detachment
- **Hybrid Architecture**: Combines MobileNetV2 CNN backbone with Transformer blocks
- **Explainable AI**: Multiple visualization methods including:
  - Activation heatmaps
  - Grad-CAM++
  - LIME explanations
  - Saliency maps
- **Web Interface**: Modern, responsive UI with real-time analysis and visualization
- **Disease Information**: Detailed descriptions and medical recommendations for each condition

## Technology Stack

**Backend**:
- Flask 3.1.3
- TensorFlow 2.10.0
- OpenCV
- LIME for interpretability

**Frontend**:
- HTML5 / CSS3
- Vanilla JavaScript
- Chart.js for visualizations

**Model**:
- MobileNetV2 (CNN backbone)
- Multi-Head Attention Transformer blocks
- 224×224 input resolution

## Installation

### Prerequisites
- Python 3.10+
- Git

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Sagnik-ICE/Eye-Disease-Detection.git
cd Eye-Disease-Detection
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Web Application

Start the Flask server:
```bash
python app.py
```

The application will be available at `http://localhost:5000`

### Training the Model

To train the model from scratch:
```bash
python main.py
```

Ensure your dataset is structured as:
```
Eye_Disease_DataSet/
├── Train/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   ├── healthy/
│   ├── pterygium/
│   └── retinal_detachment/
└── Val/
    ├── diabetic_retinopathy/
    ├── glaucoma/
    ├── healthy/
    ├── pterygium/
    └── retinal_detachment/
```

## Model Architecture

```
Input (224×224×3)
  ↓
MobileNetV2 CNN (frozen)
  ↓
Reshape to sequence (49×1280)
  ↓
Dense projection (49×256)
  ↓
[4× Transformer Blocks]
  - Multi-Head Attention (8 heads)
  - Feed-Forward Network
  - Layer Normalization
  ↓
Global Average Pooling
  ↓
Dense (128 units, ReLU)
  ↓
Dropout (0.3)
  ↓
Softmax Output (5 classes)
```

## XAI Methods

The system provides explainability through:
- **Activation Maps**: Highlights important regions based on learned features
- **Grad-CAM++**: Gradient-weighted class activation mapping
- **LIME**: Local interpretable model-agnostic explanations
- **Saliency Maps**: Gradient-based importance visualization

## Eye Disease Information

### Diabetic Retinopathy
- **Severity**: High Risk
- **Description**: Complications of diabetes affecting retinal blood vessels
- **Treatment**: Blood sugar control, laser therapy, or anti-VEGF injections

### Glaucoma
- **Severity**: High Risk
- **Description**: Optic nerve damage, often due to elevated eye pressure
- **Treatment**: Eye drops, laser therapy, or surgery

### Pterygium
- **Severity**: Moderate Risk
- **Description**: Non-cancerous conjunctival growth
- **Treatment**: Monitoring, artificial tears, or surgery if affecting vision

### Retinal Detachment
- **Severity**: Critical (Medical Emergency)
- **Description**: Retina separation from underlying tissue
- **Treatment**: URGENT - Vitrectomy, scleral buckle, or pneumatic retinopexy

## Project Structure

```
├── app.py                              # Flask web application
├── main.py                             # Model training script
├── hybrid_cnn_transformer_model.h5     # Trained model
├── requirements.txt                    # Python dependencies
├── templates/
│   └── index.html                      # Web interface
└── static/
    ├── css/
    │   └── style.css                   # Styling
    └── js/
        └── app.js                      # Frontend logic
```

## API Endpoints

- `GET /`: Main application page
- `POST /analyze`: Analyze retinal image and return predictions with XAI visualizations

## Requirements

See `requirements.txt` for exact versions. Key dependencies:
- TensorFlow 2.10.0
- Flask 3.1.3
- NumPy 1.26.4
- OpenCV
- Pillow
- scikit-learn
- scikit-image

## License

This project is open source and available for educational and research purposes.

## Author

Sagnik ICE

## Disclaimer

This tool is for educational and research purposes only. It is not intended for clinical use. Always consult with qualified healthcare professionals for medical diagnosis and treatment.
