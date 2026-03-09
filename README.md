# INTELLIGENT RECOGNITION OF MULTIMODAL HUMAN ACTIVITIES FOR PERSONAL HEALTHCARE

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.10](https://img.shields.io/badge/TensorFlow-2.10-orange.svg)](https://www.tensorflow.org/)
[![Django 3.2](https://img.shields.io/badge/Django-3.2-green.svg)](https://www.djangoproject.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Overview

A deep learning-based web application for recognizing 18 different human activities using sensor data. This project implements **ELM-GRU-AM (Extreme Learning Machine + Gated Recurrent Unit + Attention Mechanism)**, achieving 93% accuracy on the KU-HAR dataset.

### Key Features
- 🧠 **4 ML/DL Models**: Random Forest, LSTM, CNN, ELM-GRU-AM
- 📊 **18 Activity Classes**: Stand, Sit, Walk, Run, Jump, etc.
- 🌐 **Web Interface**: Django-based UI for predictions
- 📈 **Performance Metrics**: Accuracy, Precision, Recall, F-Score, Confusion Matrix
- 🚀 **Pretrained Models**: Ready-to-use weights included

## 🏥 Healthcare Applications

- **Fall Detection** - Emergency response for elderly care
- **Rehabilitation Monitoring** - Track patient recovery progress
- **Fitness Tracking** - Exercise recognition and assessment
- **Smart Homes** - Behavior analysis for security
- **Hospital Automation** - Patient activity monitoring

## 🚀 Quick Start

### Prerequisites
- Python 3.10
- Conda (recommended)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/Jo9gi/INTELLIGENT-RECOGNITION-OF-MULTIMODAL-HUMAN-ACTIVITIES-FOR-PERSONAL-HEALTHCARE.git
cd INTELLIGENT-RECOGNITION-OF-MULTIMODAL-HUMAN-ACTIVITIES-FOR-PERSONAL-HEALTHCARE
```

2. **Create environment:**
```bash
conda create -n healthcare_ai python=3.10
conda activate healthcare_ai
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the server:**
```bash
python manage.py runserver
```

5. **Access the application:**
```
http://127.0.0.1:8000/
```

## 📁 Project Structure

```
├── Activities/              # Django project settings
├── ActivitiesApp/          # Main application
│   ├── views.py           # Business logic
│   ├── urls.py            # URL routing
│   ├── templates/         # HTML pages
│   └── static/            # CSS, images
├── model/                  # Pretrained models
│   ├── cnn_weights.hdf5
│   ├── lstm_weights.hdf5
│   ├── elm_gru_weights.hdf5
│   └── data.npy
├── Dataset/                # KU-HAR dataset
├── attention.py            # Custom attention layer
├── ELM.py                 # Extreme Learning Machine
├── manage.py              # Django management
└── requirements.txt       # Dependencies
```

## 🧠 Model Architecture

### ELM-GRU-AM (Proposed Method)

```
Input (1800 features)
    ↓
ELM Layer (100 features)
    ↓
GRU Layer (16 units)
    ↓
Attention Mechanism
    ↓
GRU Layer (8 units)
    ↓
Dense Layer (32 units)
    ↓
Output (18 classes)
```

## 📊 Performance Results

| Model | Accuracy | Precision | Recall | F-Score |
|-------|----------|-----------|--------|---------|
| Random Forest | 70% | 68% | 69% | 68.5% |
| LSTM | 86% | 84% | 85% | 84.5% |
| CNN | 85% | 83% | 84% | 83.5% |
| **ELM-GRU-AM** | **93%** | **92%** | **91%** | **91.5%** |

## 🎓 Dataset

**KU-HAR (Kyung Hee University - Human Activity Recognition)**
- 20,750 samples
- 1,800 features (accelerometer + gyroscope)
- 18 activity classes
- Time-domain sensor data

### Activity Classes
Stand, Sit, Talk-sit, Talk-stand, Stand-sit, Lay, Lay-stand, Pick, Jump, Push-up, Sit-up, Walk, Walk-backward, Walk-circle, Run, Stair-up, Stair-down, Table-tennis

## 🌐 Web Interface

### Available Pages
- **Home** - Project overview
- **Register/Login** - User authentication
- **Load Dataset** - View dataset statistics
- **Train Model** - Compare all 4 models
- **Predict** - Upload CSV for activity prediction

## 🛠️ Technologies Used

- **Deep Learning**: TensorFlow 2.10, Keras
- **Machine Learning**: Scikit-learn
- **Web Framework**: Django 3.2
- **Data Processing**: NumPy, Pandas
- **Visualization**: Matplotlib, Seaborn

## 📝 Usage Example

```python
# Load pretrained model
from tensorflow.keras.models import load_model
model = load_model('model/elm_gru_weights.hdf5')

# Predict activity
prediction = model.predict(sensor_data)
activity = labels[np.argmax(prediction)]
print(f"Detected Activity: {activity}")
```

## 🔬 Research Paper

**Title:** "ELM-GRU-AM: A Hybrid Deep Learning Approach for Human Activity Recognition in Healthcare"

**Key Contributions:**
- Novel hybrid architecture combining ELM, GRU, and Attention
- 93% accuracy on 18-class activity recognition
- Reduced computational cost via ELM feature reduction
- Web-based deployment for practical healthcare use

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Jo9gi**
- GitHub: [@Jo9gi](https://github.com/Jo9gi)

## 🙏 Acknowledgments

- KU-HAR Dataset from Kyung Hee University
- TensorFlow and Keras teams
- Django community

## 📧 Contact

For questions or collaborations, please open an issue or contact through GitHub.

---

⭐ **Star this repo if you find it helpful!**
