# Intelligent Recognition Healthcare - Setup Instructions

## Environment: Python 3.10 (rag_legacy)

## Installation Steps

1. **Activate your environment:**
```cmd
conda activate rag_legacy
```

2. **Install dependencies:**
```cmd
pip install numpy==1.23.5
pip install pandas==1.5.3
pip install matplotlib==3.7.1
pip install scikit-learn==1.2.2
pip install tensorflow==2.10.0
pip install h5py==3.8.0
pip install protobuf==3.19.6
pip install seaborn==0.12.2
pip install Django==3.2.19
pip install PyMySQL==1.0.3
```

Or install from requirements.txt:
```cmd
pip install -r requirements.txt
```

3. **Run the server:**
```cmd
python manage.py runserver
```

Or use the batch file:
```cmd
runWebServer.bat
```

4. **Access the application:**
Open browser: http://127.0.0.1:8000/

## Project Structure
- **Activities/** - Django settings
- **ActivitiesApp/** - Main app (views, templates, static files)
- **Dataset/** - KU-HAR dataset for training/testing
- **model/** - Pretrained models (CNN, LSTM, ELM-GRU-AM)
  - cnn_weights.hdf5
  - lstm_weights.hdf5
  - elm_gru_weights.hdf5
  - data.npy, test.npy

## Features
- User Registration & Login (simplified - no MySQL required)
- Load Dataset & View Statistics
- Train Models (Random Forest, LSTM, CNN, ELM-GRU-AM)
- Predict Activities from CSV upload
- View Confusion Matrix & Metrics

## Activity Labels
Stand, Sit, Talk-sit, Talk-stand, Stand-sit, Lay, Lay-stand, Pick, Jump, Push-up, Sit-up, Walk, Walk-backward, Walk-circle, Run, Stair-up, Stair-down, Table-tennis

## Notes
- Pretrained models are already available - no training needed
- Database: SQLite3 (db.sqlite3)
- MySQL code removed for simplicity
