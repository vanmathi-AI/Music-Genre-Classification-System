# 🎵 Music Genre Classification System

## 📌 Overview
This project is a Deep Learning-based Music Genre Classification system that predicts the genre of an audio file using **Mel Spectrograms** and a **Convolutional Neural Network (CNN)**.

It transforms raw audio signals into visual representations and uses a trained model to classify genres with high accuracy.

---

## 🚀 Features
- 🎧 Upload audio file (.wav)
- 📊 Converts audio → Mel Spectrogram (real-time)
- 🤖 Predicts genre using trained CNN model
- 🌐 Interactive web app using Streamlit
- ⚡ Fast and user-friendly interface

---

## 🧠 Tech Stack
- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Streamlit

---

## ⚙️ How It Works
1. Audio file is loaded using Librosa  
2. Converted into Mel Spectrogram  
3. Spectrogram resized to (150 × 150)  
4. Passed into trained CNN model  
5. Model outputs predicted music genre  

---

## 📁 Project Structure

```bash
Music-Genre-Classification-System/
│
├── core/
│   ├── __init__.py
│   ├── audio.py
│   ├── insights.py
│   └── model_engine.py
│
├── scratch/
│   ├── inspect_model.py
│   └── test_functional_conv.py
│
├── ui/
│   ├── __init__.py
│   └── ui_styles.py
│
├── model/
│   ├── genre_model.keras
│   └── Trained_model.h5
│
├── app.py
├── Music.ipynb
├── test_audio.wav
├── kaggle (5).json
├── requirements.txt
└── README.md
```

## 📂 Folder Description

### 📁 core/
Contains the core backend logic of the project.

- `audio.py` → Audio preprocessing and feature extraction
- `insights.py` → Genre analysis and insights
- `model_engine.py` → Model loading and prediction logic

---

### 📁 scratch/
Contains testing and experimental scripts.

- `inspect_model.py` → Model inspection utilities
- `test_functional_conv.py` → Functional testing scripts

---

### 📁 ui/
Contains UI-related styling components.

- `ui_styles.py` → Streamlit UI styling

---

### 📁 model/
Contains trained deep learning models.

- `genre_model.keras` → Main trained CNN model
- `Trained_model.h5` → Saved trained model file

---

### 📄 app.py
Main Streamlit application file.

---

### 📄 Music.ipynb
Notebook used for model training and experimentation.

---

### 📄 test_audio.wav
Sample audio file used for testing predictions.

---

### 📄 kaggle (5).json
Kaggle API configuration file.

---

### 📄 requirements.txt
Contains required Python libraries and dependencies.

---

### 📄 README.md
Project documentation file.

---

# 📊 Model Architecture

The project uses a Convolutional Neural Network (CNN) for music genre classification.

## CNN Workflow
1. Input Mel Spectrogram
2. Convolution Layers
3. Max Pooling Layers
4. Flatten Layer
5. Dense Layers
6. Softmax Output Layer

The CNN learns audio patterns and frequency features from spectrogram images to classify music genres accurately.

---

# 🎼 Supported Genres

The model is trained to classify multiple music genres such as:

- Classical
- Jazz
- Blues
- Rock
- Hip-Hop
- Pop
- Metal
- Disco
- Reggae
- Country

---

# 📦 Installation

## Clone Repository

```bash
git clone https://github.com/your-username/Music-Genre-Classification-System.git
```

---

## Navigate to Project Folder

```bash
cd Music-Genre-Classification-System
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

---

# 📷 Sample Output

The application displays:
- Uploaded audio waveform
- Mel Spectrogram
- Predicted music genre
- Confidence score

---

# 📈 Future Improvements

- Add more music genres
- Improve model accuracy
- Deploy using Streamlit Cloud
- Add real-time microphone input
- Support MP3 format
- Add music recommendation system

---

# 🎓 Learning Outcomes

Through this project, the following concepts were learned:

- Audio Signal Processing
- Deep Learning using CNN
- Mel Spectrogram Generation
- Streamlit Web App Development
- Feature Extraction using Librosa
- Model Training & Prediction

---

# 🌐 Applications

This system can be used in:
- Music Streaming Platforms
- Smart Music Recommendation Systems
- Audio Classification Research
- AI-based Entertainment Applications

---

# ⚠️ Limitations

- Works best with clean audio
- Accuracy depends on dataset quality
- Background noise may affect predictions
- Limited genre support

---

# 📚 Conclusion

The Music Genre Classification System successfully demonstrates how Deep Learning and Audio Processing can be combined to classify music genres automatically.

Using Mel Spectrograms and CNN architecture, the model effectively learns audio patterns and predicts genres with good accuracy.

This project highlights the power of AI in music analysis and intelligent entertainment systems.

---

# 👩‍💻 Author

## Vanmathi T
B.E Computer Science and Engineering  
Aspiring AI & Data Science Engineer

---

# 📜 License

This project is developed for educational and learning purposes.

---