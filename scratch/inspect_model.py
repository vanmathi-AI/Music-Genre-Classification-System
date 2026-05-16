import tensorflow as tf
import numpy as np

model_path = r"c:\Users\vaant\Downloads\Music\Trained_model.h5"
try:
    model = tf.keras.models.load_model(model_path)
    print(f"Model Type: {type(model)}")
    print(f"Model Built: {model.built}")
    try:
        print(f"Model Input: {model.input}")
    except Exception as e:
        print(f"Error accessing model.input: {e}")
    
    try:
        print(f"Model Output: {model.output}")
    except Exception as e:
        print(f"Error accessing model.output: {e}")
    
    # Try calling it
    model(np.zeros((1, 150, 150, 1), dtype=np.float32))
    print("Called model with zeros.")
    
    try:
        print(f"Model Input after call: {model.input}")
    except Exception as e:
        print(f"Error accessing model.input after call: {e}")
    
    try:
        print(f"Model Output after call: {model.output}")
    except Exception as e:
        print(f"Error accessing model.output after call: {e}")

except Exception as e:
    print(f"Error loading model: {e}")
