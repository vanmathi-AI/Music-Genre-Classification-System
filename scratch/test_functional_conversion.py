import tensorflow as tf
import numpy as np

model_path = r"c:\Users\vaant\Downloads\Music\Trained_model.h5"
try:
    model = tf.keras.models.load_model(model_path)
    target_shape = (150, 150, 1)
    
    # Try converting to functional
    input_tensor = tf.keras.Input(shape=target_shape)
    x = input_tensor
    for layer in model.layers:
        x = layer(x)
    
    functional_model = tf.keras.Model(inputs=input_tensor, outputs=x)
    print("Sucessfully created functional model!")
    print(f"Functional model input: {functional_model.input}")
    print(f"Functional model output: {functional_model.output}")

except Exception as e:
    print(f"Error: {e}")
