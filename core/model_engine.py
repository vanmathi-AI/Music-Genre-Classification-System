import tensorflow as tf
import numpy as np
import librosa
import cv2

class ModelEngine:
    def __init__(self, model_path, classes):
        self.model = tf.keras.models.load_model(model_path)
        self.classes = classes
        self.target_shape = (150, 150)
        # Warm-up call to initialize internal layer states (fixes AttributeError)
        self.model(np.zeros((1, *self.target_shape, 1), dtype=np.float32))

    def preprocess_chunk(self, mel_spec):
        """Converts raw mel spec to model-ready tensor."""
        # Standard Resize
        resized = tf.image.resize(np.expand_dims(mel_spec, axis=-1), self.target_shape)
        # Note: We found your model works best without normalization based on the training loop
        return np.expand_dims(resized, axis=0)

    def predict_ensemble(self, y, sr, n_chunks=5, chunk_duration=4):
        """Chunk-based sliding window ensemble prediction."""
        samples_per_chunk = int(chunk_duration * sr)
        if len(y) < samples_per_chunk:
            y = np.pad(y, (0, samples_per_chunk - len(y)))

        starts = np.linspace(0, max(0, len(y) - samples_per_chunk), n_chunks, dtype=int)
        all_probs = []

        for s in starts:
            chunk = y[s : s + samples_per_chunk]
            mel = librosa.feature.melspectrogram(y=chunk, sr=sr)
            tensor = self.preprocess_chunk(mel)
            probs = self.model.predict(tensor, verbose=0)[0]
            all_probs.append(probs)
        
        avg_probs = np.mean(all_probs, axis=0)
        return avg_probs, all_probs

    def get_grad_cam(self, y, sr):
        """
        Implements Grad-CAM to visualize model attention on the spectrogram.
        Returns a heatmap-overlayed spectrogram.
        """
        # We use the first chunk for Grad-CAM visualization
        chunk = y[:int(4 * sr)]
        mel = librosa.feature.melspectrogram(y=chunk, sr=sr)
        img_tensor = self.preprocess_chunk(mel)

        # Find the last convolutional layer
        last_conv_layer_name = None
        for layer in reversed(self.model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break
        
        if not last_conv_layer_name:
            return None

        # Reconstruct functional model to access internal layer outputs
        # This fixes: AttributeError: The layer sequential has never been called
        inp = tf.keras.Input(shape=(*self.target_shape, 1))
        x = inp
        last_conv_output = None
        
        for layer in self.model.layers:
            x = layer(x)
            if layer.name == last_conv_layer_name:
                last_conv_output = x
        
        grad_model = tf.keras.models.Model(inputs=inp, outputs=[last_conv_output, x])

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor)
            loss = predictions[:, np.argmax(predictions[0])]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        return heatmap.numpy()
