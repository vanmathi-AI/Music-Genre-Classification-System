import os
import librosa
import numpy as np
import tempfile
import streamlit as st

class AudioProcessor:
    def __init__(self, sr=22050, duration=30):
        self.sr = sr
        self.duration = duration

    def load_audio_safely(self, uploaded_file):
        """Loads audio and handles Windows file locking issues."""
        ext = os.path.splitext(uploaded_file.name)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name
        
        try:
            y, sr = librosa.load(tmp_path, sr=self.sr, duration=self.duration, mono=True)
            # Detect silence
            trimmed_y, _ = librosa.effects.trim(y, top_db=20)
            if len(trimmed_y) < sr * 0.5: # Less than 0.5s of non-silent audio
                return y, sr, True # Is silent
            return y, sr, False
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def generate_mel_spectrogram(self, y):
        """Generates a Mel Spectrogram without decibel scaling for model compatibility."""
        mel_spec = librosa.feature.melspectrogram(y=y, sr=self.sr)
        return mel_spec

    def get_log_mel_spectrogram(self, y):
        """Generates a Log-Mel Spectrogram for human visualization (DB scale)."""
        mel_spec = self.generate_mel_spectrogram(y)
        return librosa.power_to_db(mel_spec, ref=np.max)
