import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa.display
import cv2

# Import local modules
from core.audio import AudioProcessor
from core.model_engine import ModelEngine
from core.insights import GENRE_INSIGHTS
from ui.ui_styles import apply_custom_styles, section_header

# ══════════════════════════════════════════════════════════════════════════════
#  APP INITIALIZATION
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Aura: AI Music Classifier", page_icon="🎧", layout="wide")
apply_custom_styles()

CLASSES = ['blues', 'classical','country','disco','hiphop','jazz','metal','pop','reggae','rock']
audio_tool = AudioProcessor()

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR MANAGEMENT
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2995/2995101.png", width=80)
    st.title("Aura Intelligence")
    st.markdown("---")
    
    model_path = st.text_input("Model Weight Path", value="Trained_model.h5")
    
    st.markdown("### Engine Settings")
    n_chunks = st.select_slider("Temporal Windows", options=[1, 3, 5, 7, 10], value=5)
    
    st.markdown("---")
    st.markdown("### Model Explanation")
    show_grad_cam = st.checkbox("Enable Grad-CAM (XAI)", value=True)
    
    # Lazy load model engine
    if 'engine' not in st.session_state:
        try:
            st.session_state.engine = ModelEngine(model_path, CLASSES)
            st.success("Core Engine Loaded")
        except Exception as e:
            st.error(f"Engine Fault: {e}")

# ══════════════════════════════════════════════════════════════════════════════
#  HERO SECTION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("<p style='text-align:center; font-size:4rem; margin-bottom:0;'>🎧</p>", unsafe_allow_html=True)
st.markdown("<h1 style='text-align:center; margin-top:0;'>Aura: Deep Music Analytics</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; opacity:0.7;'>Classifying genres via Temporal Spectrogram Ensembling & Grad-CAM Interpretability</p>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN INFERENCE WORKFLOW
# ══════════════════════════════════════════════════════════════════════════════
uploaded_file = st.file_uploader("Drop an audio track (WAV/MP3)", type=["wav", "mp3"])

if uploaded_file:
    # 1. Processing State
    with st.status("Performing Deep Signal Analysis...", expanded=True) as status:
        st.write("Extracting signal time-series...")
        y, sr, is_silent = audio_tool.load_audio_safely(uploaded_file)
        
        if is_silent:
            st.error("Audio rejected: Signal level too low (Silence detected)")
            st.stop()
        
        st.write("Visualizing spectral density...")
        log_spec = audio_tool.get_log_mel_spectrogram(y)
            
        st.write("Generating Mel-Frequency Cepstral Coefficients...")
        avg_probs, all_preds = st.session_state.engine.predict_ensemble(y, sr, n_chunks=n_chunks)
        
        status.update(label="Analysis Complete", state="complete", expanded=False)

    # 2. Hero Prediction Card
    top_idx = np.argmax(avg_probs)
    genre = CLASSES[top_idx].upper()
    confidence = avg_probs[top_idx]
    
    st.markdown(f"""
    <div class="result-container">
        <p style="margin-bottom:0; font-size:0.9rem; letter-spacing:2px; opacity:0.6;">PREDICTED GENRE</p>
        <h1 class="genre-title">{genre}</h1>
        <p style="font-size:1.2rem;">System Identity Confidence: <b>{confidence*100:.2f}%</b></p>
    </div>
    """, unsafe_allow_html=True)

    # 3. Audio & Signal Visualization
    col_a1, col_a2 = st.columns([1, 2])
    with col_a1:
        section_header("Audio Source")
        st.audio(uploaded_file)
    with col_a2:
        section_header("Full-Length Mel Spectrogram")
        fig_spec, ax_spec = plt.subplots(figsize=(10, 2.5))
        fig_spec.patch.set_facecolor('#0b0e14')
        ax_spec.set_facecolor('#0b0e14')
        librosa.display.specshow(log_spec, sr=sr, x_axis='time', y_axis='mel', ax=ax_spec, cmap='magma')
        ax_spec.axis('off')
        st.pyplot(fig_spec)

    # 3. Analytics Dashboard
    col1, col2 = st.columns([1, 1])
    
    with col1:
        section_header("Frequency Confidence", "Top classification probabilities")
        # Format as nice horizontal bars
        df_probs = pd.DataFrame({
            "Genre": [g.capitalize() for g in CLASSES],
            "Confidence": avg_probs
        }).sort_values("Confidence", ascending=False)
        
        for idx, row in df_probs.iterrows():
            st.write(f"**{row['Genre']}** ({row['Confidence']*100:.1f}%)")
            st.progress(float(row['Confidence']))

    with col2:
        section_header("Aura Insight (Grad-CAM)", "Convolutional Attention Map")
        if show_grad_cam:
            heatmap = st.session_state.engine.get_grad_cam(y, sr)
            # Use the first 4s chunk to match Grad-CAM tensor
            chunk_spec = audio_tool.get_log_mel_spectrogram(y[:int(4*sr)])
            
            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor('#0b0e14')
            ax.set_facecolor('#0b0e14')
            
            librosa.display.specshow(chunk_spec, sr=sr, x_axis='time', y_axis='mel', ax=ax, cmap='magma', alpha=0.8)
            heatmap_resized = cv2.resize(heatmap, (chunk_spec.shape[1], chunk_spec.shape[0]))
            ax.imshow(heatmap_resized, alpha=0.4, cmap='jet', aspect='auto', origin='lower')
            ax.axis('off')
            st.pyplot(fig)
            
            # Dynamic Explanation
            g_lower = CLASSES[top_idx].lower()
            insights = GENRE_INSIGHTS.get(g_lower, {})
            
            st.markdown(f"""
            **Why {genre}?**
            - **Spectral Bands**: {insights.get('bands', 'N/A')}
            - **Rhythmic Signature**: {insights.get('rhythm', 'N/A')}
            - **Harmonic Content**: {insights.get('harmonics', 'N/A')}
            
            *Bright zones (Red) indicate where the model detected these specific features.*
            """)

    # 4. Technical Details
    # 4. Temporal Analysis
    st.markdown("### 📈 Temporal Confidence Timeline")
    st.markdown("Variation in confidence across chunks helps identify hybrid genres or technical transitions.")
    chart_data = pd.DataFrame(all_preds, columns=[g.capitalize() for g in CLASSES])
    # Add a pseudo-timeline (0s to length of audio)
    duration = len(y) / sr
    chart_data.index = np.linspace(0, duration, len(chart_data))
    st.area_chart(chart_data)

# ══════════════════════════════════════════════════════════════════════════════
#  RESUME & PORTFOLIO CONTENT
# ══════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("---")
    st.markdown("### 🏆 Recruiter's Corner")
    
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown("""
        **Project: Aura Intelligence**
        - **Core Tech**: TensorFlow, Librosa, Streamlit, Keras.
        - **Innovation**: Implemented a **Sliding-Window Temporal Ensemble** to handle variable-length audio input, increasing robustness against outliers.
        - **Explainability**: Integrated **Grad-CAM (Class Activation Mapping)** to visualize spectral features prioritized by the CNN, moving the model out of the 'black box' and into production-grade transparency.
        """)
    with r_col2:
        st.success("""
        **Portfolio Impact**
        - Handles Windows File Locking via non-intrusive stream processing.
        - Robust zero-signal detection and error handling.
        - Modular Object-Oriented design for high maintainability.
        """)

st.markdown("<br><p style='text-align:center; opacity:0.3;'>Developed for AI Engineering Portfolio · 2026</p>", unsafe_allow_html=True)
