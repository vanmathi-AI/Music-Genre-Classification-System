import streamlit as st

def apply_custom_styles():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
        background-color: #0b0e14 !important;
        color: #e2e8f0 !important;
    }
    
    /* Dashboard Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        border-color: #38bdf8;
    }
    
    /* Result Glow */
    .result-container {
        padding: 2rem;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.1) 0%, rgba(59, 130, 246, 0.05) 100%);
        border: 1px solid rgba(56, 189, 248, 0.2);
        margin: 20px 0;
        text-align: center;
    }
    
    .genre-title {
        font-size: 3.5rem;
        font-weight: 800;
        margin-bottom: 0;
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Progress Bars Override */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #38bdf8 , #818cf8);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-image: linear-gradient(#0f172a, #111827);
    }
    
    /* Ensure all sidebar labels and text are bright */
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] span, 
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown p {
        color: #f8fafc !important;
        opacity: 1 !important;
        font-weight: 500;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }
    </style>
    """, unsafe_allow_html=True)

def section_header(title, subtitle=None):
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(f"*{subtitle}*")
    st.markdown("---")
