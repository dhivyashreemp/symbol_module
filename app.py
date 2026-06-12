import streamlit as st
import cv2
import numpy as np
import os
from pathlib import Path
import tempfile

# Import our detection functions
from verify_symbol_changes import run_robust_detection, analyze_symbol_changes, draw_comparison_visualization

# Streamlit UI
st.set_page_config(page_title="Symbol Verification Tool", page_icon="🔍", layout="wide")

st.title("🔍 Symbol Verification Tool")
st.markdown("Upload base and child label images to detect and verify symbols with high precision")

# System Status in Sidebar
with st.sidebar:
    st.header("⚙️ System Status")
    st.success("✅ **High-Precision Active**")
    st.info("""
    - **Sterile Floor**: 0.70 (Strict)
    - **TM Threshold**: 0.75 (Baseline)
    - **Primary Symbols Only**: MD, UDI, Flammable, etc.
    """)
    if st.button("🗑️ Clear Dashboard"):
        st.rerun()

# Configuration
SYMBOL_FOLDER = "symbols"


# File uploaders
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Base Label Image")
    base_file = st.file_uploader("Upload base label image", type=['jpg', 'jpeg', 'png'], key='base')

with col2:
    st.subheader("📄 Child Label Images")
    child_files = st.file_uploader("Upload child label images", type=['jpg', 'jpeg', 'png'], key='child', accept_multiple_files=True)

# Analysis button
if st.button("🔍 Run Symbol Verification", type="primary"):
    if base_file is None or not child_files:
        st.error("Please upload the base image and at least one child image")
    else:
        with st.spinner("Processing images..."):
            # Read base image
            base_bytes = base_file.read()
            
            temp_base_path = None
            try:
                # Use .png for better quality preservation
                with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as temp_base:
                    temp_base.write(base_bytes)
                    temp_base_path = temp_base.name
                
                # Get symbol files
                symbol_files = []
                for ext in ['*.jpg', '*.JPG', '*.jpeg', '*.JPEG', '*.png', '*.PNG']:
                    symbol_files.extend(Path(SYMBOL_FOLDER).glob(ext))
                symbol_files_unique = {sf.stem: sf for sf in symbol_files}
                symbol_files = list(symbol_files_unique.values())

                st.info(f"🔍 Detecting symbols in Base Label using {len(symbol_files)} templates...")
                base_detections = run_robust_detection(temp_base_path, symbol_files)

                if not base_detections:
                    st.error("No symbols detected in base image. Please check your symbol folder and image quality.")
                else:
                    st.success(f"✅ Found {len(base_detections)} symbols in base image")
                    
                    # Process each child file
                    for child_file in child_files:
                        with st.expander(f"📋 Analysis for: {child_file.name}", expanded=True):
                            # Reset pointer and read
                            child_file.seek(0)
                            child_bytes = child_file.read()
                            
                            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as temp_child:
                                temp_child.write(child_bytes)
                                temp_child_path = temp_child.name
                            
                            try:
                                st.write(f"Detecting symbols in: **{child_file.name}**")
                                child_detections = run_robust_detection(temp_child_path, symbol_files)
                                
                                matches, added, removed, repositioned = analyze_symbol_changes(base_detections, child_detections)
                                
                                # Display results
                                c1, c2, c3, c4 = st.columns(4)
                                with c1: st.metric("✅ Match", len(matches))
                                with c2: st.metric("❌ Removed", len(removed))
                                with c3: st.metric("⚠️ Repositioned", len(repositioned))
                                with c4: st.metric("➕ Added", len(added))

                                # Visualization
                                child_img = cv2.imread(temp_child_path)
                                base_img = cv2.imread(temp_base_path)
                                
                                annotated_img = draw_comparison_visualization(base_img, child_img, matches, added, removed, repositioned, temp_child_path)
                                final_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                                
                                st.image(final_img_rgb, caption=f"Analysis: {child_file.name}", width='stretch')
                            finally:
                                if os.path.exists(temp_child_path): os.unlink(temp_child_path)

                    st.info("""
                    **Legend (Focuses on label differences):** 
                    - 🟥 **Red Boxes**: Symbols detected in the base label but completely missing in the child label.
                    - 🟧 **Orange Boxes (+ Movement Arrow)**: Symbols present in both labels, but located in different places (REPOSITIONED).
                    - 🟦 **Blue Boxes**: New symbols found in the child label that were not in the base label.
                    """)
            finally:
                if temp_base_path and os.path.exists(temp_base_path): os.unlink(temp_base_path)


# Instructions
st.markdown("---")
st.subheader("📖 How to Use")
st.markdown("""
1. **Upload Images**: Select your base label image and child label image
2. **Symbol Folder**: Ensure your symbol templates are in the `symbols/` folder
3. **Run Analysis**: Click the verification button to start processing
4. **View Results**: See detected symbols, verification status, and visual results

**Color Coding (focuses on changes only):**
- 🟥 **Red**: Symbol missing/removed entirely from the label
- 🟧 **Orange**: Symbol physically present but repositioned to a new location
- 🟦 **Blue**: Completely new symbol added to the label
""")

# Footer
st.markdown("---")
st.markdown("*Symbol Verification Tool - Powered by OpenCV and Computer Vision*")