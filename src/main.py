import streamlit as st
import cv2 as cv
import mediapipe as mp
import numpy as np
from datetime import datetime
import time
import json
import os
from dotenv import load_dotenv

# Import our custom modules
from detector.focus_detector import EnhancedFocusDetector, mp_face_mesh, mp_drawing, mp_drawing_styles
from database.db_manager import save_report, init_db
from utils.pdf_generator import generate_pdf_report

# Load environment variables
load_dotenv()

# Initialize DB table on startup
init_db()

st.set_page_config(
    page_title="AI Focus Tracker",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a premium look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
    }
    .status-focused {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-unfocused {
        color: #FF5252;
        font-weight: bold;
    }
    .report-card {
        background-color: #1e2130;
        padding: 20px;
        border-radius: 15px;
        margin-top: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.title("🎯 AI Student Focus Tracker")
    st.markdown("Monitor student engagement and focus in real-time using facial landmark analysis.")

    # Sidebar configuration
    st.sidebar.header("Settings")
    
    # Camera Index Selection
    camera_index = st.sidebar.number_input("Camera Index", min_value=0, max_value=5, value=0, help="Change this if your camera doesn't show up. Usually 0 is internal, 1+ are external.")
    
    flip_view = st.sidebar.checkbox("Flip Horizontal (Mirror)", value=True)
    
    mode = st.sidebar.selectbox(
        "Focus Sensitivity",
        ["normal", "strict", "relaxed"],
        index=0
    )
    
    debug_mode = st.sidebar.checkbox("Show Debug Overlay", value=True)
    
    start_button = st.sidebar.button("Start Tracking", type="primary", use_container_width=True)
    stop_button = st.sidebar.button("Stop Tracking", type="secondary", use_container_width=True)
    
    st.sidebar.markdown("---")
    st.sidebar.info("📌 Database is automatically configured via environment variables.")

    # Initialize placeholders
    col1, col2 = st.columns([2, 1])
    
    with col1:
        video_placeholder = st.empty()
    
    with col2:
        st.subheader("Real-time Stats")
        status_placeholder = st.empty()
        score_placeholder = st.empty()
        metrics_placeholder = st.empty()
        violations_placeholder = st.empty()

    if "tracking" not in st.session_state:
        st.session_state.tracking = False

    if start_button:
        st.session_state.tracking = True
    
    if stop_button:
        st.session_state.tracking = False

    if st.session_state.tracking:
        cap = cv.VideoCapture(int(camera_index)) # Use selected camera index
        if not cap.isOpened():
            st.error("Could not access webcam. Please check permissions.")
            st.session_state.tracking = False
            st.rerun()

        # Initialize detector in session state if not present
        if 'detector' not in st.session_state:
            st.session_state.detector = EnhancedFocusDetector(debug_mode=debug_mode)
        
        detector = st.session_state.detector
        detector.set_focus_zone(mode)
        detector.debug_mode = debug_mode

        # Clear any old report when starting new tracking
        if 'report' in st.session_state:
            del st.session_state.report
        
        # Reset save state
        if 'saved_to_db' in st.session_state:
            del st.session_state.saved_to_db

        with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:
            
            while st.session_state.tracking:
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to grab frame. If you changed the camera index, please Stop and Start again.")
                    break
                
                if flip_view:
                    frame = cv.flip(frame, 1)
                
                rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                result = face_mesh.process(rgb)
                current_time = datetime.now()
                
                face_present = result.multi_face_landmarks is not None
                detector.handle_face_absence(face_present, current_time)
                
                is_focused = False
                smoothed_score = 0
                components = None

                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    head_pose, rotation_vec, translation_vec = \
                        detector.head_pose_estimator.estimate_pose(landmarks, frame.shape)
                    
                    left_eye_indices = [33, 160, 158, 133, 153, 144]
                    right_eye_indices = [362, 385, 387, 263, 373, 380]
                    left_ear = detector.calculate_ear(left_eye_indices, landmarks, frame.shape)
                    right_ear = detector.calculate_ear(right_eye_indices, landmarks, frame.shape)
                    
                    focus_score, components = detector.calculate_focus_score(head_pose, left_ear, right_ear)
                    is_focused, smoothed_score = detector.update_focus_state(focus_score, current_time)
                    
                    mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=result.multi_face_landmarks[0],
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                    
                    detector.head_pose_estimator.draw_pose_axes(frame, landmarks, rotation_vec, translation_vec)
                    
                    if debug_mode:
                        detector.draw_debug_overlay(frame, components, smoothed_score, is_focused)
                else:
                    is_focused = False
                    smoothed_score = 0
                    cv.putText(frame, "No face detected", (50, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                frame_display = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                video_placeholder.image(frame_display, channels="RGB", use_container_width=True)
                
                status_text = "🟢 FOCUSED" if is_focused else "🔴 UNFOCUSED"
                if not face_present:
                    status_text = "⚠️ ABSENT"
                
                status_placeholder.markdown(f"### Status: {status_text}")
                score_placeholder.progress(float(smoothed_score) if smoothed_score <= 1 else 1.0, text=f"Focus Score: {smoothed_score:.2f}")
                
                with metrics_placeholder.container():
                    m_col1, m_col2 = st.columns(2)
                    focus_percentage = (detector.focus_time / max(detector.frame_count, 1)) * 100
                    m_col1.metric("Focus Rate", f"{focus_percentage:.1f}%")
                    m_col2.metric("Blinks", detector.total_blinks)

                if components and components['violations']:
                    violations_placeholder.warning("Violations:\n" + "\n".join([f"- {v}" for v in components['violations']]))
                else:
                    violations_placeholder.empty()

                time.sleep(0.01)

            cap.release()
            detector.finalize_session()
            st.session_state.report = detector.get_report()
            if 'detector' in st.session_state:
                del st.session_state.detector

    if not st.session_state.tracking and 'detector' in st.session_state:
        st.session_state.detector.finalize_session()
        st.session_state.report = st.session_state.detector.get_report()
        del st.session_state.detector
        st.rerun()

    if not st.session_state.tracking and "report" in st.session_state and st.session_state.report:
        report = st.session_state.report
        
        # Automatic database saving from .env config
        if "saved_to_db" not in st.session_state or st.session_state.saved_to_db != id(report):
            if save_report(report):
                st.success("✅ Session data automatically saved to PostgreSQL (focus_db)!")
                st.session_state.saved_to_db = id(report)
            else:
                st.error("❌ Failed to save to database. Please check your .env configuration.")
        
        st.markdown("---")
        st.header("📊 Full Session Analysis Report")
        
        total_session_duration = report['total_time']
        absence_time = report['absence_time']
        unfocus_time = report['unfocus_time']
        focus_time = report['focus_time']
        
        # Present time is total session minus when you left the camera
        present_time = total_session_duration - absence_time
        
        # Effective focus = focus_time / (focus_time + unfocus_time)
        # Or simply focus_time / present_time
        effective_focus = (focus_time / max(present_time, 0.1)) * 100
        effective_focus = min(effective_focus, 100.0)

        if effective_focus >= 85:
            rating, color = "Excellent", "#4CAF50"
        elif effective_focus >= 70:
            rating, color = "Good", "#8BC34A"
        elif effective_focus >= 50:
            rating, color = "Fair", "#FFC107"
        else:
            rating, color = "Poor", "#F44336"

        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        m_col1.metric("⏱️ Total Session", f"{total_session_duration:.1f}s")
        m_col2.metric("🎯 Focus Time", f"{focus_time:.1f}s", f"{(focus_time/max(total_session_duration,0.1)*100):.1f}%")
        m_col3.metric("📉 Unfocus Time", f"{unfocus_time:.1f}s", f"-{(unfocus_time/max(total_session_duration,0.1)*100):.1f}%", delta_color="inverse")
        m_col4.metric("🚶 Absence Time", f"{absence_time:.1f}s", f"-{(absence_time/max(total_session_duration,0.1)*100):.1f}%", delta_color="inverse")
        m_col5.metric("👁️ Total Blinks", report['total_blinks'])

        st.markdown(f"""
            <div style="background-color: #1e2130; padding: 25px; border-radius: 15px; border-left: 10px solid {color}; margin-bottom: 25px;">
                <h2 style="margin: 0; color: {color};">Overall Rating: {rating}</h2>
                <h4 style="margin: 5px 0 0 0; color: #ffffff;">Effective Focus Rate (while present): {effective_focus:.1f}%</h4>
            </div>
        """, unsafe_allow_html=True)

        if report['absence_percentage'] > 20:
            st.warning(f"⚠️ Warning: High absence rate ({report['absence_percentage']:.1f}%).")

        st.subheader("🔍 Detailed Event Analysis")
        ev_col1, ev_col2 = st.columns(2)
        
        with ev_col1:
            st.markdown("#### 📉 Unfocus Periods")
            st.write(f"**Total Events:** {report['unfocus_events']}")
            if report['unfocus_events'] > 0:
                with st.expander("Show All Unfocus Events"):
                    for i, p in enumerate(report['unfocused_periods'], 1):
                        st.info(f"**Event #{i}**  \n🕒 {p['start'].strftime('%H:%M:%S')} → {p['end'].strftime('%H:%M:%S')}  \n⏳ Duration: **{p['duration']:.1f}s**")
            else:
                st.success("No unfocus events detected.")

        with ev_col2:
            st.markdown("#### 🚶 Absence Periods")
            st.write(f"**Total Events:** {report['absence_events']}")
            if report['absence_events'] > 0:
                with st.expander("Show All Absence Events"):
                    for i, p in enumerate(report['absence_periods'], 1):
                        st.warning(f"**Event #{i}**  \n🕒 {p['start'].strftime('%H:%M:%S')} → {p['end'].strftime('%H:%M:%S')}  \n⏳ Duration: **{p['duration']:.1f}s**")
            else:
                st.success("No absence detected.")

        # Generate and cache report data
        if "pdf_data" not in st.session_state or st.session_state.get("pdf_report_id") != id(report):
            pdf_bytes = generate_pdf_report(report)
            st.session_state.pdf_data = bytes(pdf_bytes) if not isinstance(pdf_bytes, bytes) else pdf_bytes
            st.session_state.pdf_report_id = id(report)
            st.session_state.pdf_filename = f"focus_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            st.session_state.json_report = json.dumps(report, default=str, indent=4)
            st.session_state.json_filename = f"session_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        st.subheader("📥 Download Reports")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="📥 Download Session Data (JSON)",
                data=st.session_state.json_report,
                file_name=st.session_state.json_filename,
                mime="application/json",
                use_container_width=True
            )
        with dl_col2:
            st.download_button(
                label="📄 Download Full Report (PDF)",
                data=st.session_state.pdf_data,
                file_name=st.session_state.pdf_filename,
                mime="application/pdf",
                use_container_width=True
            )

        with st.expander("📋 View Raw Session Data"):
            st.json(report)

if __name__ == "__main__":
    main()
