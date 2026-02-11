# 🎯 AI Student Focus Tracker

Real-time AI-powered student focus and engagement monitoring system using facial landmark analysis, head pose estimation, and eye tracking.

![Python](https://img.shields.io/badge/Python-3.9-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50-red?logo=streamlit)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.11-green?logo=google)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-blue?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📋 Overview

This system monitors student engagement during study sessions by analyzing:

- **Head Pose Estimation** — Tracks pitch, yaw, and roll angles to detect if the student is looking away from the screen
- **Eye Aspect Ratio (EAR)** — Detects blinks, drowsiness, and eye closure
- **Face Absence Detection** — Identifies when the student leaves the camera view entirely
- **Focus Scoring** — Combines multiple signals into a real-time focus score (0-1)

The application provides real-time visual feedback, session analytics, and downloadable reports (PDF & JSON).

## 🏗️ Project Structure

```
focus-model/
├── src/
│   ├── main.py                    # Streamlit web application
│   ├── detector/
│   │   └── focus_detector.py      # Core focus detection engine
│   ├── database/
│   │   └── db_manager.py          # PostgreSQL database manager
│   └── utils/
│       └── pdf_generator.py       # PDF report generator
├── .env.example                   # Environment variables template
├── .gitignore
├── requirements.txt
└── README.md
```

## ✨ Features

### Real-time Monitoring
- 🎥 Live webcam feed with facial landmark overlay
- 📊 Real-time focus score progress bar
- 🟢/🔴 Instant focused/unfocused status indicators
- 🔍 Debug overlay with detailed angle measurements

### Focus Detection Modes
| Mode | Pitch | Yaw | Roll | Use Case |
|------|-------|-----|------|----------|
| **Strict** | ±12° | ±15° | ±12° | Exam proctoring |
| **Normal** | ±20° | ±25° | ±20° | Regular study sessions |
| **Relaxed** | ±30° | ±35° | ±25° | Casual monitoring |

### Session Reports
- 📈 Overall focus percentage and rating (Excellent/Good/Fair/Poor)
- ⏱️ Detailed time breakdown (focus, unfocus, absence)
- 📋 Event-by-event unfocus and absence period logs
- 📥 Downloadable PDF and JSON reports
- 💾 Automatic PostgreSQL database storage

### Smart Time Tracking
- Only sustained unfocus periods (≥2 seconds) count as unfocused time
- Brief look-aways (<2s) are treated as normal focus behavior
- Separate tracking for physical absence vs. present-but-unfocused

## 🚀 Getting Started

### Prerequisites

- **Python 3.9** (required for MediaPipe compatibility)
- **PostgreSQL** database server
- **Webcam** (internal or external)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/focus-model.git
   cd focus-model
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**
   ```bash
   # Windows
   .\.venv\Scripts\activate

   # macOS/Linux
   source .venv/bin/activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set your PostgreSQL connection string:
   ```
   DATABASE_URL=postgresql://username:password@localhost:5432/focus_db
   ```

6. **Create the database**
   ```sql
   CREATE DATABASE focus_db;
   ```
   > The application will automatically create the required tables on first run.

### Running the Application

```bash
streamlit run src/main.py
```

The app will open at [http://localhost:8501](http://localhost:8501)

## 🎮 Usage

1. **Select Camera** — Choose the camera index (0 for internal, 1+ for external)
2. **Choose Mode** — Select focus sensitivity (normal/strict/relaxed)
3. **Start Tracking** — Click "Start Tracking" to begin monitoring
4. **Monitor** — Watch the real-time feed and focus metrics
5. **Stop & Review** — Click "Stop Tracking" to generate the session report
6. **Download** — Export the report as PDF or JSON

## 🛠️ Tech Stack

| Technology | Purpose |
|-----------|---------|
| **Streamlit** | Web application framework |
| **OpenCV** | Video capture & image processing |
| **MediaPipe** | Face mesh & facial landmark detection |
| **NumPy/SciPy** | Numerical computations & EAR calculation |
| **fpdf2** | PDF report generation |
| **PostgreSQL** | Session data persistence |
| **psycopg2** | Database driver |

## 📊 How Focus Detection Works

```
Camera Frame → MediaPipe Face Mesh → 468 Facial Landmarks
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
              Head Pose (PnP)        Eye AR (EAR)         Face Presence
              pitch/yaw/roll        blink/drowsy          absent/present
                    │                     │                     │
                    ▼                     ▼                     ▼
              Head Score (60%)     Eye Score (40%)      Absence Tracking
                    │                     │
                    └──────┬──────────────┘
                           ▼
                    Focus Score (0-1)
                           │
                    ┌──────┴──────┐
                    ▼             ▼
              score ≥ 0.5    score < 0.5
              FOCUSED        UNFOCUSED
              (after 2s threshold)
```

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
