import psycopg2
import os
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

def get_connection():
    """Establish a connection to the PostgreSQL database."""
    try:
        # psycopg2 doesn't like the +asyncpg part if it's there, 
        # but we'll use the plain postgresql:// URL from .env
        conn = psycopg2.connect(DATABASE_URL)
        return conn
    except Exception as e:
        print(f"Error connecting to database: {e}")
        return None

def init_db():
    """Initialize the database table if it doesn't exist."""
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS session_reports (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    session_duration FLOAT,
                    focus_percentage FLOAT,
                    total_blinks INT,
                    raw_report JSONB
                )
            """)
            conn.commit()
            cur.close()
            conn.close()
            return True
        except Exception as e:
            print(f"Error initializing DB: {e}")
            return False
    return False

def save_report(report_data):
    """Save a session report to the database."""
    conn = get_connection()
    if conn:
        try:
            cur = conn.cursor()
            # Serialize report_data to JSON string, handles datetime objects
            report_json = json.dumps(report_data, default=str)
            
            cur.execute(
                "INSERT INTO session_reports (session_duration, focus_percentage, total_blinks, raw_report) VALUES (%s, %s, %s, %s)",
                (
                    report_data['total_time'] + report_data['absence_time'],
                    report_data['focus_percentage'],
                    report_data['total_blinks'],
                    report_json
                )
            )
            conn.commit()
            cur.close()
            conn.close()
            return True
        except Exception as e:
            print(f"Error saving report: {e}")
            return False
    return False
