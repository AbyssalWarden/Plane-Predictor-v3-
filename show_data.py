import sqlite3
import os
from datetime import datetime, timedelta

def check_rapid_duplicates():
    """Check for values entered multiple times within a short time period."""
    db_file = 'multiplier.db'
    
    if not os.path.exists(db_file):
        print("Database file not found.")
        return
    
    try:
        conn = sqlite3.connect(db_file)
        cursor = conn.cursor()
        
        # Get all entries ordered by timestamp
        cursor.execute("""
            SELECT value, timestamp 
            FROM multipliers 
            ORDER BY timestamp ASC
        """)
        entries = cursor.fetchall()
        
        # Get total count
        total_count = len(entries)
        print(f"Total items in database: {total_count}")
        
        # Check for rapid duplicates (entries within 1 minute of each other)
        rapid_duplicates = []
        for i in range(len(entries) - 1):
            current_value, current_time = entries[i]
            next_value, next_time = entries[i + 1]
            
            # Convert timestamps to datetime objects
            current_dt = datetime.strptime(current_time, '%Y-%m-%d %H:%M:%S')
            next_dt = datetime.strptime(next_time, '%Y-%m-%d %H:%M:%S')
            
            # Check if entries are within 1 minute and have the same value
            if (next_dt - current_dt) <= timedelta(minutes=1) and current_value == next_value:
                rapid_duplicates.append((current_value, current_time, next_time))
        
        if rapid_duplicates:
            print("\nFound potential duplicate entries (same value within 1 minute):")
            for value, time1, time2 in rapid_duplicates:
                print(f"Value {value:.2f}:")
                print(f"  First entry:  {time1}")
                print(f"  Second entry: {time2}")
                print()
        else:
            print("\nNo rapid duplicate entries found.")
            
    except sqlite3.Error as e:
        print(f"Database error: {e}")
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    check_rapid_duplicates() 