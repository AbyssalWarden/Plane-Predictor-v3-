import pytesseract
import cv2
import numpy as np
from PIL import ImageGrab
import time
import os
import sqlite3

# Path to your Tesseract executable (adjust for Windows if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Multiplier region coordinates (relative to full screen)
crop_x1, crop_y1, crop_x2, crop_y2 = 616, 157, 1448, 286

# Ensure red_numbers folder exists and is empty
red_folder = 'red_numbers'
if not os.path.exists(red_folder):
    os.makedirs(red_folder)
else:
    # Delete all files in the folder
    for f in os.listdir(red_folder):
        file_path = os.path.join(red_folder, f)
        if os.path.isfile(file_path):
            os.remove(file_path)

print("⏳ Waiting 3 seconds before starting...")
time.sleep(3)

was_red = False

DB_FILE = 'multiplier.db'

def save_multiplier_to_db(value):
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS multipliers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            value REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            source TEXT DEFAULT 'scraper',
            confidence REAL DEFAULT 1.0
        )''')
        cursor.execute('INSERT INTO multipliers (value, source, confidence) VALUES (?, ?, ?)', (value, 'scraper', 1.0))
        conn.commit()
        conn.close()
        print(f"💾 Multiplier {value} saved to database.")
    except Exception as e:
        print(f"Error saving multiplier to database: {e}")

while True:
    # Capture the entire screen
    full_img = np.array(ImageGrab.grab())
    # Convert from RGB (PIL) to BGR (OpenCV)
    full_img_bgr = cv2.cvtColor(full_img, cv2.COLOR_RGB2BGR)

    # Convert to HSV to detect red color in the multiplier region
    cropped_img = full_img_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
    hsv = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2HSV)

    # Red color mask (handles both red ranges)
    lower_red1 = np.array([0, 70, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 70, 50])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    is_red = cv2.countNonZero(red_mask) > 100  # Adjust threshold if needed

    # Detect transition from not red to red
    if is_red and not was_red:
        print("🔴 Red detected! Saving full image and attempting to read multiplier...")
        # Save the full image immediately
        filename = f"{red_folder}/multiplier_{int(time.time() * 1000)}.png"
        cv2.imwrite(filename, full_img_bgr)
        print(f"✅ Saved {filename}")
        # OCR on the full image
        gray = cv2.cvtColor(full_img_bgr, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, config='--psm 6')
        print("📈 Detected multiplier:", text.strip())
        # Save the last multiplier to a file (if detected)
        for word in text.split():
            if 'x' in word and '.' in word:
                try:
                    multiplier = float(word.lower().replace('x', '').strip())
                    with open('last_multiplier.txt', 'w') as f:
                        f.write(str(multiplier))
                    print(f"💾 Multiplier {multiplier} saved to last_multiplier.txt")
                    save_multiplier_to_db(multiplier)
                    break
                except Exception as e:
                    print(f"Error parsing multiplier: {e}")
        # Reduce sleep to allow for faster next capture
        time.sleep(0.1)
    was_red = is_red

    # Reduce sleep for faster detection
    time.sleep(0.05)
