import cv2
import pytesseract
import os
import sqlite3
import logging
import re
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('multiplier.log'),
        logging.StreamHandler()
    ]
)

# Configuration
CONFIG = {
    'tesseract_path': r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    'images_folder': 'images',
    'db_file': 'multiplier.db',
    'min_multiplier': 1.0,
    'max_multiplier': 10000.0,
    'debug_folder': 'debug_roi'
}

# Set up Tesseract
pytesseract.pytesseract.tesseract_cmd = CONFIG['tesseract_path']

# Ensure debug folder exists
os.makedirs(CONFIG['debug_folder'], exist_ok=True)

def increase_dpi(image):
    length_x, length_y = image.shape[1], image.shape[0]
    factor = 300 / 72
    size = (int(length_x * factor), int(length_y * factor))
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)

def deskew(image):
    coords = cv2.findNonZero(image)
    if coords is None:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    (h, w) = image.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def extract_numbers(text):
    """Extract and validate numbers with stricter rules."""
    text = text.lower().replace('x', '').replace('×', '').replace('*', '').replace(',', '')
    matches = re.findall(r'(\d{1,3}(?:\.\d+)?)', text)

    valid_numbers = []
    for match in matches:
        try:
            value = float(match)
            if (CONFIG['min_multiplier'] <= value <= CONFIG['max_multiplier'] and
                match.count('.') == 1 and
                len(match.split('.')[1]) == 2 and
                value > 1.0):
                valid_numbers.append(value)
        except:
            continue
    return valid_numbers

def extract_multipliers(image_path):
    """Extract multipliers from an image."""
    try:
        image = cv2.imread(image_path)
        if image is None:
            logging.error(f"Failed to read image: {image_path}")
            return []

        multipliers = []

        # Preprocess
        image = increase_dpi(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        thresh = deskew(thresh)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[1])

        for idx, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            if w < 15 or h < 15 or w > 200 or h > 200:
                continue

            roi = thresh[y:y + h, x:x + w]
            debug_path = os.path.join(CONFIG['debug_folder'], f"{os.path.basename(image_path)}_roi_{idx}.png")
            cv2.imwrite(debug_path, roi)

            variations = [
                roi,
                cv2.bitwise_not(roi),
                cv2.dilate(roi, None, iterations=1),
                cv2.erode(roi, None, iterations=1)
            ]

            for var in variations:
                text = pytesseract.image_to_string(var, config='--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789.xX*×,')
                for number in extract_numbers(text):
                    if number not in multipliers:
                        multipliers.append(number)

        # Backup OCR
        for psm in ['--psm 6', '--psm 4', '--psm 11', '--psm 3']:
            text = pytesseract.image_to_string(image, config=psm)
            for number in extract_numbers(text):
                if number not in multipliers:
                    multipliers.append(number)

        logging.info(f"Found {len(multipliers)} unique multipliers in {image_path}")
        return multipliers

    except Exception as e:
        logging.error(f"Error processing {image_path}: {e}")
        return []

def save_to_db(multipliers):
    """Save multipliers to database."""
    if not multipliers:
        return

    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        c = conn.cursor()

        c.execute('''CREATE TABLE IF NOT EXISTS multipliers_v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        value REAL NOT NULL,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                    )''')

        c.executemany('''
            INSERT INTO multipliers_v2 (value, timestamp)
            VALUES (?, datetime('now'))
        ''', [(m,) for m in multipliers])

        conn.commit()
        logging.info(f"Saved {len(multipliers)} multipliers to database")

    except sqlite3.Error as e:
        logging.error(f"Database error: {e}")
    finally:
        if 'conn' in locals():
            conn.close()

def main():
    if not os.path.exists(CONFIG['images_folder']):
        logging.error(f"Images folder not found: {CONFIG['images_folder']}")
        return

    all_multipliers = []
    for filename in sorted(os.listdir(CONFIG['images_folder'])):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(CONFIG['images_folder'], filename)
            multipliers = extract_multipliers(image_path)
            all_multipliers.extend(multipliers)
            logging.info(f"Found {len(multipliers)} multipliers in {filename}")

    if all_multipliers:
        save_to_db(all_multipliers)
        logging.info(f"Total multipliers found: {len(all_multipliers)}")
    else:
        logging.warning("No multipliers found")

if __name__ == "__main__":
    main()
