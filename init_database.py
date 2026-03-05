import sqlite3
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('database.log'),
        logging.StreamHandler()
    ]
)

# Database configuration
DB_FILE = 'multiplier.db'

def init_database():
    """Initialize the database with improved structure."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Create main multipliers table with improved structure
        cursor.execute('''
            CREATE TABLE multipliers_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                value REAL NOT NULL CHECK (value >= 1.0 AND value <= 10000.0),
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                source TEXT DEFAULT 'extractor' CHECK (source IN ('manual', 'extractor', 'api')),
                confidence REAL DEFAULT 1.0 CHECK (confidence >= 0.0 AND confidence <= 1.0),
                position INTEGER,  -- Vertical position in image
                horizontal_position INTEGER,  -- Horizontal position for multi-column layouts
                image_path TEXT,  -- Source image path
                batch_id TEXT,    -- Group values from same extraction
                validation_status TEXT DEFAULT 'pending' CHECK (validation_status IN ('pending', 'valid', 'invalid')),
                extraction_method TEXT,  -- OCR method used
                UNIQUE(value, timestamp, batch_id)  -- Prevent duplicates within same batch
            )
        ''')

        # Create indexes for better performance
        cursor.execute('CREATE INDEX idx_multipliers_v2_timestamp ON multipliers_v2(timestamp)')
        cursor.execute('CREATE INDEX idx_multipliers_v2_value ON multipliers_v2(value)')
        cursor.execute('CREATE INDEX idx_multipliers_v2_batch ON multipliers_v2(batch_id)')
        cursor.execute('CREATE INDEX idx_multipliers_v2_position ON multipliers_v2(position)')
        cursor.execute('CREATE INDEX idx_multipliers_v2_validation ON multipliers_v2(validation_status)')

        # Create error logs table with improved structure
        cursor.execute('''
            CREATE TABLE error_logs_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                error_type TEXT,
                error_message TEXT,
                context TEXT,
                batch_id TEXT,
                image_path TEXT,
                severity TEXT CHECK (severity IN ('low', 'medium', 'high', 'critical'))
            )
        ''')

        # Create extraction batches table
        cursor.execute('''
            CREATE TABLE extraction_batches_v2 (
                batch_id TEXT PRIMARY KEY,
                start_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                end_time DATETIME,
                status TEXT DEFAULT 'in_progress' CHECK (status IN ('in_progress', 'completed', 'failed')),
                total_images INTEGER DEFAULT 0,
                successful_extractions INTEGER DEFAULT 0,
                failed_extractions INTEGER DEFAULT 0
            )
        ''')

        # Create prediction logs table
        cursor.execute('''
            CREATE TABLE prediction_logs_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER,
                actual_value REAL NOT NULL,
                predicted_value REAL NOT NULL,
                confidence_lower REAL,
                confidence_upper REAL,
                is_success BOOLEAN,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (prediction_id) REFERENCES multipliers_v2(id)
            )
        ''')

        # Create model performance table
        cursor.execute('''
            CREATE TABLE model_performance_v2 (
                model_name TEXT PRIMARY KEY,
                success_count INTEGER DEFAULT 0,
                total_predictions INTEGER DEFAULT 0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Create daily statistics view with enhanced metrics
        cursor.execute('''
            CREATE VIEW daily_stats_v2 AS
            SELECT 
                date(timestamp) as date,
                COUNT(*) as count,
                AVG(value) as avg_value,
                MIN(value) as min_value,
                MAX(value) as max_value,
                ROUND(SQRT(AVG(value * value) - AVG(value) * AVG(value)), 2) as std_dev,
                COUNT(DISTINCT batch_id) as batch_count,
                COUNT(CASE WHEN validation_status = 'valid' THEN 1 END) as valid_count,
                COUNT(CASE WHEN validation_status = 'invalid' THEN 1 END) as invalid_count,
                ROUND(AVG(confidence), 2) as avg_confidence
            FROM multipliers_v2
            GROUP BY date(timestamp)
        ''')

        conn.commit()
        logging.info("Database initialized successfully with new structure")

    except Exception as e:
        logging.error(f"Error initializing database: {e}")
        raise
    finally:
        conn.close()

def test_database():
    """Test the database by inserting and retrieving some sample data."""
    try:
        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()

        # Create a test batch
        test_batch_id = f"test_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        cursor.execute('''
            INSERT INTO extraction_batches_v2 (batch_id, status)
            VALUES (?, 'in_progress')
        ''', (test_batch_id,))

        # Insert test data with new structure
        test_data = [
            (1.5, 'extractor', 1.0, 1, 0, 'test_image1.png', test_batch_id, 'valid', 'ocr_standard'),
            (2.0, 'extractor', 1.0, 2, 0, 'test_image1.png', test_batch_id, 'valid', 'ocr_standard'),
            (1.8, 'extractor', 1.0, 3, 0, 'test_image1.png', test_batch_id, 'valid', 'ocr_standard')
        ]

        cursor.executemany('''
            INSERT INTO multipliers_v2 (
                value, source, confidence, position, horizontal_position, 
                image_path, batch_id, validation_status, extraction_method
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', test_data)

        # Update batch status
        cursor.execute('''
            UPDATE extraction_batches_v2 
            SET status = 'completed', 
                end_time = CURRENT_TIMESTAMP,
                total_images = 1,
                successful_extractions = 3
            WHERE batch_id = ?
        ''', (test_batch_id,))

        # Verify data
        cursor.execute('SELECT COUNT(*) FROM multipliers_v2')
        count = cursor.fetchone()[0]
        logging.info(f"Successfully inserted {count} test records")

        # Test daily stats view
        cursor.execute('SELECT * FROM daily_stats_v2')
        stats = cursor.fetchall()
        logging.info(f"Daily stats view created with {len(stats)} records")

        conn.commit()
        logging.info("Database test completed successfully")

    except Exception as e:
        logging.error(f"Error testing database: {e}")
        raise
    finally:
        conn.close()

if __name__ == "__main__":
    print("Initializing new database...")
    init_database()
    print("Testing database...")
    test_database()
    print("Database setup complete! You can now use the new database structure.") 