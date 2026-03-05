import sqlite3
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def clear_database():
    """Completely wipe the database by dropping all tables."""
    try:
        conn = sqlite3.connect('multiplier.db')
        c = conn.cursor()
        
        # Disable foreign keys temporarily
        c.execute("PRAGMA foreign_keys = OFF")
        
        # Drop specific tables
        tables_to_drop = [
           
            'error_logs_v2',
            'extraction_batches_v2',
            'prediction_logs_v2',
            'multipliers_v2',
            'model_performance_v2',
            'daily_stats_v2'
            
        ]
        
        for table in tables_to_drop:
            try:
                c.execute(f"DROP TABLE IF EXISTS {table}")
                logging.info(f"Dropped table: {table}")
            except sqlite3.Error as e:
                logging.error(f"Error dropping {table}: {e}")
        
        # Drop views
        views_to_drop = [
            'daily_stats_v2'
        ]
        
        for view in views_to_drop:
            try:
                c.execute(f"DROP VIEW IF EXISTS {view}")
                logging.info(f"Dropped view: {view}")
            except sqlite3.Error as e:
                logging.error(f"Error dropping {view}: {e}")
        
        # Re-enable foreign keys
        c.execute("PRAGMA foreign_keys = ON")
        
        conn.commit()
        logging.info("All tables and views dropped successfully")
        
    except sqlite3.Error as e:
        logging.error(f"Error dropping tables: {e}")
        raise
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        raise
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    print("WARNING: This will drop all v2 tables and views from the database!")
    print("This will delete:")
    print("- multipliers_v2")
    response = input("\nAre you sure you want to continue? (yes/no): ")
    if response.lower() == 'yes':
        clear_database()
        print("All tables and views dropped successfully!")
    else:
        print("Operation cancelled.") 