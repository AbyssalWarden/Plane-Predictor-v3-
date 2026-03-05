import sqlite3
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def clear_multipliers():
    """Clear all values from the multipliers_v2 table while preserving structure."""
    try:
        conn = sqlite3.connect('multiplier.db')
        cursor = conn.cursor()
        
        # First check if table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='multipliers_v2'")
        if not cursor.fetchone():
            logging.error("Table multipliers_v2 does not exist!")
            return False
        
        # Get count before deletion
        cursor.execute("SELECT COUNT(*) FROM multipliers_v2")
        count_before = cursor.fetchone()[0]
        
        # Delete all records
        cursor.execute("DELETE FROM multipliers_v2")
        
        # Reset the auto-increment counter
        cursor.execute("DELETE FROM sqlite_sequence WHERE name='multipliers_v2'")
        
        conn.commit()
        logging.info(f"Successfully cleared {count_before} records from multipliers_v2 table")
        return True
        
    except sqlite3.Error as e:
        logging.error(f"Database error: {e}")
        if 'conn' in locals():
            conn.rollback()
        return False
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        if 'conn' in locals():
            conn.rollback()
        return False
    finally:
        if 'conn' in locals():
            conn.close()

if __name__ == "__main__":
    print("WARNING: This will delete ALL records from the multipliers_v2 table!")
    print("The table structure will be preserved, but all data will be lost.")
    response = input("\nAre you sure you want to continue? (yes/no): ")
    if response.lower() == 'yes':
        if clear_multipliers():
            print("Successfully cleared all records from multipliers_v2 table!")
        else:
            print("Failed to clear records.")
    else:
        print("Operation cancelled.") 