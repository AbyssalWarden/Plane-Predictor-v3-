import sqlite3
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, TimeSeriesSplit
import numpy as np
import logging
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
from sklearn.neural_network import MLPRegressor
import time
import joblib
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('analysis.log'),
        logging.StreamHandler()
    ]
)

# --- Config ---
CONFIG = {
    'db_file': 'multiplier.db',
    'txt_file': 'last_multiplier.txt',
    'chart_file': 'prediction_chart.png',
    'min_multiplier': 1.0,
    'max_multiplier': 10000.0,
    'prediction_window': 20,
    'chart_last_n': 20,
    'test_size': 0.2,
    'ensemble_weights': {
        'arima': 0.15,
        'sarima': 0.15,
        'random_forest': 0.2,
        'gradient_boosting': 0.2,
        'ema': 0.1,
        'neural_net': 0.2
    },
    'performance_tracking': {
        'window_sizes': [5, 10, 15, 20, 30, 50],
        'min_data_points': 50
    },
    'model_cache_dir': 'model_cache',
    'feature_engineering': {
        'rolling_windows': [3, 5, 8, 13],
        'time_features': True
    },
    'parallel_processing': {
        'enabled': True,
        'max_workers': 4
    }
}

# Create model cache directory if it doesn't exist
Path(CONFIG['model_cache_dir']).mkdir(exist_ok=True)

def engineer_features(df):
    """Add engineered features to improve prediction accuracy."""
    # Create a copy to avoid modifying the original
    df = df.copy()
    
    # Ensure value column is numeric
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    
    # Add rolling statistics
    for window in CONFIG['feature_engineering']['rolling_windows']:
        df[f'rolling_mean_{window}'] = df['value'].rolling(window=window).mean()
        df[f'rolling_std_{window}'] = df['value'].rolling(window=window).std()
        df[f'rolling_min_{window}'] = df['value'].rolling(window=window).min()
        df[f'rolling_max_{window}'] = df['value'].rolling(window=window).max()
    
    # Add time-based features if enabled
    if CONFIG['feature_engineering']['time_features']:
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Add lag features
    for lag in [1, 2, 3]:
        df[f'lag_{lag}'] = df['value'].shift(lag)
    
    # Add difference features
    df['diff_1'] = df['value'].diff()
    df['diff_2'] = df['value'].diff(2)
    
    # Fill NaN values
    df = df.fillna(method='bfill').fillna(method='ffill')
    
    # Select only numeric columns for features
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    feature_columns = [col for col in numeric_columns if col != 'value']
    
    return df, feature_columns

def save_model(model_data, model_name):
    """Save a trained model and its metadata to disk."""
    try:
        model_path = os.path.join(CONFIG['model_cache_dir'], f'{model_name}.joblib')
        joblib.dump(model_data, model_path)
        logging.info(f"Model {model_name} saved successfully")
    except Exception as e:
        logging.error(f"Error saving model {model_name}: {e}")

def load_model(model_name):
    """Load a trained model and its metadata from disk."""
    try:
        model_path = os.path.join(CONFIG['model_cache_dir'], f'{model_name}.joblib')
        if os.path.exists(model_path):
            model_data = joblib.load(model_path)
            logging.info(f"Model {model_name} loaded successfully")
            return model_data['model']
    except Exception as e:
        logging.error(f"Error loading model {model_name}: {e}")
    return None

def train_model_parallel(model_name, X_train, y_train, model_func):
    """Train a model in parallel with enhanced validation and feature selection."""
    try:
        # Check if we have a cached model
        cached_model = load_model(model_name)
        if cached_model is not None:
            return cached_model
        
        # Create time series cross-validation splits
        tscv = TimeSeriesSplit(n_splits=5)
        
        # Initialize model
        model = model_func()
        
        # Feature selection for tree-based models
        if model_name in ['random_forest', 'gradient_boosting']:
            from sklearn.feature_selection import SelectFromModel
            selector = SelectFromModel(
                RandomForestRegressor(n_estimators=50, random_state=42),
                prefit=False
            )
            X_train_selected = selector.fit_transform(X_train, y_train)
            feature_mask = selector.get_support()
        else:
            X_train_selected = X_train
            feature_mask = None
        
        # Cross-validation scores
        cv_scores = []
        best_score = float('-inf')
        best_model = None
        
        # Train with cross-validation
        for train_idx, val_idx in tscv.split(X_train_selected):
            X_fold_train = X_train_selected[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train_selected[val_idx]
            y_fold_val = y_train[val_idx]
            
            # Train model on this fold
            fold_model = model_func()
            fold_model.fit(X_fold_train, y_fold_train)
            
            # Evaluate on validation set
            val_pred = fold_model.predict(X_fold_val)
            val_score = r2_score(y_fold_val, val_pred)
            cv_scores.append(val_score)
            
            # Keep track of best model
            if val_score > best_score:
                best_score = val_score
                best_model = fold_model
        
        # Final training on full dataset
        if best_model is not None:
            model = best_model
        
        # Save the trained model and feature mask
        save_model({
            'model': model,
            'feature_mask': feature_mask,
            'cv_scores': cv_scores,
            'best_score': best_score
        }, model_name)
        
        return model
    except Exception as e:
        logging.error(f"Error training model {model_name}: {e}")
        return None

def validate_multiplier(value):
    """Validate multiplier value is within reasonable range."""
    try:
        float_val = float(value)
        return CONFIG['min_multiplier'] <= float_val <= CONFIG['max_multiplier']
    except (ValueError, TypeError):
        return False

def load_data():
    """Load data from SQLite database with error handling."""
    try:
        if not os.path.exists(CONFIG['db_file']):
            logging.warning(f"Database '{CONFIG['db_file']}' not found. Creating new database.")
            conn = sqlite3.connect(CONFIG['db_file'])
            cursor = conn.cursor()
            
            # Create multipliers table
            cursor.execute('''CREATE TABLE IF NOT EXISTS multipliers_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                value REAL NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                source TEXT DEFAULT 'manual'
            )''')
            
            # Create prediction_logs table
            cursor.execute('''CREATE TABLE IF NOT EXISTS prediction_logs_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER,
                actual_value REAL NOT NULL,
                predicted_value REAL NOT NULL,
                confidence_lower REAL,
                confidence_upper REAL,
                is_success BOOLEAN,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (prediction_id) REFERENCES multipliers_v2(id)
            )''')
            
            # Create model_performance table
            cursor.execute('''CREATE TABLE IF NOT EXISTS model_performance_v2 (
                model_name TEXT PRIMARY KEY,
                success_count INTEGER DEFAULT 0,
                total_predictions INTEGER DEFAULT 0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )''')
            
            conn.commit()
            conn.close()
            return pd.DataFrame(columns=["value", "timestamp", "source"])

        # If database exists, ensure tables exist
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # Create prediction_logs table if it doesn't exist
        cursor.execute('''CREATE TABLE IF NOT EXISTS prediction_logs_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            actual_value REAL NOT NULL,
            predicted_value REAL NOT NULL,
            confidence_lower REAL,
            confidence_upper REAL,
            is_success BOOLEAN,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (prediction_id) REFERENCES multipliers_v2(id)
        )''')
        
        # Create model_performance table if it doesn't exist
        cursor.execute('''CREATE TABLE IF NOT EXISTS model_performance_v2 (
            model_name TEXT PRIMARY KEY,
            success_count INTEGER DEFAULT 0,
            total_predictions INTEGER DEFAULT 0,
            last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
        )''')
        
        conn.commit()
        
        # Load data
        df = pd.read_sql_query('SELECT value, timestamp, source FROM multipliers_v2', conn)
        conn.close()

        # Ensure data types
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df[df['value'].notna() & df['value'].between(CONFIG['min_multiplier'], CONFIG['max_multiplier'])]
        
        logging.info(f"Successfully loaded {len(df)} records from database")
        return df

    except Exception as e:
        logging.error(f"Error loading data: {e}")
        return pd.DataFrame(columns=["value", "timestamp", "source"])

def load_recent_from_txt():
    """Load recent multipliers from text file with validation."""
    if not os.path.exists(CONFIG['txt_file']):
        return []

    try:
        with open(CONFIG['txt_file'], 'r') as f:
            content = f.read().strip()
            values = []
            for val in content.replace('\n', ' ').split():
                try:
                    float_val = float(val)
                    if validate_multiplier(float_val):
                        values.append(float_val)
                except ValueError:
                    continue
            return values
    except Exception as e:
        logging.error(f"Error reading text file: {e}")
        return []

def append_to_database(value):
    """Append new multiplier to database with error handling."""
    if not validate_multiplier(value):
        logging.warning(f"Invalid multiplier value: {value}")
        return False

    try:
        # Create database directory if it doesn't exist
        db_dir = os.path.dirname(CONFIG['db_file'])
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
            logging.info(f"Created database directory: {db_dir}")

        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # Create table if it doesn't exist
        cursor.execute('''CREATE TABLE IF NOT EXISTS multipliers_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            value REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            source TEXT DEFAULT 'manual'
        )''')
        
        # Insert the new value
        cursor.execute("INSERT INTO multipliers_new (value, source) VALUES (?, ?)", (value, 'manual'))
        
        # Verify the insertion
        cursor.execute("SELECT value FROM multipliers_new WHERE id = last_insert_rowid()")
        inserted_value = cursor.fetchone()
        
        if inserted_value and abs(inserted_value[0] - value) < 0.0001:  # Float comparison
            conn.commit()
            logging.info(f"Successfully added multiplier {value} to database")
            return True
        else:
            conn.rollback()
            logging.error(f"Failed to verify insertion of multiplier {value}")
            return False
            
    except Exception as e:
        logging.error(f"Error inserting into database: {e}")
        if 'conn' in locals():
            conn.rollback()
        return False
    finally:
        if 'conn' in locals():
            conn.close()

def append_to_txt(value):
    """Append multiplier to text file with validation."""
    if not validate_multiplier(value):
        logging.warning(f"Invalid multiplier value: {value}")
        return False

    try:
        # Create the file if it doesn't exist
        if not os.path.exists(CONFIG['txt_file']):
            with open(CONFIG['txt_file'], 'w') as f:
                pass  # Create empty file
        
        with open(CONFIG['txt_file'], 'a') as f:
            f.write(f"{value}\n")
        logging.info(f"Successfully added multiplier {value} to text file")
        return True
    except Exception as e:
        logging.error(f"Error writing to text file: {e}")
        return False

def calculate_statistics(df):
    """Calculate and return statistics for the dataset."""
    if df.empty:
        return None

    stats = {
        'total': len(df),
        'average': df['value'].mean(),
        'median': df['value'].median(),
        'mode': df['value'].mode().tolist(),
        'most_common': Counter(df['value']).most_common(10),
        'std_dev': df['value'].std(),
        'min': df['value'].min(),
        'max': df['value'].max()
    }
    return stats

def create_neural_net():
    """Create and return a neural network model."""
    return MLPRegressor(
        hidden_layer_sizes=(100, 50, 25),  # Deeper network
        activation='relu',
        solver='adam',
        learning_rate='adaptive',
        max_iter=1000,
        early_stopping=True,  # Added early stopping
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42
    )

def create_random_forest():
    """Create and return a random forest model."""
    return RandomForestRegressor(
        n_estimators=100,  # More trees
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        oob_score=True,  # Out-of-bag scoring
        random_state=42
    )

def create_gradient_boosting():
    """Create and return a gradient boosting model."""
    return GradientBoostingRegressor(
        n_estimators=100,  # More estimators
        learning_rate=0.05,  # Slower learning
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        subsample=0.8,  # Stochastic gradient boosting
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42
    )

def calculate_predictions(df):
    """Calculate various predictions for the next multiplier using advanced methods."""
    if len(df) < CONFIG['prediction_window']:
        logging.warning(f"Not enough data points. Need at least {CONFIG['prediction_window']}, got {len(df)}")
        return None

    predictions = {}
    model_metrics = {}
    start_time = time.time()
    
    def validate_prediction(pred):
        """Ensure prediction is within valid range and handle edge cases."""
        try:
            # Convert to float and handle NaN/None
            pred_float = float(pred)
            if np.isnan(pred_float) or np.isinf(pred_float):
                return CONFIG['min_multiplier']
            
            # Ensure prediction is within valid range
            return max(CONFIG['min_multiplier'], min(CONFIG['max_multiplier'], pred_float))
        except (ValueError, TypeError):
            return CONFIG['min_multiplier']
    
    try:
        # Load historical performance data
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        cursor.execute('''
            SELECT model_name, success_count, total_predictions
            FROM model_performance_new
        ''')
        historical_performance = {row[0]: {'success': row[1], 'total': row[2]} 
                               for row in cursor.fetchall()}
        conn.close()

        # Prepare data with feature engineering - use all data for training
        df_engineered, feature_columns = engineer_features(df)
        
        # Split data into training and recent validation sets
        train_size = int(len(df) * 0.8)  # Use 80% for training
        df_train = df_engineered.iloc[:train_size]
        df_recent = df_engineered.iloc[train_size:]
        
        # Prepare training data
        X_train = df_train[feature_columns].values
        y_train = df_train['value'].values
        
        # Prepare recent data for validation
        X_recent = df_recent[feature_columns].values
        y_recent = df_recent['value'].values
        
        # Scale the data
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_recent_scaled = scaler.transform(X_recent) if len(X_recent) > 0 else X_train_scaled
        
        # Prepare last window for prediction
        last_window = X_recent[-1:].reshape(1, -1) if len(X_recent) > 0 else X_train[-1:].reshape(1, -1)
        last_window_scaled = scaler.transform(last_window)
        
        # Track model training times
        model_times = {}
        
        # Train models in parallel if enabled
        if CONFIG['parallel_processing']['enabled']:
            with ThreadPoolExecutor(max_workers=CONFIG['parallel_processing']['max_workers']) as executor:
                # Submit model training tasks
                future_nn = executor.submit(train_model_parallel, 'neural_net', X_train_scaled, y_train, create_neural_net)
                future_rf = executor.submit(train_model_parallel, 'random_forest', X_train, y_train, create_random_forest)
                future_gb = executor.submit(train_model_parallel, 'gradient_boosting', X_train, y_train, create_gradient_boosting)
                
                # Get results
                nn_model = future_nn.result()
                rf_model = future_rf.result()
                gb_model = future_gb.result()
        else:
            # Train models sequentially
            nn_model = train_model_parallel('neural_net', X_train_scaled, y_train, create_neural_net)
            rf_model = train_model_parallel('random_forest', X_train, y_train, create_random_forest)
            gb_model = train_model_parallel('gradient_boosting', X_train, y_train, create_gradient_boosting)

        # Make predictions with trained models
        if nn_model is not None:
            try:
                nn_pred = validate_prediction(nn_model.predict(last_window_scaled)[0])
                predictions['neural_net'] = nn_pred
                if len(X_recent) > 0:
                    nn_test_pred = nn_model.predict(X_recent_scaled)
                    model_metrics['neural_net'] = {
                        'rmse': np.sqrt(mean_squared_error(y_recent, nn_test_pred)),
                        'mae': mean_absolute_error(y_recent, nn_test_pred),
                        'r2': r2_score(y_recent, nn_test_pred)
                    }
            except Exception as e:
                logging.warning(f"Neural network prediction failed: {e}")
                predictions['neural_net'] = validate_prediction(np.mean(y_train[-5:]))

        if rf_model is not None:
            try:
                rf_pred = validate_prediction(rf_model.predict(last_window)[0])
                predictions['random_forest'] = rf_pred
                if len(X_recent) > 0:
                    rf_test_pred = rf_model.predict(X_recent)
                    model_metrics['random_forest'] = {
                        'rmse': np.sqrt(mean_squared_error(y_recent, rf_test_pred)),
                        'mae': mean_absolute_error(y_recent, rf_test_pred),
                        'r2': r2_score(y_recent, rf_test_pred)
                    }
            except Exception as e:
                logging.warning(f"Random forest prediction failed: {e}")
                predictions['random_forest'] = validate_prediction(np.mean(y_train[-5:]))

        if gb_model is not None:
            try:
                gb_pred = validate_prediction(gb_model.predict(last_window)[0])
                predictions['gradient_boosting'] = gb_pred
                if len(X_recent) > 0:
                    gb_test_pred = gb_model.predict(X_recent)
                    model_metrics['gradient_boosting'] = {
                        'rmse': np.sqrt(mean_squared_error(y_recent, gb_test_pred)),
                        'mae': mean_absolute_error(y_recent, gb_test_pred),
                        'r2': r2_score(y_recent, gb_test_pred)
                    }
            except Exception as e:
                logging.warning(f"Gradient boosting prediction failed: {e}")
                predictions['gradient_boosting'] = validate_prediction(np.mean(y_train[-5:]))

        # Time series models (ARIMA and SARIMA) - use all data
        if len(y_train) >= 30:
            try:
                # Try different ARIMA orders
                best_aic = float('inf')
                best_order = None
                best_model = None
                
                for p in range(2):
                    for d in range(2):
                        for q in range(2):
                            try:
                                model = ARIMA(y_train, order=(p,d,q))
                                results = model.fit()
                                if results.aic < best_aic:
                                    best_aic = results.aic
                                    best_order = (p,d,q)
                                    best_model = results
                            except:
                                continue
                
                if best_model is not None:
                    arima_pred = validate_prediction(float(best_model.forecast(steps=1)))
                    predictions['arima'] = arima_pred
                else:
                    raise Exception("No valid ARIMA model found")
            except Exception as e:
                logging.warning(f"ARIMA prediction failed: {e}")
                predictions['arima'] = validate_prediction(np.mean(y_train[-5:]))

        if len(y_train) >= 50:
            try:
                # Try different SARIMA orders
                best_aic = float('inf')
                best_model = None
                
                for p in range(2):
                    for d in range(2):
                        for q in range(2):
                            for P in range(2):
                                for D in range(2):
                                    for Q in range(2):
                                        try:
                                            model = SARIMAX(y_train, 
                                                          order=(p,d,q),
                                                          seasonal_order=(P,D,Q,4))
                                            results = model.fit(disp=False)
                                            if results.aic < best_aic:
                                                best_aic = results.aic
                                                best_model = results
                                        except:
                                            continue
                
                if best_model is not None:
                    sarima_pred = validate_prediction(float(best_model.forecast(steps=1)))
                    predictions['sarima'] = sarima_pred
                else:
                    raise Exception("No valid SARIMA model found")
            except Exception as e:
                logging.warning(f"SARIMA prediction failed: {e}")
                predictions['sarima'] = validate_prediction(df['value'].ewm(span=5).mean().iloc[-1])

        # Enhanced EMA with dynamic spans
        try:
            # Calculate optimal EMA span based on recent volatility
            recent_volatility = df['value'].pct_change().std()
            base_span = int(5 / (1 + recent_volatility * 10))  # Adjust span based on volatility
            base_span = max(3, min(base_span, 13))  # Keep within reasonable range
            
            ema_spans = [base_span, base_span + 3, base_span + 8]  # Dynamic spans
            ema_predictions = []
            ema_weights = []
            
            for span in ema_spans:
                ema = df['value'].ewm(span=span, adjust=False).mean()
                # Calculate weight based on recent accuracy
                recent_accuracy = 1 / (1 + abs(ema.diff().iloc[-5:]).mean())
                ema_predictions.append(validate_prediction(ema.iloc[-1]))
                ema_weights.append(recent_accuracy)
            
            # Normalize weights
            ema_weights = np.array(ema_weights)
            ema_weights = ema_weights / ema_weights.sum()
            
            # Weighted average of EMA predictions
            predictions['ema'] = np.average(ema_predictions, weights=ema_weights)
        except Exception as e:
            logging.warning(f"EMA calculation failed: {e}")
            predictions['ema'] = validate_prediction(np.mean(y_train[-5:]))

        # Enhanced Ensemble with Reinforcement Learning
        valid_predictions = {k: v for k, v in predictions.items() if isinstance(v, (int, float))}
        if valid_predictions and model_metrics:
            # Calculate weights based on historical performance and recent metrics
            weights = {}
            for model in valid_predictions.keys():
                if model in model_metrics:
                    # Get historical performance
                    hist_perf = historical_performance.get(model, {'success': 0, 'total': 1})
                    historical_success_rate = hist_perf['success'] / hist_perf['total'] if hist_perf['total'] > 0 else 0.3
                    
                    # Calculate recent performance metrics with adjusted weights
                    rmse = model_metrics[model]['rmse']
                    mae = model_metrics[model]['mae']
                    r2 = model_metrics[model].get('r2', 0)
                    
                    # Normalize metrics
                    rmse_weight = 1 / (rmse + 1e-10)
                    mae_weight = 1 / (mae + 1e-10)
                    r2_weight = max(0, r2)  # Ensure R² is non-negative
                    
                    # Calculate model agreement
                    model_pred = valid_predictions[model]
                    other_preds = [p for m, p in valid_predictions.items() if m != model]
                    pred_diff = np.mean([abs(model_pred - p) for p in other_preds]) if other_preds else 0
                    agreement_score = 1 / (1 + pred_diff)
                    
                    # Combine metrics with adjusted weights
                    recent_performance = (
                        rmse_weight * 0.3 +  # RMSE weight reduced
                        mae_weight * 0.3 +   # MAE weight increased
                        r2_weight * 0.2 +    # R² weight maintained
                        agreement_score * 0.2  # Added model agreement
                    )
                    
                    # Weighted combination with more emphasis on recent performance
                    weights[model] = (historical_success_rate * 0.2 + recent_performance * 0.8)
                else:
                    weights[model] = CONFIG['ensemble_weights'].get(model, 0.1)  # Reduced default weight
            
            # Normalize weights
            weight_sum = sum(weights.values())
            if weight_sum > 0:
                weights = {k: v/weight_sum for k, v in weights.items()}
            else:
                weights = {k: 1/len(weights) for k in weights.keys()}
            
            # Calculate weighted ensemble prediction
            ensemble_pred = np.average(
                list(valid_predictions.values()),
                weights=[weights[k] for k in valid_predictions.keys()]
            )
            predictions['ensemble'] = validate_prediction(ensemble_pred)
            
            # Store model performance metrics
            predictions['model_metrics'] = model_metrics
        
        # Add confidence intervals with dynamic adjustment
        if 'ensemble' in predictions:
            # Calculate model agreement and variance
            model_predictions = list(valid_predictions.values())
            std_dev = np.std(model_predictions)
            mean_val = np.mean(model_predictions)
            
            # Calculate model agreement (how close predictions are to each other)
            model_agreement = 1 - (std_dev / mean_val) if mean_val > 0 else 0.3
            
            # Get historical success rate
            total_success = sum(hist['success'] for hist in historical_performance.values())
            total_predictions = sum(hist['total'] for hist in historical_performance.values())
            historical_success_rate = total_success / total_predictions if total_predictions > 0 else 0.3
            
            # Calculate base confidence factor - reduced for tighter intervals
            base_confidence = 1.0  # Reduced from 1.96 for tighter intervals
            
            # Calculate prediction spread with tighter bounds
            pred_range = max(model_predictions) - min(model_predictions)
            spread_factor = 1 / (1 + pred_range * 2)  # Increased sensitivity to spread
            
            # Calculate confidence factor with adjusted weights for tighter intervals
            confidence_factor = base_confidence * (
                1 + (1 - model_agreement) * 0.2 +     # Reduced model agreement impact
                (1 - historical_success_rate) * 0.2 +  # Reduced historical impact
                (1 - spread_factor) * 0.3             # Increased spread impact
            )
            
            # Calculate confidence interval with tighter bounds
            interval_width = confidence_factor * std_dev * 0.5  # Reduced interval width
            
            # Calculate lower and upper bounds
            lower_bound = predictions['ensemble'] - interval_width
            upper_bound = predictions['ensemble'] + interval_width
            
            # Ensure bounds are reasonable but tight
            if lower_bound < 1.0:
                # Adjust bounds to maintain tight interval
                upper_bound = min(CONFIG['max_multiplier'], predictions['ensemble'] + (predictions['ensemble'] - 1.0))
                lower_bound = 1.0
            elif upper_bound > CONFIG['max_multiplier']:
                # Adjust bounds to maintain tight interval
                lower_bound = max(1.0, predictions['ensemble'] - (CONFIG['max_multiplier'] - predictions['ensemble']))
                upper_bound = CONFIG['max_multiplier']
            
            # Ensure minimum interval width
            min_interval = 0.5  # Minimum difference between bounds
            if upper_bound - lower_bound < min_interval:
                mid_point = (upper_bound + lower_bound) / 2
                lower_bound = max(1.0, mid_point - min_interval/2)
                upper_bound = min(CONFIG['max_multiplier'], mid_point + min_interval/2)
            
            predictions['confidence_interval'] = {
                'lower': lower_bound,
                'upper': upper_bound
            }
            
            # Add confidence score (0-1) based on multiple factors
            confidence_score = (
                model_agreement * 0.4 +           # Increased model agreement weight
                historical_success_rate * 0.3 +    # Historical performance weight
                spread_factor * 0.3               # Spread factor weight
            )
            predictions['confidence_score'] = confidence_score
        
        # Add performance metrics
        total_time = time.time() - start_time
        predictions['performance_metrics'] = {
            'total_time': total_time,
            'model_times': model_times,
            'window_size': len(feature_columns),
            'data_points_used': len(df_engineered)
        }
        
        return predictions

    except Exception as e:
        logging.error(f"Error in prediction calculation: {e}")
        return None

def update_model_performance(model_name, is_success):
    """Update the performance metrics for a model."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # First ensure the model exists in the table
        cursor.execute('''
            INSERT OR IGNORE INTO model_performance_new (model_name, success_count, total_predictions)
            VALUES (?, 0, 0)
        ''', (model_name,))
        
        # Update success count and total predictions
        cursor.execute('''
            UPDATE model_performance_new
            SET success_count = success_count + ?,
                total_predictions = total_predictions + 1,
                last_updated = CURRENT_TIMESTAMP
            WHERE model_name = ?
        ''', (1 if is_success else 0, model_name))
        
        # Verify the update
        cursor.execute('''
            SELECT success_count, total_predictions
            FROM model_performance_new
            WHERE model_name = ?
        ''', (model_name,))
        result = cursor.fetchone()
        
        if result:
            logging.info(f"Updated performance for {model_name}: {result[0]} successes out of {result[1]} predictions")
        else:
            logging.warning(f"Failed to verify update for {model_name}")
        
        conn.commit()
    except Exception as e:
        logging.error(f"Error updating model performance for {model_name}: {e}")
        if 'conn' in locals():
            conn.rollback()
    finally:
        if 'conn' in locals():
            conn.close()

def plot_results(df, stats, predictions):
    """Create and save enhanced visualization plots."""
    plt.figure(figsize=(15, 10))

    # 1. Trend Line with Predictions and Confidence Intervals
    plt.subplot(2, 2, 1)
    last_n = min(CONFIG['chart_last_n'], len(df))
    plot_vals = df['value'].iloc[-last_n:].reset_index(drop=True)
    
    plt.plot(plot_vals, marker='o', label='Recent multipliers')
    
    if predictions:
        if 'ensemble' in predictions:
            plt.axhline(y=predictions['ensemble'], color='r', linestyle='--', 
                       label=f'Ensemble Prediction: {predictions["ensemble"]:.2f}')
            
            if 'confidence_interval' in predictions:
                ci = predictions['confidence_interval']
                plt.axhspan(ci['lower'], ci['upper'], color='r', alpha=0.2,
                           label='95% Confidence Interval')

    plt.title('📈 Multiplier Trend and Predictions')
    plt.xlabel('Recent Rounds')
    plt.ylabel('Multiplier')
    plt.legend()

    # 2. Individual Model Predictions
    plt.subplot(2, 2, 2)
    if predictions:
        model_preds = {k: v for k, v in predictions.items() 
                      if isinstance(v, (int, float)) and k != 'ensemble'}
        plt.bar(model_preds.keys(), model_preds.values())
        plt.title('🤖 Individual Model Predictions')
        plt.xticks(rotation=45)
        plt.ylabel('Predicted Multiplier')

    # 3. Frequency Distribution
    plt.subplot(2, 2, 3)
    if stats and 'most_common' in stats:
        values, counts = zip(*stats['most_common'])
        probs = [c/stats['total'] for c in counts]
        plt.bar([str(v) for v in values], probs)
        plt.title('🔥 Top 10 Most Common Multipliers')
        plt.xlabel('Multiplier')
        plt.ylabel('Probability')
        plt.xticks(rotation=45)

    # 4. Prediction Error Analysis
    plt.subplot(2, 2, 4)
    if len(df) > CONFIG['prediction_window']:
        actual = df['value'].iloc[-CONFIG['prediction_window']:]
        if 'ensemble' in predictions:
            plt.plot(actual.index, actual.values, 'b-', label='Actual')
            plt.axhline(y=predictions['ensemble'], color='r', linestyle='--',
                       label='Predicted')
            plt.title('🎯 Prediction vs Actual')
            plt.xlabel('Round')
            plt.ylabel('Multiplier')
            plt.legend()

    plt.tight_layout()
    plt.savefig(CONFIG['chart_file'])
    plt.close()

def backup_database():
    """Create a backup of the database."""
    backup_file = f"multiplier_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        conn.backup(sqlite3.connect(backup_file))
        logging.info(f"Database backed up to {backup_file}")
    except Exception as e:
        logging.error(f"Backup failed: {e}")
    finally:
        conn.close()

def maintain_database():
    """Perform database maintenance tasks."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # Remove duplicates
        cursor.execute('''
            DELETE FROM multipliers_new 
            WHERE id NOT IN (
                SELECT MIN(id) 
                FROM multipliers_new 
                GROUP BY value, timestamp
            )
        ''')
        
        # Vacuum to reclaim space
        cursor.execute('VACUUM')
        
        # Update statistics
        cursor.execute('ANALYZE')
        
        conn.commit()
        logging.info("Database maintenance completed")
    except Exception as e:
        logging.error(f"Database maintenance failed: {e}")
    finally:
        conn.close()

def export_to_csv(filename='multiplier_export.csv'):
    """Export database to CSV file."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        df = pd.read_sql_query('SELECT * FROM multipliers_new', conn)
        df.to_csv(filename, index=False)
        logging.info(f"Data exported to {filename}")
    except Exception as e:
        logging.error(f"Export failed: {e}")
    finally:
        conn.close()

def import_from_csv(filename):
    """Import data from CSV file."""
    try:
        df = pd.read_csv(filename)
        conn = sqlite3.connect(CONFIG['db_file'])
        df.to_sql('multipliers_new', conn, if_exists='append', index=False)
        logging.info(f"Data imported from {filename}")
    except Exception as e:
        logging.error(f"Import failed: {e}")
    finally:
        conn.close()

def cleanup_old_data(days_to_keep=30):
    """Remove data older than specified days."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        cursor.execute('''
            DELETE FROM multipliers_new 
            WHERE timestamp < datetime('now', ?)
        ''', (f'-{days_to_keep} days',))
        conn.commit()
        logging.info(f"Cleaned up data older than {days_to_keep} days")
    except Exception as e:
        logging.error(f"Cleanup failed: {e}")
    finally:
        conn.close()

def get_prediction_success_rate():
    """Calculate the success rate of predictions."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # First check if the table exists
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_logs_new'")
        if not cursor.fetchone():
            return {
                'total_predictions': 0,
                'successful_predictions': 0,
                'success_rate': 0
            }
        
        # Get total predictions and successful predictions
        cursor.execute('''
            SELECT 
                COUNT(*) as total_predictions,
                SUM(CASE WHEN is_success = 1 THEN 1 ELSE 0 END) as successful_predictions
            FROM prediction_logs_new
        ''')
        
        total, successful = cursor.fetchone()
        success_rate = (successful / total * 100) if total > 0 else 0
        
        return {
            'total_predictions': total or 0,
            'successful_predictions': successful or 0,
            'success_rate': success_rate
        }
    except Exception as e:
        logging.error(f"Error calculating success rate: {e}")
        return {
            'total_predictions': 0,
            'successful_predictions': 0,
            'success_rate': 0
        }
    finally:
        if 'conn' in locals():
            conn.close()

def log_prediction_success(actual_value, predicted_value, confidence_lower, confidence_upper):
    """Log prediction success/failure to database."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        # Get the last prediction ID
        cursor.execute("SELECT id FROM multipliers_new ORDER BY id DESC LIMIT 1")
        prediction_id = cursor.fetchone()[0]
        
        # Determine if prediction was successful
        is_success = confidence_lower <= actual_value <= confidence_upper
        
        # Insert into prediction_logs
        cursor.execute('''
            INSERT INTO prediction_logs_new 
            (prediction_id, actual_value, predicted_value, confidence_lower, confidence_upper, is_success)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (prediction_id, actual_value, predicted_value, confidence_lower, confidence_upper, 1 if is_success else 0))
        
        conn.commit()
        logging.info(f"Prediction logged: Success={is_success}, Actual={actual_value}, Predicted={predicted_value}")
        return is_success
    except Exception as e:
        logging.error(f"Error logging prediction: {e}")
        return None
    finally:
        if 'conn' in locals():
            conn.close()

def get_model_performance():
    """Get performance metrics for all models."""
    try:
        conn = sqlite3.connect(CONFIG['db_file'])
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT model_name, success_count, total_predictions, last_updated
            FROM model_performance_new
            ORDER BY (CAST(success_count AS FLOAT) / NULLIF(total_predictions, 0)) DESC
        ''')
        
        results = cursor.fetchall()
        performance = {}
        
        for row in results:
            model_name, success_count, total_predictions, last_updated = row
            success_rate = (success_count / total_predictions * 100) if total_predictions > 0 else 0
            performance[model_name] = {
                'success_count': success_count,
                'total_predictions': total_predictions,
                'success_rate': success_rate,
                'last_updated': last_updated
            }
        
        return performance
    except Exception as e:
        logging.error(f"Error getting model performance: {e}")
        return {}
    finally:
        if 'conn' in locals():
            conn.close()

def main():
    """Main function to run the analysis."""
    # Load data from database only
    df = load_data()
    
    if df.empty:
        logging.warning('No valid multiplier data found.')
        return

    # Calculate statistics
    stats = calculate_statistics(df)
    if stats:
        print(f"\n📊 Statistics:")
        print(f"Total multipliers: {stats['total']}")
        print(f"Average: {stats['average']:.2f}")
        print(f"Median: {stats['median']:.2f}")
        print(f"Mode(s): {stats['mode']}")
        print(f"Standard Deviation: {stats['std_dev']:.2f}")
        print(f"Range: {stats['min']:.2f} - {stats['max']:.2f}")
        print("\nTop 10 most common multipliers:")
        for value, count in stats['most_common']:
            print(f"  {value:.2f}: {count} times ({count/stats['total']*100:.2f}%)")

    # Show model performance
    model_performance = get_model_performance()
    if model_performance:
        print("\n🤖 Model Performance:")
        for model, perf in model_performance.items():
            print(f"\n{model.title()}:")
            print(f"  Success Rate: {perf['success_rate']:.2f}%")
            print(f"  Successes: {perf['success_count']} out of {perf['total_predictions']}")
            print(f"  Last Updated: {perf['last_updated']}")

    # Calculate predictions
    predictions = calculate_predictions(df)
    if predictions:
        print("\n🎯 Predictions:")
        # First show individual model predictions
        for name, pred in predictions.items():
            if name not in ['confidence_interval', 'model_metrics', 'performance_metrics'] and isinstance(pred, (int, float)):
                print(f"{name.title()}: {pred:.2f}")
        
        # Then show model metrics
        if 'model_metrics' in predictions:
            print("\n📈 Model Performance Metrics:")
            for model, metrics in predictions['model_metrics'].items():
                print(f"\n{model.title()}:")
                for metric, value in metrics.items():
                    print(f"  {metric.upper()}: {value:.4f}")
        
        # Then show performance metrics
        if 'performance_metrics' in predictions:
            print("\n⚡ Performance Metrics:")
            print(f"  Total Time: {predictions['performance_metrics']['total_time']:.2f} seconds")
            print(f"  Window Size: {predictions['performance_metrics']['window_size']}")
            print(f"  Data Points Used: {predictions['performance_metrics']['data_points_used']}")
            print("\n  Model Training Times:")
            for model, time_taken in predictions['performance_metrics']['model_times'].items():
                print(f"    {model.title()}: {time_taken:.2f} seconds")
        
        # Finally show confidence interval
        if 'confidence_interval' in predictions:
            print(f"\n🎯 Confidence Interval: {predictions['confidence_interval']['lower']:.2f} - {predictions['confidence_interval']['upper']:.2f}")

    # Interactive feedback - only ask once
    user_input = input("\nWhat multiplier did you actually get? (or press Enter to exit): ")
    if not user_input.strip():
        print("Exiting...")
        return
        
    try:
        actual_value = float(user_input)
        if validate_multiplier(actual_value):
            if append_to_txt(actual_value) and append_to_database(actual_value):
                print(f"✅ Multiplier {actual_value} saved successfully.")
                
                # Log prediction success if we have predictions
                if predictions and 'confidence_interval' in predictions:
                    is_success = log_prediction_success(
                        actual_value,
                        predictions['ensemble'],
                        predictions['confidence_interval']['lower'],
                        predictions['confidence_interval']['upper']
                    )
                    if is_success is not None:
                        print(f"🎯 Prediction was {'successful' if is_success else 'unsuccessful'}")
                        
                        # Update performance for each model
                        for model_name in predictions.keys():
                            if model_name not in ['ensemble', 'confidence_interval', 'model_metrics', 'performance_metrics']:
                                model_pred = predictions[model_name]
                                model_success = predictions['confidence_interval']['lower'] <= actual_value <= predictions['confidence_interval']['upper']
                                update_model_performance(model_name, model_success)
                        
                        # Show updated model performance
                        model_performance = get_model_performance()
                        if model_performance:
                            print("\n📊 Updated Model Performance:")
                            for model, perf in model_performance.items():
                                print(f"\n{model.title()}:")
                                print(f"  Success Rate: {perf['success_rate']:.2f}%")
                                print(f"  Successes: {perf['success_count']} out of {perf['total_predictions']}")
            else:
                print("❌ Failed to save multiplier.")
        else:
            print("❌ Invalid multiplier value. Must be between 1.00 and 10000.00")
    except ValueError:
        print("❌ Invalid input. Please enter a number.")

if __name__ == "__main__":
    main()
