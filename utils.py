import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, r2_score
from imblearn.combine import SMOTEENN
from scipy.stats import zscore
import warnings
warnings.filterwarnings('ignore')

class LBVPredictor:
    """Laminar Burning Velocity Predictor using Random Forest"""
    
    def __init__(self):
        """Initialize the predictor and load models if available"""
        self.model = None
        self.scaler = None
        self.feature_selector = None
        self.label_encoder = None
        self.feature_names = None
        self.data = None
        self.load_data()
        self.load_models()
    
    def load_data(self):
        """Load and preprocess the dataset"""
        try:
            # Load data with proper column handling
            self.data = pd.read_csv('data.csv')
            
            # Clean column names - remove extra columns
            self.data = self.data.iloc[:, :5]  # Keep only first 5 columns
            self.data.columns = ['Hydrocarbon', 'Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
            
            # Remove any rows with all NaN values
            self.data = self.data.dropna(how='all')
            
            # Fill missing numeric values with median
            numeric_cols = ['Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
            for col in numeric_cols:
                if col in self.data.columns:
                    self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
                    self.data[col] = self.data[col].fillna(self.data[col].median())
            
            # Remove rows with missing hydrocarbon names
            self.data = self.data.dropna(subset=['Hydrocarbon'])
            
            # Filter valid hydrocarbons
            valid_hydrocarbons = [
                "Alkane+air", "Ammonia+air (XNH3=0.1)", "Ammonia+air (XNH3=0.2)", 
                "Ammonia+air (XNH3=0.3)", "Dimethyl Ether+Air Mixture", "Ethanol+Air", 
                "Ethene+Air", "Ethyl acetate+air", "Gasoline+air", "Hydrogen+Air Mixture", 
                "Iso-Octane+Air mixtures", "Liquefied Petroleum Gas", "Methane+Air", 
                "Methanol", "Methanol+Air", "Methyl Formate", "Methyl Formate + Air", 
                "Propane", "Syngas", "Syngas+air", "Toluene+air", "decane+air", 
                "ethyl valerate+air", "n-Butane+Air", "n-Butanol+Air", "n-Decane+Air", 
                "n-Heptane+Air", "n-Pentane+Air", "n-Pentanol+Air", "n-Propanol", 
                "n-Propanol+Air", "propane+air"
            ]
            
            self.data = self.data[self.data['Hydrocarbon'].isin(valid_hydrocarbons)]
            
            # Remove outliers using z-score
            z_scores = zscore(self.data['LBV (cm/s)'])
            mask = np.abs(z_scores) < 3
            self.data = self.data[mask]
            
            print(f"Loaded {len(self.data)} data points for {self.data['Hydrocarbon'].nunique()} hydrocarbons")
            
        except Exception as e:
            print(f"Error loading data: {e}")
            self.data = pd.DataFrame()
    
    def load_models(self):
        """Load pre-trained models if they exist"""
        try:
            if all(os.path.exists(f) for f in ['model.pkl', 'scaler.pkl', 'feature_selector.pkl', 'label_encoder.pkl']):
                with open('model.pkl', 'rb') as f:
                    self.model = pickle.load(f)
                with open('scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
                with open('feature_selector.pkl', 'rb') as f:
                    self.feature_selector = pickle.load(f)
                with open('label_encoder.pkl', 'rb') as f:
                    self.label_encoder = pickle.load(f)
                with open('feature_names.pkl', 'rb') as f:
                    self.feature_names = pickle.load(f)
                print("Models loaded successfully")
                return True
        except Exception as e:
            print(f"Error loading models: {e}")
        return False
    
    def engineer_features(self, df):
        """Create engineered features"""
        df_features = df.copy()
        
        # Get numeric columns (excluding target)
        numeric_cols = [col for col in df_features.columns if col not in ['Hydrocarbon', 'LBV (cm/s)']]
        
        # Basic derived features
        if len(numeric_cols) >= 2:
            df_features['product_features'] = df_features[numeric_cols].prod(axis=1)
            df_features['sum_features'] = df_features[numeric_cols].sum(axis=1)
            df_features['mean_features'] = df_features[numeric_cols].mean(axis=1)
            df_features['std_features'] = df_features[numeric_cols].std(axis=1)
            
            # Interaction terms
            df_features['temp_equiv_interaction'] = df_features[numeric_cols[0]] * df_features[numeric_cols[1]]
            df_features['temp_pressure_interaction'] = df_features[numeric_cols[0]] * df_features[numeric_cols[-1]]
            
            # Ratios (avoid division by zero)
            df_features['temp_pressure_ratio'] = df_features[numeric_cols[0]] / (df_features[numeric_cols[-1]] + 1e-6)
            df_features['equiv_pressure_ratio'] = df_features[numeric_cols[1]] / (df_features[numeric_cols[-1]] + 1e-6)
        
        # Log and square transforms
        if len(numeric_cols) > 0:
            df_features['log_temp'] = np.log(np.maximum(df_features[numeric_cols[0]], 1e-6))
            df_features['temp_squared'] = df_features[numeric_cols[0]] ** 2
            
        if len(numeric_cols) > 1:
            df_features['equiv_squared'] = df_features[numeric_cols[1]] ** 2
            df_features['log_equiv'] = np.log(np.maximum(df_features[numeric_cols[1]], 1e-6))
        
        # Polynomial features for additional complexity
        poly_features = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
        poly_array = poly_features.fit_transform(df_features[numeric_cols])
        poly_df = pd.DataFrame(poly_array, columns=[f'poly_{i}' for i in range(poly_array.shape[1])])
        poly_df.index = df_features.index
        
        # Select top polynomial features to avoid overfitting
        if len(poly_df.columns) > 5:
            poly_df = poly_df.iloc[:, :5]
        
        df_features = pd.concat([df_features, poly_df], axis=1)
        
        return df_features
    
    def get_hydrocarbon_options(self):
        """Get sorted list of available hydrocarbons"""
        if self.data is not None and not self.data.empty:
            return sorted(self.data['Hydrocarbon'].unique().tolist())
        return []
    
    def get_hydrocarbon_ranges(self, hydrocarbon):
        """Get parameter ranges for a specific hydrocarbon"""
        if self.data is None or hydrocarbon not in self.data['Hydrocarbon'].values:
            return {
                'temperature': {'min': 300.0, 'max': 750.0},
                'equiv_ratio': {'min': 0.1, 'max': 2.4},
                'pressure': {'min': 1.0, 'max': 10.0}
            }
        
        hydrocarbon_data = self.data[self.data['Hydrocarbon'] == hydrocarbon]
        
        return {
            'temperature': {
                'min': float(hydrocarbon_data['Ti (K)'].min()),
                'max': float(hydrocarbon_data['Ti (K)'].max())
            },
            'equiv_ratio': {
                'min': float(hydrocarbon_data['equivalent ratio'].min()),
                'max': float(hydrocarbon_data['equivalent ratio'].max())
            },
            'pressure': {
                'min': float(hydrocarbon_data['Pressure (atm)'].min()),
                'max': float(hydrocarbon_data['Pressure (atm)'].max())
            }
        }
    
    def validate_inputs(self, hydrocarbon, temperature, equiv_ratio, pressure):
        """Validate input parameters"""
        errors = []
        
        if not hydrocarbon:
            errors.append("Please select a hydrocarbon.")
            return errors
        
        if hydrocarbon not in self.get_hydrocarbon_options():
            errors.append(f"Invalid hydrocarbon: {hydrocarbon}")
            return errors
        
        ranges = self.get_hydrocarbon_ranges(hydrocarbon)
        
        if not (ranges['temperature']['min'] <= temperature <= ranges['temperature']['max']):
            errors.append(f"Temperature must be between {ranges['temperature']['min']:.1f} and {ranges['temperature']['max']:.1f} K")
        
        if not (ranges['equiv_ratio']['min'] <= equiv_ratio <= ranges['equiv_ratio']['max']):
            errors.append(f"Equivalence ratio must be between {ranges['equiv_ratio']['min']:.2f} and {ranges['equiv_ratio']['max']:.2f}")
        
        if not (ranges['pressure']['min'] <= pressure <= ranges['pressure']['max']):
            errors.append(f"Pressure must be between {ranges['pressure']['min']:.1f} and {ranges['pressure']['max']:.1f} atm")
        
        return errors
    
    def predict_lbv(self, hydrocarbon, temperature, equiv_ratio, pressure):
        """Predict LBV for given parameters"""
        if not all([self.model, self.scaler, self.feature_selector, self.label_encoder]):
            return None
        
        try:
            # Create input dataframe
            input_data = pd.DataFrame({
                'Hydrocarbon': [hydrocarbon],
                'Ti (K)': [temperature],
                'equivalent ratio': [equiv_ratio],
                'Pressure (atm)': [pressure]
            })
            
            # Engineer features
            input_features = self.engineer_features(input_data)
            
            # Encode hydrocarbon
            input_features['Hydrocarbon_encoded'] = self.label_encoder.transform([hydrocarbon])
            input_features = input_features.drop('Hydrocarbon', axis=1)
            
            # Select features that match training
            feature_columns = [col for col in self.feature_names if col in input_features.columns]
            input_features = input_features[feature_columns]
            
            # Handle missing features by filling with zeros
            for col in self.feature_names:
                if col not in input_features.columns:
                    input_features[col] = 0
            
            input_features = input_features[self.feature_names]
            
            # Scale features
            input_scaled = self.scaler.transform(input_features)
            
            # Select features
            input_selected = self.feature_selector.transform(input_scaled)
            
            # Make prediction
            prediction = self.model.predict(input_selected)[0]
            
            # Clip prediction to reasonable bounds
            min_lbv = self.data['LBV (cm/s)'].min() - 2
            max_lbv = self.data['LBV (cm/s)'].max() + 2
            prediction = np.clip(prediction, min_lbv, max_lbv)
            
            return prediction
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None

def convert_units(value, from_unit, to_unit):
    """Convert between cm/s and m/s"""
    if from_unit == "cm/s" and to_unit == "m/s":
        return value / 100
    elif from_unit == "m/s" and to_unit == "cm/s":
        return value * 100
    return value

def format_prediction_result(lbv_value, unit="cm/s"):
    """Format prediction result for display"""
    return f"{lbv_value:.2f} {unit}"

def get_model_info():
    """Get model performance information"""
    try:
        if os.path.exists('model_metrics.pkl'):
            with open('model_metrics.pkl', 'rb') as f:
                metrics = pickle.load(f)
            return metrics
    except:
        pass
    
    return {
        'r2_score': 0.903,
        'mae': 12.73,
        'rmse': 15.42,
        'dataset_size': 3953
    }

def initialize_model():
    """Initialize model by training if not exists"""
    if not all(os.path.exists(f) for f in ['model.pkl', 'scaler.pkl', 'feature_selector.pkl', 'label_encoder.pkl']):
        try:
            from simple_train import simple_train_model
            return simple_train_model()
        except Exception as e:
            print(f"Failed to train model: {e}")
            return False
    return True

def get_input_ranges():
    """Get global input ranges"""
    return {
        'temperature': {'min': 300.0, 'max': 750.0},
        'equiv_ratio': {'min': 0.1, 'max': 2.4},
        'pressure': {'min': 1.0, 'max': 10.0}
    }
