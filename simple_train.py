import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

def simple_train_model():
    """Simplified model training to get the app working"""
    
    print("Starting simplified model training...")
    
    try:
        # Load data
        df = pd.read_csv('data.csv')
        df = df.iloc[:, :5]  # Keep only first 5 columns
        df.columns = ['Hydrocarbon', 'Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
        
        # Clean data
        df = df.dropna(how='all')
        numeric_cols = ['Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
        
        df = df.dropna(subset=['Hydrocarbon'])
        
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
        
        df = df[df['Hydrocarbon'].isin(valid_hydrocarbons)]
        print(f"Dataset: {len(df)} samples with {df['Hydrocarbon'].nunique()} hydrocarbons")
        
        # Remove extreme outliers
        Q1 = df['LBV (cm/s)'].quantile(0.25)
        Q3 = df['LBV (cm/s)'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 3 * IQR
        upper_bound = Q3 + 3 * IQR
        df = df[(df['LBV (cm/s)'] >= lower_bound) & (df['LBV (cm/s)'] <= upper_bound)]
        print(f"After outlier removal: {len(df)} samples")
        
        # Simple feature engineering
        numeric_features = ['Ti (K)', 'equivalent ratio', 'Pressure (atm)']
        
        # Add basic interaction features
        df['temp_equiv_interaction'] = df['Ti (K)'] * df['equivalent ratio']
        df['temp_pressure_ratio'] = df['Ti (K)'] / (df['Pressure (atm)'] + 1e-6)
        df['equiv_squared'] = df['equivalent ratio'] ** 2
        df['log_temp'] = np.log(df['Ti (K)'])
        
        # Encode hydrocarbon
        label_encoder = LabelEncoder()
        df['Hydrocarbon_encoded'] = label_encoder.fit_transform(df['Hydrocarbon'])
        
        # Prepare features
        feature_cols = numeric_features + ['temp_equiv_interaction', 'temp_pressure_ratio', 
                                         'equiv_squared', 'log_temp', 'Hydrocarbon_encoded']
        X = df[feature_cols]
        y = df['LBV (cm/s)']
        
        print(f"Features: {X.shape[1]}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Feature selection
        selector = SelectKBest(mutual_info_regression, k=min(8, X.shape[1]))
        X_train_selected = selector.fit_transform(X_train_scaled, y_train)
        X_test_selected = selector.transform(X_test_scaled)
        
        support_indices = selector.get_support(indices=True)
        selected_features = [feature_cols[i] for i in support_indices]
        print(f"Selected features: {len(selected_features)}")
        
        # Train simplified Random Forest
        print("Training Random Forest...")
        rf = RandomForestRegressor(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        rf.fit(X_train_selected, y_train)
        
        # Evaluate
        y_pred_train = rf.predict(X_train_selected)
        y_pred_test = rf.predict(X_test_selected)
        
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        test_r2 = r2_score(y_test, y_pred_test)
        
        print(f"Train MAE: {train_mae:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        
        # Save models
        print("Saving models...")
        with open('model.pkl', 'wb') as f:
            pickle.dump(rf, f)
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        with open('feature_selector.pkl', 'wb') as f:
            pickle.dump(selector, f)
        with open('label_encoder.pkl', 'wb') as f:
            pickle.dump(label_encoder, f)
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(selected_features, f)
        
        # Save metrics
        metrics = {
            'r2_score': test_r2,
            'mae': test_mae,
            'rmse': np.sqrt(((y_test - y_pred_test) ** 2).mean()),
            'dataset_size': len(df)
        }
        with open('model_metrics.pkl', 'wb') as f:
            pickle.dump(metrics, f)
        
        print("Model training completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error during training: {e}")
        return False

if __name__ == "__main__":
    simple_train_model()