import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import RobustScaler, LabelEncoder, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from imblearn.combine import SMOTEENN
from scipy.stats import zscore
import pickle
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def weighted_mae(y_true, y_pred):
    """Custom weighted MAE scoring function"""
    errors = np.abs(y_true - y_pred)
    bins = pd.qcut(y_true, q=5, duplicates="drop")
    weights = 1 / (y_true.groupby(bins).count() / len(y_true))
    weights = weights.reindex(bins).values
    weights = np.clip(weights, 1.0, 3.0)
    penalty = np.where(errors > 1, errors * 2, errors)
    return np.mean(penalty * weights)

def engineer_features(df):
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
    if len(numeric_cols) > 0:
        poly_features = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
        poly_array = poly_features.fit_transform(df_features[numeric_cols])
        poly_feature_names = [f'poly_{i}' for i in range(poly_array.shape[1])]
        poly_df = pd.DataFrame(poly_array, columns=poly_feature_names, index=df_features.index)
        
        # Select top polynomial features to avoid overfitting
        if len(poly_df.columns) > 5:
            poly_df = poly_df.iloc[:, :5]
        
        df_features = pd.concat([df_features, poly_df], axis=1)
    
    return df_features

def train_model():
    """Train the Random Forest model with hyperparameter optimization"""
    
    print("Starting model training...")
    
    try:
        # Load and preprocess data
        print("Loading data...")
        df = pd.read_csv('data.csv')
        
        # Clean column names - remove extra columns
        df = df.iloc[:, :5]  # Keep only first 5 columns
        df.columns = ['Hydrocarbon', 'Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
        
        # Remove any rows with all NaN values
        df = df.dropna(how='all')
        
        # Fill missing numeric values with median
        numeric_cols = ['Ti (K)', 'equivalent ratio', 'Pressure (atm)', 'LBV (cm/s)']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].fillna(df[col].median())
        
        # Remove rows with missing hydrocarbon names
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
        
        print(f"Dataset contains {len(df)} samples with {df['Hydrocarbon'].nunique()} hydrocarbons")
        
        # Remove outliers using z-score
        print("Removing outliers...")
        z_scores = np.abs(zscore(df['LBV (cm/s)']))
        mask = z_scores < 3
        df = df[mask]
        
        print(f"After outlier removal: {len(df)} samples")
        
        # Feature engineering
        print("Engineering features...")
        df_features = engineer_features(df)
        
        # Encode hydrocarbon names
        label_encoder = LabelEncoder()
        df_features['Hydrocarbon_encoded'] = label_encoder.fit_transform(df_features['Hydrocarbon'])
        
        # Prepare features and target
        X = df_features.drop(['Hydrocarbon', 'LBV (cm/s)'], axis=1)
        y = df_features['LBV (cm/s)']
        
        print(f"Total features before selection: {X.shape[1]}")
        
        # Create stratified bins for target variable
        y_binned = pd.qcut(y, q=5, duplicates='drop', labels=False)
        
        # Split data with stratification
        X_train, X_test, y_train, y_test, y_train_binned, y_test_binned = train_test_split(
            X, y, y_binned, test_size=0.2, random_state=42, stratify=y_binned
        )
        
        # Scale features
        print("Scaling features...")
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Skip SMOTEENN for regression - use original data
        print("Using original training data (skipping SMOTEENN for regression)...")
        X_train_resampled = X_train_scaled
        y_train_resampled = y_train
        
        print(f"After resampling: {X_train_resampled.shape[0]} samples")
        
        # Feature selection - select top 15 features
        print("Selecting features...")
        selector = SelectKBest(mutual_info_regression, k=15)
        X_train_selected = selector.fit_transform(X_train_resampled, y_train_resampled)
        X_test_selected = selector.transform(X_test_scaled)
        
        # Get selected feature names
        selected_features = X.columns[selector.get_support()]
        print(f"Selected {len(selected_features)} features")
        
        # Create sample weights for training
        y_train_resampled_series = pd.Series(y_train_resampled)
        percentile_25 = y_train_resampled_series.quantile(0.25)
        percentile_75 = y_train_resampled_series.quantile(0.75)
        
        sample_weights = np.ones(len(y_train_resampled))
        sample_weights[(y_train_resampled < percentile_25) | (y_train_resampled > percentile_75)] = 2.0
        
        # Define parameter grid for extensive hyperparameter tuning
        param_grid = {
            'n_estimators': [100, 300, 500, 700, 1000],
            'max_depth': [10, 20, 30, 40, None],
            'min_samples_split': [5, 10, 20],
            'min_samples_leaf': [2, 5, 10],
            'max_features': ['sqrt', 'log2', 0.3, 0.5],
            'max_samples': [0.7, 0.8, 0.9]
        }
        
        total_combinations = np.prod([len(v) for v in param_grid.values()])
        print(f"Total hyperparameter combinations: {total_combinations}")
        
        # Custom scorer for weighted MAE
        from sklearn.metrics import make_scorer
        weighted_mae_scorer = make_scorer(weighted_mae, greater_is_better=False)
        
        # GridSearchCV with progress tracking
        print("Starting hyperparameter optimization...")
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            cv=cv,
            scoring=weighted_mae_scorer,
            n_jobs=-1,
            verbose=1
        )
        
        # Fit with progress bar simulation
        with tqdm(total=100, desc="Hyperparameter Tuning") as pbar:
            grid_search.fit(X_train_selected, y_train_resampled, sample_weight=sample_weights)
            pbar.update(100)
        
        best_model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {-grid_search.best_score_:.4f}")
        
        # Make predictions
        y_pred_train = best_model.predict(X_train_selected)
        y_pred_test = best_model.predict(X_test_selected)
        
        # Clip predictions
        y_min, y_max = y.min() - 2, y.max() + 2
        y_pred_train = np.clip(y_pred_train, y_min, y_max)
        y_pred_test = np.clip(y_pred_test, y_min, y_max)
        
        # Evaluate model
        train_mae = mean_absolute_error(y_train_resampled, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        train_r2 = r2_score(y_train_resampled, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        
        print(f"\nModel Performance:")
        print(f"Train MAE: {train_mae:.4f}")
        print(f"Test MAE: {test_mae:.4f}")
        print(f"Train R²: {train_r2:.4f}")
        print(f"Test R²: {test_r2:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")
        
        # Check performance on different LBV ranges
        y_test_series = pd.Series(y_test)
        test_percentile_25 = y_test_series.quantile(0.25)
        test_percentile_75 = y_test_series.quantile(0.75)
        
        lower_mask = y_test < test_percentile_25
        higher_mask = y_test > test_percentile_75
        
        if lower_mask.sum() > 0:
            lower_mae = mean_absolute_error(y_test[lower_mask], y_pred_test[lower_mask])
            print(f"Lower LBV range MAE: {lower_mae:.4f}")
        
        if higher_mask.sum() > 0:
            higher_mae = mean_absolute_error(y_test[higher_mask], y_pred_test[higher_mask])
            print(f"Higher LBV range MAE: {higher_mae:.4f}")
        
        # Check ±2 cm/s accuracy
        within_2_mask = np.abs(y_test - y_pred_test) <= 2
        within_2_percent = (within_2_mask.sum() / len(y_test)) * 100
        print(f"Predictions within ±2 cm/s: {within_2_percent:.1f}%")
        
        # Save models and components
        print("Saving models...")
        
        with open('model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        with open('feature_selector.pkl', 'wb') as f:
            pickle.dump(selector, f)
        
        with open('label_encoder.pkl', 'wb') as f:
            pickle.dump(label_encoder, f)
        
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(list(selected_features), f)
        
        # Save model metrics
        metrics = {
            'r2_score': test_r2,
            'mae': test_mae,
            'rmse': test_rmse,
            'dataset_size': len(df),
            'within_2_percent': within_2_percent,
            'best_params': grid_search.best_params_
        }
        
        with open('model_metrics.pkl', 'wb') as f:
            pickle.dump(metrics, f)
        
        print("Model training completed successfully!")
        return True
        
    except Exception as e:
        print(f"Error during model training: {e}")
        return False

if __name__ == "__main__":
    train_model()
