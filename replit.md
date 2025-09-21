# Laminar Burning Velocity Prediction System

## Overview

This is a machine learning web application built with Streamlit that predicts Laminar Burning Velocity (LBV) for various hydrocarbon-air mixtures. The system uses an optimized Random Forest model with advanced feature engineering to achieve high prediction accuracy (MAE < 1 cm/s) across both lower and higher LBV ranges.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application
- **UI Components**: Modern teal/cyan themed interface with gradient backgrounds
- **Visualization**: Plotly for interactive charts and graphs
- **Layout**: Wide layout with collapsible sidebar
- **Styling**: Custom CSS for professional appearance

### Backend Architecture
- **ML Model**: Random Forest Regressor with hyperparameter optimization
- **Data Processing**: scikit-learn preprocessing pipeline
- **Feature Engineering**: 15 engineered features including interaction terms, ratios, and transformations
- **Model Training**: Grid search with 1620 hyperparameter combinations and 5-fold cross-validation
- **Model Persistence**: Pickle serialization for model storage and loading

### Key Technologies
- **Python 3.x** - Core programming language
- **Streamlit** - Web application framework
- **scikit-learn** - Machine learning library
- **Pandas/NumPy** - Data manipulation and numerical computing
- **Plotly** - Interactive visualization
- **imbalanced-learn** - Data balancing techniques
- **scipy** - Statistical computations

## Key Components

### 1. LBVPredictor Class (`utils.py`)
- **Purpose**: Main prediction engine and model management
- **Features**: 
  - Data loading and preprocessing
  - Model training with advanced feature engineering
  - Prediction functionality
  - Model persistence (save/load)
- **Architecture**: Object-oriented design with modular methods

### 2. Model Training Pipeline (`train_model.py`)
- **Purpose**: Offline model training and optimization
- **Features**:
  - Feature engineering (15 features total)
  - Hyperparameter tuning with GridSearchCV
  - Custom weighted MAE scoring
  - Progress tracking with tqdm
  - Data balancing with SMOTEENN

### 3. Web Application (`app.py`)
- **Purpose**: User interface and interaction layer
- **Features**:
  - Input validation for 31 specific hydrocarbons
  - Real-time predictions
  - Interactive visualizations
  - Responsive design

### 4. Data Processing
- **Input Validation**: Strict hydrocarbon type checking
- **Feature Scaling**: RobustScaler for outlier resistance
- **Feature Selection**: SelectKBest with mutual information
- **Data Cleaning**: Missing value handling and outlier detection

## Data Flow

1. **Data Ingestion**: CSV data loaded and preprocessed
2. **Feature Engineering**: Creation of 15 engineered features including:
   - Interaction terms (temperature × equivalence ratio)
   - Ratios (temperature/pressure, equivalence/pressure)
   - Mathematical transformations (log, square, polynomial)
   - Statistical aggregations (mean, std, product, sum)
3. **Model Training**: Offline training with 1620 hyperparameter combinations
4. **Model Persistence**: Trained model saved as pickle files
5. **Web Interface**: User inputs → Model prediction → Formatted output
6. **Visualization**: Results displayed with interactive charts

## External Dependencies

### Core Dependencies
- `streamlit` - Web application framework
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning algorithms
- `plotly` - Interactive visualization
- `imbalanced-learn` - Data balancing
- `scipy` - Statistical functions
- `tqdm` - Progress bars

### Data Requirements
- `data.csv` - Training dataset with hydrocarbon combustion data
- Columns: Hydrocarbon, Ti (K), equivalent ratio, Pressure (atm), LBV (cm/s)

## Deployment Strategy

### Development Environment
- **Platform**: Replit for development
- **Local Testing**: Streamlit local server

### Production Deployment
- **Platform**: Streamlit Community Cloud
- **Repository**: GitHub integration
- **Hosting**: Automatic deployment from GitHub repository

### Model Deployment
- **Strategy**: Pre-trained model approach
- **Storage**: Model artifacts stored as pickle files
- **Loading**: Lazy loading on application startup
- **Performance**: Instant predictions without retraining

### Scalability Considerations
- **Model Size**: Optimized Random Forest (up to 1000 trees)
- **Memory Management**: Efficient model storage and loading
- **Response Time**: Pre-trained model ensures fast predictions

## Changelog

- June 29, 2025. Initial setup

## User Preferences

Preferred communication style: Simple, everyday language.