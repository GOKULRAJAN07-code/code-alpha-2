import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def train_and_evaluate():
    print("Step 1: Downloading Car Price dataset...")
    url = "https://raw.githubusercontent.com/Lakshya-Ag/Prediction-of-Car-prices/master/CarPrice_Assignment.csv"
    try:
        df = pd.read_csv(url)
        print(f"Dataset downloaded successfully. Shape: {df.shape}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return

    # Ensure output directories exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # Step 2: Preprocessing and Data Cleaning
    print("Step 2: Cleaning brand names and preprocessing features...")
    # Extract brand/company name from CarName
    df['brand'] = df['CarName'].apply(lambda x: x.split()[0].lower())
    
    # Correct spelling errors
    brand_mapping = {
        'maxda': 'mazda',
        'toyouta': 'toyota',
        'vokswagen': 'volkswagen',
        'vw': 'volkswagen',
        'porcshce': 'porsche',
        'alfa-romero': 'alfa-romeo'
    }
    df['brand'] = df['brand'].replace(brand_mapping)
    
    # Save the cleaned dataset for visual plots and analysis in the backend
    cleaned_csv_path = "data/car_prices_cleaned.csv"
    df.to_csv(cleaned_csv_path, index=False)
    print(f"Cleaned dataset saved to {cleaned_csv_path}.")

    # Define features and target
    numeric_features = ['enginesize', 'curbweight', 'horsepower', 'carwidth', 'carlength', 'highwaympg', 'citympg']
    categorical_features = ['brand', 'carbody', 'fueltype', 'aspiration', 'drivewheel']
    
    X = df[numeric_features + categorical_features]
    y = df['price']

    # Step 3: Split the dataset
    print("Step 3: Splitting dataset into train (80%) and test (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 4: Define preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )

    # Step 5: Define models to evaluate
    print("Step 5: Training and comparing models...")
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, random_state=42)
    }

    best_model_name = None
    best_r2 = -1.0
    best_pipeline = None
    best_metrics = {}
    all_model_reports = {}

    for name, regressor in models.items():
        # Build complete pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', regressor)
        ])

        # Train model
        pipeline.fit(X_train, y_train)

        # Predict and evaluate
        y_pred = pipeline.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        print(f" - {name} -> R²: {r2:.4f} | MAE: ${mae:.2f} | RMSE: ${rmse:.2f}")

        all_model_reports[name] = {
            "r2_score": r2,
            "mae": mae,
            "rmse": rmse
        }

        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_pipeline = pipeline
            best_metrics = {
                "r2_score": r2,
                "mae": mae,
                "rmse": rmse
            }

    print(f"\nBest Model: {best_model_name} with R²: {best_r2:.4f}")

    # Save the best model pipeline
    model_path = "models/car_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model pipeline to {model_path}.")

    # Step 6: Feature Importance Analysis
    print("Step 6: Extracting feature importances...")
    best_regressor = best_pipeline.named_steps['regressor']
    
    # Feature importances are available for tree-based models
    feature_importances = {}
    if hasattr(best_regressor, 'feature_importances_'):
        raw_importances = best_regressor.feature_importances_
        feature_names = best_pipeline.named_steps['preprocessor'].get_feature_names_out()

        # Group and sum importances of one-hot encoded categories back to original features
        grouped_importances = {}
        for fname, importance in zip(feature_names, raw_importances):
            # Parse names like 'num__enginesize' or 'cat__brand_audi'
            parts = fname.split('__')
            clean_name = parts[1]
            # If it belongs to a categorical feature, aggregate by prefix
            for cat_f in categorical_features:
                if clean_name.startswith(cat_f + "_"):
                    clean_name = cat_f
                    break
            grouped_importances[clean_name] = grouped_importances.get(clean_name, 0.0) + float(importance)

        # Normalize to sum up to 1.0 or express as percentage
        total_importance = sum(grouped_importances.values())
        if total_importance > 0:
            feature_importances = {k: v / total_importance for k, v in grouped_importances.items()}
    else:
        # For Ridge/linear models, use absolute coefficients
        raw_coefs = np.abs(best_regressor.coef_)
        feature_names = best_pipeline.named_steps['preprocessor'].get_feature_names_out()
        
        grouped_coefs = {}
        for fname, coef in zip(feature_names, raw_coefs):
            parts = fname.split('__')
            clean_name = parts[1]
            for cat_f in categorical_features:
                if clean_name.startswith(cat_f + "_"):
                    clean_name = cat_f
                    break
            grouped_coefs[clean_name] = grouped_coefs.get(clean_name, 0.0) + float(coef)
            
        total_coefs = sum(grouped_coefs.values())
        if total_coefs > 0:
            feature_importances = {k: v / total_coefs for k, v in grouped_coefs.items()}

    # Format importances nicely
    feature_importances = dict(sorted(feature_importances.items(), key=lambda x: x[1], reverse=True))

    # Calculate average values of features for the reset-to-average dashboard action
    averages = {}
    for col in numeric_features:
        averages[col] = float(df[col].mean())
    for col in categorical_features:
        averages[col] = str(df[col].mode()[0])

    # Save model metadata
    metadata = {
        "best_model": best_model_name,
        "metrics": best_metrics,
        "all_models": all_model_reports,
        "feature_importances": feature_importances,
        "averages": averages,
        "feature_lists": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "brands": sorted(df['brand'].unique().tolist()),
            "carbodies": sorted(df['carbody'].unique().tolist()),
            "fueltypes": sorted(df['fueltype'].unique().tolist()),
            "aspirations": sorted(df['aspiration'].unique().tolist()),
            "drivewheels": sorted(df['drivewheel'].unique().tolist())
        }
    }

    metadata_path = "models/metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
    print(f"Saved metadata to {metadata_path}.")
    print("Training pipeline finished successfully!")

if __name__ == "__main__":
    train_and_evaluate()
