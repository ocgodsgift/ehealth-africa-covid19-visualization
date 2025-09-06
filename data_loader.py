# Import necessary libraries for data manipulation and numerical operations
import pandas as pd
import numpy as np

def load_data():
    """
    Load and preprocess the COVID-19 dataset from an Excel file.
    
    This function performs comprehensive data cleaning and preparation including:
    - Handling missing values
    - Feature engineering (creating Age from Birth Year)
    - Standardizing categorical values
    - Encoding the target variable
    
    Returns:
    pandas.DataFrame: A cleaned and preprocessed DataFrame ready for analysis
    """
    # Read the COVID-19 dataset from Excel file
    df = pd.read_excel("covid19.xlsx")
    
    # Data preprocessing steps
    
    # Calculate percentage of missing values for each column
    missing_percentage = (df.isnull().sum() / len(df)) * 100
    
    # Identify columns with more than 80% missing values
    # These columns contain too little data to be useful for analysis
    cols_to_drop = missing_percentage[missing_percentage > 80].index.tolist()
    
    # Remove columns with excessive missing values
    df = df.drop(columns=cols_to_drop)
    
    # Feature engineering that calculates Age from Birth Year
    current_year = pd.Timestamp.now().year
    df['Age'] = current_year - df['Birth Year']
    
    # Identify categorical columns (object type or explicitly categorical)
    cat_cols = [col for col in df.columns if df[col].dtype == 'object' or str(df[col].dtype) == 'category']
    
    # Fill missing values in categorical columns with "UNKNOWN"
    # This preserves the records while clearly marking missing data
    df[cat_cols] = df[cat_cols].fillna("UNKNOWN")
    
    # Calculate median age to use for filling missing age values
    median_age = df['Age'].median()
    
    # Fill missing age values with the median age
    # Using median instead of mean to avoid skewing from outliers
    df['Age'] = df['Age'].fillna(median_age)
    
    # Remove the original Birth Year column as we've created the Age feature
    df.drop(columns=['Birth Year'], inplace=True)
    
    # Standardize gender values: Replace "OTHER" with "UNKNOWN"
    # This consolidates rare categories for better analysis
    df['Sex'] = df['Sex'].replace("OTHER", "UNKNOWN")
    
    # Standardize the target variable: Ensure all positive cases are labeled consistently
    df['Result'] = df['Result'].apply(lambda x: 'POSITIVE' if x == 'POSITIVE' else 'NOT_POSITIVE')
    
    # Convert the target variable to binary numerical format (0/1)
    # This is required for machine learning algorithms
    df['Result'] = df['Result'].map({'NOT_POSITIVE': 0, 'POSITIVE': 1})
    
    # Return the fully preprocessed DataFrame
    return df

def get_preprocessed_data():
    """
    Prepare the dataset for machine learning modeling.
    
    This function:
    1. Loads the cleaned data using load_data()
    2. Separates features (X) from target variable (y)
    3. Applies one-hot encoding to categorical variables
    4. Returns the encoded features and target variable
    
    Returns:
    tuple: (X_encoded, y, original_columns)
        - X_encoded: Feature matrix with one-hot encoded categorical variables
        - y: Target variable vector (COVID-19 test results)
        - original_columns: Column names from the original feature set before encoding
    """
    # Load the cleaned and preprocessed data
    df = load_data()
    
    # Prepare data for machine learning
    # Separate features (X) from target variable (y)
    X = df.drop(columns=['Result'])
    y = df['Result']
    
    # One-hot encode categorical variables
    # Identify categorical columns for encoding
    cat_cols = [col for col in X.columns if X[col].dtype == 'object' or str(X[col].dtype) == 'category']
    
    # Apply one-hot encoding to the categorical variables
    # drop_first=False keeps all categories and this useful for ensuring consistent feature set.
    # astype(int) converts boolean values to integers (0/1)
    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False).astype(int)
    
    # Return the encoded features, target variable, and original column names
    # The original column names are useful for reference and ensuring consistency
    return X_encoded, y, X.columns