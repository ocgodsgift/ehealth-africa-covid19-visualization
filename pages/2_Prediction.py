# Import necessary libraries for the application
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split 
from imblearn.over_sampling import RandomOverSampler
from data_loader import get_preprocessed_data

# Configure the page settings for the Streamlit application
st.set_page_config(layout="wide")
st.title("COVID-19 Test Prediction")
st.markdown("""
### Complete the form below to predict COVID-19 test result
""")  # Add a subheading with instructions

# Let's cache the model loading function to improve performance
# This ensures the model is loaded only once and reused across sessions
@st.cache_resource
def load_model():
    """Load and cache the trained model with preprocessed data"""
    try:
        # Get preprocessed data from the custom data loader
        X_encoded, y, _ = get_preprocessed_data()
        
        # Handle class imbalance using Random OverSampling
        # This creates synthetic samples of the minority class
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X_encoded, y)
        
        # Set and train a Random Forest classifier
        # Random Forest is an ensemble method that combines multiple decision trees
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42
        )
        # Train the model on the resampled data
        model.fit(X_resampled, y_resampled)
        
        # Return the trained model and feature column names
        return model, X_encoded.columns
    
    except Exception as e:
        # Display an error message if model loading fails
        st.error(f"Model loading failed: {str(e)}")
        return None, None

# Load the trained model and feature columns
model, feature_columns = load_model()

# Stop execution if model loading failed
if model is None:
    st.stop()

# Create an input form for user to enter patient information
with st.form("prediction_form"):
    st.subheader("Patient Information")
    
    # Create a two-column layout for better organization of form fields
    col1, col2 = st.columns(2)
    
    with col1:
        # Personal Information section
        st.markdown("#### Personal Information")
        # Age input field with validation (0-120 years)
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=30)
        # Gender selection dropdown
        sex = st.selectbox("Gender", ["MALE", "FEMALE", "UNKNOWN"])
        
        # Symptoms section
        st.markdown("#### Symptoms")
        # Radio buttons for common COVID-19 symptoms
        fever = st.radio("Fever", ["YES", "NO", "UNKNOWN"], horizontal=True)
        cough = st.radio("Cough", ["YES", "NO", "UNKNOWN"], horizontal=True)
        sore_throat = st.radio("Sore Throat", ["YES", "NO", "UNKNOWN"], horizontal=True)
        fatigue = st.radio("Fatigue", ["YES", "NO", "UNKNOWN"], horizontal=True)
    
    with col2:
        # Additional Symptoms section
        st.markdown("#### Additional Symptoms")
        # Radio buttons for less common but important symptoms
        shortness_breath = st.radio("Shortness of Breath", ["YES", "NO", "UNKNOWN"], horizontal=True)
        headache = st.radio("Headache", ["YES", "NO", "UNKNOWN"], horizontal=True)
        muscle_pain = st.radio("Muscle Pain", ["YES", "NO", "UNKNOWN"], horizontal=True)
        loss_taste = st.radio("Loss of Taste/Smell", ["YES", "NO", "UNKNOWN"], horizontal=True)
        
        # Comorbidities section
        st.markdown("#### Comorbidities")
        # Radio buttons for common comorbidities that affect COVID-19 outcomes
        diabetes = st.radio("Diabetes", ["YES", "NO", "UNKNOWN"], horizontal=True)
        hypertension = st.radio("Hypertension", ["YES", "NO", "UNKNOWN"], horizontal=True)
        
    # Submit button for the form
    submitted = st.form_submit_button("PREDICT TEST RESULT", type="primary")

# Process the form submission when the user clicks the predict button
if submitted:
    # Prepare input data in a dictionary format
    input_data = {
        'Age': age,
        'Sex': sex,
        'Fever': fever,
        'Cough': cough,
        'Sore Throat': sore_throat,
        'Fatigue': fatigue,
        'Shortness of Breath': shortness_breath,
        'Headache': headache,
        'Muscle Pain': muscle_pain,
        'Loss of Taste/Smell': loss_taste,
        'Diabetes': diabetes,
        'Hypertension': hypertension
    }
    
    # Convert the input data to a pandas DataFrame
    # This creates a single-row dataframe with the user's inputs
    input_df = pd.DataFrame([input_data])
    
    # Identify categorical columns for one-hot encoding
    cat_cols = [col for col in input_df.columns if input_df[col].dtype == 'object']
    # Apply one-hot encoding to convert categorical variables to numerical format
    input_encoded = pd.get_dummies(input_df, columns=cat_cols)
    
    # Ensure the input data has all the features the model was trained on
    # Add any missing columns with a value of 0
    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    
    # Make a prediction using the trained model
    # The model predicts whether the COVID-19 test result is positive (1) or negative (0)
    prediction = model.predict(input_encoded[feature_columns])
    
    # Display the prediction results
    st.markdown("---")
    st.subheader("Prediction Result") 
    
    # Display different messages based on the prediction
    if prediction[0] == 1:
        # Show error-style message for positive result
        st.error("""
        POSITIVE RESULT 🦠
        The model predicts a positive COVID-19 test result.
        """)
    else:
        # Show success-style message for negative result
        st.success("""
        NEGATIVE RESULT ✅
        The model predicts a negative COVID-19 test result.
        """)

# Add a footer with copyright and purpose information
st.divider()
st.write("COVID-19 Prediction App &copy; 2025 | For eHealth Africa assessment purposes only")