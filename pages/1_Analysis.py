# Import necessary libraries for the dashboard
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from data_loader import load_data

# Load the COVID-19 dataset using the custom loader function
df = load_data()

# Configure the page settings for the Streamlit application
st.set_page_config(layout="wide")
st.title("COVID-19 Data Analysis Dashboard")

# Add custom CSS styling to enhance the appearance of text elements
st.markdown("""
<style>
.big-font {
    font-size:18px !important;
}
</style>
""", unsafe_allow_html=True)

# Set the visual style for all matplotlib plots to use seaborn's whitegrid theme
plt.style.use('seaborn-v0_8-whitegrid')

# Section 1: Dataset Overview
# This section provides a high-level summary of the dataset
st.write("## 1. Dataset Overview")

# Create a three-column layout for displaying metrics and data preview
col1, col2, col3 = st.columns([1,1,2])
with col1:
    # Display the total number of records (rows) in the dataset
    st.metric("Total Records", df.shape[0])
with col2:
    # Display the total number of features (columns) in the dataset
    st.metric("Total Features", df.shape[1])
with col3:
    # Add a checkbox that toggles display of the first 10 rows of data
    if st.checkbox("View First 10 rows of Data"):
        st.dataframe(df.head(10))

# Add a horizontal divider for visual separation between sections
st.divider()

# Section 2: Target Variable Distribution
# This section analyzes the distribution of the target variable (COVID-19 test results)
st.write("## 2. Target Variable Distribution")

# Create a two-column layout for visualizations
col1, col2 = st.columns(2)
with col1:
    # Create a count plot showing the distribution of COVID-19 test results
    fig, ax = plt.subplots(figsize=(8,4))
    sns.countplot(x=df['Result'], palette="viridis") 
    plt.title("COVID-19 Test Results")
    plt.xlabel("Result (0=Negative, 1=Positive)")
    plt.ylabel("Values")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    # Create a pie chart showing the percentage distribution of results
    fig, ax = plt.subplots(figsize=(8,4))
    df['Result'].value_counts().plot.pie(autopct='%1.1f%%',
                                       colors=["#7611F1","#AE7EEA"],
                                       startangle=90)
    plt.title("Result Percentage Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# Add another horizontal divider
st.divider()

# Section 3: Data Quality Analysis
# This section examines missing values in the dataset
st.write("## 3. Data Quality Analysis")

# Calculate the percentage of missing values for each column
missing_percentage = (df.isnull().sum() / len(df)) * 100
# Filter to only show columns that actually have missing values
missing_percentage = missing_percentage[missing_percentage > 0]

# Check if there are any missing values to display
if not missing_percentage.empty:
    col1, col2 = st.columns(2)
    with col1:
        # Create a bar chart visualizing the percentage of missing values per column
        fig, ax = plt.subplots(figsize=(10,4))
        missing_percentage.sort_values(ascending=False).plot.bar(color='#FF9800')
        plt.title("Missing Values Percentage")
        plt.ylabel("Percentage Missing")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        # Display the missing percentage values in a tabular format
        st.dataframe(missing_percentage.round(2).rename("Missing %").to_frame())
else:
    # Show a success message if no missing values are found
    st.success("No missing values in the dataset")

# Add another horizontal divider
st.divider()

# Section 4: Age Distribution Analysis
# This section explores the distribution of age values in the dataset
st.write("## 4. Age Distribution Analysis")
col1, col2 = st.columns(2)
with col1:
    # Create a histogram with kernel density estimate to show age distribution
    fig, ax = plt.subplots(figsize=(10,5))
    sns.histplot(df['Age'], bins=30, kde=True, color='#2196F3')
    plt.title("Age Distribution")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    # Create a boxplot to show the statistical distribution of age
    fig, ax = plt.subplots(figsize=(10,5))
    sns.boxplot(x=df['Age'], color='#00BCD4')
    plt.title("Age Boxplot")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# Add another horizontal divider
st.divider()

# Section 5: Categorical Features Analysis
# This section analyzes all categorical variables in the dataset
st.write("##5. Categorical Features Analysis")

# Identify categorical columns (object type or explicitly categorical)
cat_cols = [col for col in df.columns if df[col].dtype == 'object' or str(df[col].dtype) == 'category']

# Loop through each categorical column and create visualizations
for col in cat_cols:
    st.subheader(f"Feature: {col}")
    col1, col2 = st.columns(2) 

    with col1:
        # Create a horizontal count plot for the categorical variable
        fig, ax = plt.subplots(figsize=(10,4))
        sns.countplot(y=df[col], order=df[col].value_counts().index, 
                     palette="rocket")
        plt.title(f"Distribution of {col}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        # Display the value counts in a tabular format
        st.dataframe(df[col].value_counts().rename("Count").to_frame())

# Final divider and footer
st.divider()

# Add a copyright and purpose statement
st.write("COVID-19 Prediction App &copy; 2025 | For eHealth Africa assessment purposes only")