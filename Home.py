import streamlit as st

# Configure the app (only in main app.py)
st.set_page_config(
    page_title="Covid-19 Prediction App",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Home page content
st.title("🦠COVID-19 Analysis & Prediction")
st.write("""### Welcome to the eHealth Africa COVID-19 prediction system.""")
st.image("woman-african-ethnicity-working-as-doctor-medical-cabinet.jpg", width=300)

st.markdown("""At eHealth Africa, we are committed to supporting communities with trusted information and innovative solutions in the fight against COVID-19.

Our work focuses on:
- Accurate Information: Sharing verified updates and resources to help individuals and families stay safe.
- Technology & Data: Using data-driven tools to track, monitor, and respond effectively to the pandemic.
- Community Support: Partnering with health authorities and organizations to strengthen response efforts across Africa.

Together, we can reduce the spread of the virus, protect the most vulnerable, and build stronger, healthier communities.

Stay informed. Stay safe. Stay connected.""")

st.divider()
st.write("COVID-19 Prediction App &copy; 2025 | For eHealth Africa assessment purposes only")