import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import random
import io
import base64
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Respiratory Disease Dashboard - Africa",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1e88e5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1e88e5;
    }
    .metric-label {
        font-size: 1rem;
        color: #555;
    }
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .prediction-value {
        font-size: 3rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# African Countries and their details
AFRICAN_COUNTRIES = {
    'Nigeria': {'capital': 'Abuja', 'population': 206e6, 'region': 'West Africa'},
    'South Africa': {'capital': 'Pretoria', 'population': 59.3e6, 'region': 'Southern Africa'},
    'Lesotho': {'capital': 'Maseru', 'population': 59.3e6, 'region': 'Southern Africa'},
    'Kenya': {'capital': 'Nairobi', 'population': 53.7e6, 'region': 'East Africa'},
    'Egypt': {'capital': 'Cairo', 'population': 102e6, 'region': 'North Africa'},
    'Ethiopia': {'capital': 'Addis Ababa', 'population': 115e6, 'region': 'East Africa'},
    'Ghana': {'capital': 'Accra', 'population': 31e6, 'region': 'West Africa'},
    'Tanzania': {'capital': 'Dodoma', 'population': 59.7e6, 'region': 'East Africa'},
    'Morocco': {'capital': 'Rabat', 'population': 36.9e6, 'region': 'North Africa'},
    'Uganda': {'capital': 'Kampala', 'population': 45.7e6, 'region': 'East Africa'},
    'Algeria': {'capital': 'Algiers', 'population': 43.9e6, 'region': 'North Africa'},
    'Sudan': {'capital': 'Khartoum', 'population': 44.9e6, 'region': 'North Africa'},
    'Angola': {'capital': 'Luanda', 'population': 32.9e6, 'region': 'Central Africa'},
    'Mozambique': {'capital': 'Maputo', 'population': 31.3e6, 'region': 'Southern Africa'},
    'Madagascar': {'capital': 'Antananarivo', 'population': 27.7e6, 'region': 'Southern Africa'},
    'Cameroon': {'capital': 'Yaoundé', 'population': 26.5e6, 'region': 'Central Africa'}
}

# Column mapping for uploaded files
def map_columns(df):
    """Map uploaded file columns to standard column names"""
    column_mapping = {}
    
    # Disease column
    disease_keywords = ['disease', 'condition', 'diagnosis', 'illness']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in disease_keywords):
            column_mapping[col] = 'Disease'
            break
    
    # Country column
    country_keywords = ['country', 'nation', 'location', 'region', 'state']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in country_keywords):
            column_mapping[col] = 'Country'
            break
    
    # Age column
    age_keywords = ['age', 'years', 'yr']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in age_keywords):
            column_mapping[col] = 'Age'
            break
    
    # Gender column
    gender_keywords = ['gender', 'sex']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in gender_keywords):
            column_mapping[col] = 'Gender'
            break
    
    # Severity column
    severity_keywords = ['severity', 'stage', 'grade', 'level']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in severity_keywords):
            column_mapping[col] = 'Severity'
            break
    
    # Outcome column
    outcome_keywords = ['outcome', 'result', 'status', 'recovery']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in outcome_keywords):
            column_mapping[col] = 'Outcome'
            break
    
    # Date column
    date_keywords = ['date', 'admission', 'visit', 'timestamp']
    for col in df.columns:
        if any(keyword in col.lower() for keyword in date_keywords):
            column_mapping[col] = 'Date'
            break
    
    return column_mapping

def generate_african_data(num_records=1000):
    """Generate synthetic data with African country focus"""
    np.random.seed(42)
    diseases = ['Asthma', 'COPD', 'Pneumonia', 'Bronchitis', 'Tuberculosis', 'Malaria', 'COVID-19']
    severity = ['Mild', 'Moderate', 'Severe', 'Critical']
    departments = ['Pulmonology', 'Emergency', 'ICU', 'General Medicine', 'Infectious Diseases']
    outcomes = ['Recovered', 'Improved', 'Stable', 'Deceased', 'Transferred']
    countries = list(AFRICAN_COUNTRIES.keys())
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    dates = [start_date + timedelta(days=random.randint(0, 365)) for _ in range(num_records)]
    
    # African-specific risk factors
    malaria_risk = np.random.choice(['High', 'Medium', 'Low'], num_records, p=[0.4, 0.35, 0.25])
    tb_incidence = np.random.choice(['High', 'Medium', 'Low'], num_records, p=[0.3, 0.4, 0.3])
    air_quality = np.random.choice(['Good', 'Moderate', 'Poor', 'Hazardous'], num_records, p=[0.2, 0.3, 0.35, 0.15])
    
    data = {
        'Patient_ID': [f'AF{str(i).zfill(5)}' for i in range(1, num_records + 1)],
        'Date': dates,
        'Age': np.random.randint(1, 95, num_records),
        'Gender': np.random.choice(['Male', 'Female'], num_records),
        'Country': np.random.choice(countries, num_records),
        'Disease': np.random.choice(diseases, num_records, p=[0.2, 0.15, 0.15, 0.1, 0.1, 0.15, 0.15]),
        'Severity': np.random.choice(severity, num_records, p=[0.35, 0.3, 0.25, 0.1]),
        'Department': np.random.choice(departments, num_records, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
        'Outcome': np.random.choice(outcomes, num_records, p=[0.45, 0.2, 0.15, 0.1, 0.1]),
        'Hospital_Stay_Days': np.random.randint(2, 35, num_records),
        'Treatment_Cost': np.random.randint(200, 15000, num_records),
        'BMI': np.random.uniform(16, 42, num_records),
        'Smoking_Status': np.random.choice(['Smoker', 'Non-Smoker', 'Former Smoker'], num_records, p=[0.25, 0.55, 0.2]),
        'Oxygen_Saturation': np.random.randint(82, 100, num_records),
        'Respiratory_Rate': np.random.randint(12, 32, num_records),
        'Heart_Rate': np.random.randint(60, 125, num_records),
        'Temperature': np.random.uniform(35.5, 40.0, num_records),
        'Malaria_Risk': malaria_risk,
        'TB_Incidence': tb_incidence,
        'Air_Quality': air_quality,
        'HIV_Prevalence': np.random.uniform(0.1, 25, num_records),
        'Healthcare_Access': np.random.choice(['Good', 'Moderate', 'Poor'], num_records, p=[0.3, 0.4, 0.3])
    }
    
    df = pd.DataFrame(data)
    df['Date'] = pd.to_datetime(df['Date'])
    return df

# Prediction Models
class DiseasePredictor:
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.regressor = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_cols = ['Age', 'Gender', 'BMI', 'Smoking_Status', 'Oxygen_Saturation',
                           'Respiratory_Rate', 'Heart_Rate', 'Temperature']
    
    def preprocess_data(self, df):
        """Preprocess data for training/prediction"""
        df_copy = df.copy()
        
        # Encode categorical variables
        categorical_cols = ['Gender', 'Smoking_Status']
        
        for col in categorical_cols:
            if col in df_copy.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_copy[col] = self.label_encoders[col].fit_transform(df_copy[col].astype(str))
                else:
                    df_copy[col] = self.label_encoders[col].transform(df_copy[col].astype(str))
        
        # Select features for prediction
        features = df_copy[[col for col in self.feature_cols if col in df_copy.columns]]
        
        return features
    
    def train_classifier(self, df, target):
        """Train disease prediction classifier"""
        features = self.preprocess_data(df)
        
        # Encode target
        if target not in self.label_encoders:
            self.label_encoders[target] = LabelEncoder()
            y = self.label_encoders[target].fit_transform(df[target])
        else:
            y = self.label_encoders[target].transform(df[target])
        
        # Scale features
        X_scaled = self.scaler.fit_transform(features)
        
        # Train classifier
        self.classifier.fit(X_scaled, y)
        self.is_trained = True
        
        return self.classifier
    
    def train_regressor(self, df, target):
        """Train hospital stay prediction regressor"""
        features = self.preprocess_data(df)
        y = df[target]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(features)
        
        # Train regressor
        self.regressor.fit(X_scaled, y)
        self.is_trained = True
        
        return self.regressor
    
    def predict_disease(self, patient_data):
        """Predict disease for a single patient"""
        features = self.preprocess_data(patient_data)
        X_scaled = self.scaler.transform(features)
        prediction = self.classifier.predict(X_scaled)
        
        # Decode prediction
        disease_pred = self.label_encoders['Disease'].inverse_transform(prediction)
        probabilities = self.classifier.predict_proba(X_scaled)
        
        return disease_pred[0], probabilities[0]
    
    def predict_stay_duration(self, patient_data):
        """Predict hospital stay duration"""
        features = self.preprocess_data(patient_data)
        X_scaled = self.scaler.transform(features)
        prediction = self.regressor.predict(X_scaled)
        return prediction[0]

# Load data function
def load_data_from_file(uploaded_file):
    """Load data from uploaded CSV or Excel file"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("Unsupported file format. Please upload CSV or Excel files.")
            return None
        
        # Map columns
        column_mapping = map_columns(df)
        
        # Rename columns if mapping exists
        if column_mapping:
            df = df.rename(columns=column_mapping)
        
        # Ensure Date column exists
        if 'Date' not in df.columns:
            # Try to find date columns
            date_cols = [col for col in df.columns if 'date' in col.lower() or 'admission' in col.lower()]
            if date_cols:
                df['Date'] = pd.to_datetime(df[date_cols[0]])
            else:
                # Add default Date column
                df['Date'] = pd.date_range(end=datetime.now(), periods=len(df))
        
        # Ensure Country column exists
        if 'Country' not in df.columns:
            # Try to find location/country columns
            location_cols = [col for col in df.columns if 'country' in col.lower() or 'location' in col.lower() or 'nation' in col.lower()]
            if location_cols:
                df['Country'] = df[location_cols[0]]
            else:
                # Add default Country column with African countries
                countries = list(AFRICAN_COUNTRIES.keys())
                df['Country'] = np.random.choice(countries, len(df))
        
        # Ensure required columns exist with defaults if missing
        default_columns = {
            'Disease': np.random.choice(['Asthma', 'COPD', 'Pneumonia', 'Bronchitis', 'Tuberculosis'], len(df)),
            'Severity': np.random.choice(['Mild', 'Moderate', 'Severe', 'Critical'], len(df)),
            'Outcome': np.random.choice(['Recovered', 'Improved', 'Stable', 'Deceased'], len(df)),
            'Gender': np.random.choice(['Male', 'Female'], len(df)),
            'Age': np.random.randint(1, 90, len(df))
        }
        
        for col, default_values in default_columns.items():
            if col not in df.columns:
                df[col] = default_values
        
        return df
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None

# Initialize session state
if 'data_source' not in st.session_state:
    st.session_state.data_source = 'synthetic'
if 'predictor' not in st.session_state:
    st.session_state.predictor = DiseasePredictor()
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

# Main app
st.markdown('<h1 class="main-header">🫁 African Respiratory Disease Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666;">Predictive Analytics for Respiratory Diseases in African Countries</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📂 Data Source")
data_source = st.sidebar.radio(
    "Select Data Source",
    ["Synthetic Data (Africa)", "Upload CSV/Excel", "Database Connection"],
    index=0 if st.session_state.data_source == 'synthetic' else 1 if st.session_state.data_source == 'upload' else 2
)

# Load data
if data_source == "Synthetic Data (Africa)":
    with st.sidebar.expander("⚙️ Generate Options", expanded=False):
        num_records = st.slider("Number of Records", 500, 10000, 2000, 500)
        if st.button("Regenerate Data"):
            st.cache_data.clear()
            df = generate_african_data(num_records)
            st.session_state.df = df
            st.session_state.data_source = 'synthetic'
            st.rerun()
    
    if 'df' not in st.session_state or st.session_state.data_source != 'synthetic':
        df = generate_african_data()
        st.session_state.df = df
        st.session_state.data_source = 'synthetic'
    else:
        df = st.session_state.df
    
    st.sidebar.success("✅ Using African synthetic data")

elif data_source == "Upload CSV/Excel":
    st.sidebar.markdown("### 📤 Upload File")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx', 'xls'],
        help="Upload CSV or Excel file with patient data"
    )
    
    if uploaded_file:
        df = load_data_from_file(uploaded_file)
        if df is not None:
            st.session_state.df = df
            st.session_state.data_source = 'upload'
            st.sidebar.success(f"✅ Loaded {len(df)} records")
            
            # Show column mapping
            with st.sidebar.expander("📋 Column Mapping"):
                st.write("Detected columns:")
                for col in df.columns:
                    st.write(f"- {col}")
    else:
        if 'df' not in st.session_state:
            st.session_state.df = generate_african_data(1000)
        df = st.session_state.df
        st.sidebar.info("Please upload a file or use synthetic data")

else:
    st.sidebar.markdown("### 🗄️ Database Configuration")
    st.sidebar.info("Database connection coming soon...")
    if 'df' not in st.session_state:
        st.session_state.df = generate_african_data(1000)
    df = st.session_state.df

# Data info - with error handling
st.sidebar.title("ℹ️ Data Info")
st.sidebar.metric("Total Records", len(df))

# Check if Country column exists before using it
if 'Country' in df.columns:
    st.sidebar.metric("Countries", len(df['Country'].unique()))
else:
    st.sidebar.metric("Countries", "N/A (Add Country column)")

if 'Date' in df.columns:
    st.sidebar.metric("Date Range", f"{df['Date'].min().date()} to {df['Date'].max().date()}")
else:
    st.sidebar.metric("Date Range", "N/A (Add Date column)")

# Sidebar filters - with error handling
st.sidebar.title("🔍 Filters")

# Date filter
if 'Date' in df.columns:
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(df['Date'].min().date(), df['Date'].max().date()),
        min_value=df['Date'].min().date(),
        max_value=df['Date'].max().date()
    )
else:
    date_range = (datetime.now().date() - timedelta(days=30), datetime.now().date())

# Country filter
if 'Country' in df.columns:
    country_filter = st.sidebar.multiselect(
        "Select Countries",
        options=sorted(df['Country'].unique()),
        default=sorted(df['Country'].unique())[:5] if len(df['Country'].unique()) > 5 else sorted(df['Country'].unique())
    )
else:
    country_filter = []
    st.sidebar.warning("No 'Country' column found. Add 'Country' to your data.")

# Disease filter
if 'Disease' in df.columns:
    disease_filter = st.sidebar.multiselect(
        "Select Diseases",
        options=df['Disease'].unique(),
        default=df['Disease'].unique()
    )
else:
    disease_filter = []

# Severity filter
if 'Severity' in df.columns:
    severity_filter = st.sidebar.multiselect(
        "Select Severity",
        options=df['Severity'].unique(),
        default=df['Severity'].unique()
    )
else:
    severity_filter = []

# Gender filter
if 'Gender' in df.columns:
    gender_filter = st.sidebar.multiselect(
        "Select Gender",
        options=df['Gender'].unique(),
        default=df['Gender'].unique()
    )
else:
    gender_filter = []

# Apply filters with error handling
mask = np.ones(len(df), dtype=bool)

if 'Date' in df.columns:
    mask = mask & (df['Date'].dt.date >= date_range[0]) & (df['Date'].dt.date <= date_range[1])

if 'Country' in df.columns and country_filter:
    mask = mask & (df['Country'].isin(country_filter))

if 'Disease' in df.columns and disease_filter:
    mask = mask & (df['Disease'].isin(disease_filter))

if 'Severity' in df.columns and severity_filter:
    mask = mask & (df['Severity'].isin(severity_filter))

if 'Gender' in df.columns and gender_filter:
    mask = mask & (df['Gender'].isin(gender_filter))

filtered_df = df[mask]

if filtered_df.empty:
    st.warning("No data matches the selected filters. Please adjust your filters.")
else:
    # Key Metrics
    st.subheader("📊 Key Metrics")
    
    # Calculate metrics dynamically
    metrics_cols = st.columns(4)
    col_idx = 0
    
    # Total Patients
    with metrics_cols[col_idx]:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(filtered_df):,}</div>
                <div class="metric-label">Total Patients</div>
            </div>
        """, unsafe_allow_html=True)
    col_idx += 1
    
    # Average Age
    if 'Age' in filtered_df.columns:
        with metrics_cols[col_idx]:
            avg_age = round(filtered_df['Age'].mean(), 1)
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_age}</div>
                    <div class="metric-label">Average Age</div>
                </div>
            """, unsafe_allow_html=True)
    col_idx += 1
    
    # Recovery Rate
    if 'Outcome' in filtered_df.columns and 'Recovered' in filtered_df['Outcome'].unique():
        with metrics_cols[col_idx]:
            recovery_rate = round((filtered_df[filtered_df['Outcome'] == 'Recovered'].shape[0] / len(filtered_df)) * 100, 1)
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{recovery_rate}%</div>
                    <div class="metric-label">Recovery Rate</div>
                </div>
            """, unsafe_allow_html=True)
    col_idx += 1
    
    # Countries
    if 'Country' in filtered_df.columns:
        with metrics_cols[col_idx]:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{len(filtered_df['Country'].unique())}</div>
                    <div class="metric-label">Countries</div>
                </div>
            """, unsafe_allow_html=True)
    
    # Prediction Section
    st.subheader("🧠 Disease Prediction & Analytics")
    
    tab1, tab2, tab3 = st.tabs(["📊 Data Analysis", "🔮 Disease Prediction", "📈 Visualizations"])
    
    with tab1:
        st.markdown("### 📊 Data Overview")
        
        # Show data info
        st.write(f"**Total Records:** {len(filtered_df)}")
        st.write(f"**Columns:** {', '.join(filtered_df.columns)}")
        
        # Show sample data
        st.dataframe(filtered_df.head(10), use_container_width=True)
        
        # Basic statistics
        if 'Age' in filtered_df.columns:
            st.markdown("#### Age Statistics")
            age_stats = filtered_df['Age'].describe()
            st.dataframe(age_stats, use_container_width=True)
    
    with tab2:
        st.markdown("### 🔮 Predict Disease and Hospital Stay")
        
        # Train model if not trained
        if not st.session_state.model_trained:
            with st.spinner("Training prediction models..."):
                try:
                    # Check if required columns exist
                    required_cols = ['Disease', 'Hospital_Stay_Days', 'Age', 'Gender', 'BMI', 
                                   'Smoking_Status', 'Oxygen_Saturation', 'Respiratory_Rate', 
                                   'Heart_Rate', 'Temperature']
                    
                    available_cols = [col for col in required_cols if col in filtered_df.columns]
                    
                    if 'Disease' in available_cols:
                        st.session_state.predictor.train_classifier(filtered_df, 'Disease')
                    else:
                        st.warning("'Disease' column not found. Skipping classifier training.")
                    
                    if 'Hospital_Stay_Days' in available_cols:
                        st.session_state.predictor.train_regressor(filtered_df, 'Hospital_Stay_Days')
                    else:
                        st.warning("'Hospital_Stay_Days' column not found. Skipping regressor training.")
                    
                    st.session_state.model_trained = True
                    st.success("✅ Models trained successfully!")
                except Exception as e:
                    st.error(f"Error training models: {str(e)}")
        
        # Patient input form
        st.markdown("#### Enter Patient Details for Prediction")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
            gender = st.selectbox("Gender", ['Male', 'Female'])
            bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.5)
        
        with col2:
            smoking = st.selectbox("Smoking Status", ['Smoker', 'Non-Smoker', 'Former Smoker'])
            oxygen_sat = st.slider("Oxygen Saturation (%)", 70, 100, 95)
            resp_rate = st.slider("Respiratory Rate", 8, 40, 18)
        
        with col3:
            heart_rate = st.slider("Heart Rate", 40, 150, 75)
            temp = st.slider("Temperature (°C)", 35.0, 41.0, 37.0, 0.1)
            if 'Country' in filtered_df.columns:
                country = st.selectbox("Country", sorted(filtered_df['Country'].unique()))
        
        # Make prediction
        if st.button("🔮 Predict Disease & Stay Duration", type="primary"):
            if st.session_state.model_trained:
                # Create patient data
                patient_data = pd.DataFrame({
                    'Age': [age],
                    'Gender': [gender],
                    'BMI': [bmi],
                    'Smoking_Status': [smoking],
                    'Oxygen_Saturation': [oxygen_sat],
                    'Respiratory_Rate': [resp_rate],
                    'Heart_Rate': [heart_rate],
                    'Temperature': [temp]
                })
                
                try:
                    # Predict disease
                    if hasattr(st.session_state.predictor.classifier, 'predict'):
                        disease, probabilities = st.session_state.predictor.predict_disease(patient_data)
                    else:
                        disease = "Model not trained for disease prediction"
                        probabilities = []
                    
                    # Predict stay duration
                    if hasattr(st.session_state.predictor.regressor, 'predict'):
                        stay_duration = st.session_state.predictor.predict_stay_duration(patient_data)
                    else:
                        stay_duration = "Model not trained for stay duration"
                    
                    # Display results
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                            <div class="prediction-card">
                                <div>Predicted Disease</div>
                                <div class="prediction-value">{disease}</div>
                                <div style="font-size: 0.9rem;">Based on patient data</div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                            <div class="prediction-card">
                                <div>Estimated Hospital Stay</div>
                                <div class="prediction-value">{stay_duration:.1f} days</div>
                                <div style="font-size: 0.9rem;">Treatment duration prediction</div>
                            </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        # Show top 3 disease probabilities
                        if len(probabilities) > 0:
                            disease_classes = st.session_state.predictor.label_encoders['Disease'].classes_
                            top_3_idx = np.argsort(probabilities)[-3:][::-1]
                            top_3 = [(disease_classes[i], probabilities[i]*100) for i in top_3_idx]
                            
                            st.markdown("##### Top Disease Probabilities")
                            for disease_name, prob in top_3:
                                st.progress(prob/100)
                                st.write(f"{disease_name}: {prob:.1f}%")
                    
                except Exception as e:
                    st.error(f"Prediction error: {str(e)}")
            else:
                st.warning("Please train the models first by loading data.")
    
    with tab3:
        st.markdown("### 📈 Visualizations")
        
        # Disease distribution
        if 'Disease' in filtered_df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                disease_counts = filtered_df['Disease'].value_counts().reset_index()
                disease_counts.columns = ['Disease', 'Count']
                fig1 = px.pie(disease_counts, values='Count', names='Disease',
                              title='Disease Distribution',
                              color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                if 'Severity' in filtered_df.columns:
                    severity_counts = filtered_df.groupby(['Disease', 'Severity']).size().reset_index(name='Count')
                    fig2 = px.bar(severity_counts, x='Disease', y='Count', color='Severity',
                                  title='Severity Levels by Disease',
                                  barmode='group',
                                  color_discrete_sequence=px.colors.qualitative.Set2)
                    st.plotly_chart(fig2, use_container_width=True)
        
        # Country analysis
        if 'Country' in filtered_df.columns:
            st.markdown("#### Country-wise Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                country_counts = filtered_df['Country'].value_counts().reset_index()
                country_counts.columns = ['Country', 'Count']
                fig3 = px.bar(country_counts, x='Country', y='Count',
                             title='Patient Distribution by Country',
                             color='Country',
                             color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig3, use_container_width=True)
            
            with col2:
                if 'Disease' in filtered_df.columns:
                    country_disease = filtered_df.groupby(['Country', 'Disease']).size().reset_index(name='Count')
                    fig4 = px.bar(country_disease, x='Country', y='Count', color='Disease',
                                 title='Diseases by Country',
                                 barmode='stack',
                                 color_discrete_sequence=px.colors.qualitative.Set2)
                    st.plotly_chart(fig4, use_container_width=True)
        
        # Clinical metrics
        if 'Disease' in filtered_df.columns:
            st.markdown("#### Clinical Metrics")
            available_metrics = ['Oxygen_Saturation', 'Respiratory_Rate', 'Temperature']
            available_metrics = [m for m in available_metrics if m in filtered_df.columns]
            
            if available_metrics:
                cols = st.columns(len(available_metrics))
                for idx, metric in enumerate(available_metrics):
                    with cols[idx]:
                        fig = px.box(filtered_df, x='Disease', y=metric,
                                    title=f'{metric} by Disease',
                                    color='Disease',
                                    color_discrete_sequence=px.colors.qualitative.Pastel)
                        st.plotly_chart(fig, use_container_width=True)
    
    # Export options
    st.subheader("📥 Export Data & Reports")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Download CSV"):
            csv = filtered_df.to_csv(index=False)
            b64 = base64.b64encode(csv.encode()).decode()
            href = f'<a href="data:file/csv;base64,{b64}" download="respiratory_data.csv">Download CSV</a>'
            st.markdown(href, unsafe_allow_html=True)
    
    with col2:
        if st.button("📈 Download Excel"):
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                filtered_df.to_excel(writer, sheet_name='Patients', index=False)
            b64 = base64.b64encode(output.getvalue()).decode()
            href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="respiratory_data.xlsx">Download Excel</a>'
            st.markdown(href, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p>🫁 Respiratory Disease Dashboard | Predictive Analytics</p>
        <p>Built with Streamlit, Scikit-learn, and Plotly</p>
        <p style="font-size: 0.8rem; margin-top: 10px;">
            <strong>Supported Features:</strong> Upload CSV/Excel | Machine Learning Predictions | Interactive Visualizations
        </p>
    </div>
""", unsafe_allow_html=True)