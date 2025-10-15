"""
COMPLETE ICU PREDICTION PIPELINE - MASTER SCRIPT
=================================================
This master script runs the entire pipeline from raw data to Power BI-ready dataset:
1. Data Cleaning & Preprocessing
2. Binary Column Encoding with Labels
3. Feature Engineering
4. Risk Scoring
5. Feature Scaling
6. Export for Power BI

Run this ONE script to prepare your complete dataset!
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

warnings.filterwarnings('ignore')

print("="*70)
print("ICU PREDICTION - COMPLETE DATA PIPELINE")
print("="*70)
print("This script will process your data end-to-end")
print("Estimated time: 2-5 minutes depending on dataset size")
print("="*70)

# ==========================================
# STEP 1: LOAD RAW DATA & INITIAL INSPECTION
# ==========================================
print("\n" + "="*70)
print("STEP 1: LOADING RAW DATA & INITIAL INSPECTION")
print("="*70)

df = pd.read_csv(r'C:\Data\Kaggle_Sirio_Libanes_ICU_Prediction_original.csv', delimiter=',')

# Dataset shape
print(f"\n📊 Dataset Shape:")
print(f"   Rows: {df.shape[0]:,}")
print(f"   Columns: {df.shape[1]:,}")

# Column names
print(f"\n📋 Column Names ({len(df.columns)} total):")
col_list = df.columns.tolist()
for i, col in enumerate(col_list[:20], 1):  # Show first 20
    print(f"   {i:2d}. {col}")
if len(col_list) > 20:
    print(f"   ... and {len(col_list) - 20} more columns")
print(f"\n   Full list: {col_list}")

# First 5 rows
print(f"\n📄 First 5 Rows:")
print(df.head().to_string())

# Last 5 rows
print(f"\n📄 Last 5 Rows:")
print(df.tail().to_string())

# Data types
print(f"\n🔤 Data Types:")
dtype_summary = df.dtypes.value_counts()
print(dtype_summary)
print(f"\nDetailed data types:")
print(df.dtypes.to_string())

# Basic info
print(f"\n📊 Dataset Info:")
df.info(verbose=True, show_counts=True)

# ==========================================
# STEP 1B: BASIC STATISTICS
# ==========================================
print("\n" + "="*70)
print("STEP 1B: DESCRIPTIVE STATISTICS")
print("="*70)

# Descriptive statistics for numeric columns
print(f"\n📈 Descriptive Statistics (Numeric Columns):")
print(df.describe().to_string())

# Additional statistics
print(f"\n📊 Additional Statistics:")
print(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"   Numeric Columns: {len(df.select_dtypes(include=[np.number]).columns)}")
print(f"   Object Columns: {len(df.select_dtypes(include=['object']).columns)}")
print(f"   Boolean Columns: {len(df.select_dtypes(include=['bool']).columns)}")

# Check for infinite values
numeric_cols = df.select_dtypes(include=[np.number]).columns
inf_counts = {}
for col in numeric_cols:
    inf_count = np.isinf(df[col]).sum()
    if inf_count > 0:
        inf_counts[col] = inf_count

if len(inf_counts) > 0:
    print(f"\n⚠️  Columns with infinite values:")
    for col, count in inf_counts.items():
        print(f"   • {col}: {count} infinite values")
else:
    print(f"\n✓ No infinite values detected")

print(f"\n✓ Initial data inspection complete")

# ==========================================
# STEP 2: BASIC DATA CLEANING
# ==========================================
print("\n" + "="*70)
print("STEP 2: BASIC DATA CLEANING")
print("="*70)

# Check for duplicates
duplicates_count = df.duplicated().sum()
print(f"Duplicate rows found: {duplicates_count}")

# Remove duplicates
if duplicates_count > 0:
    df = df.drop_duplicates()
    print(f"✓ Removed {duplicates_count} duplicates")
    print(f"✓ New shape: {df.shape}")

# Display missing values summary
missing_summary = df.isnull().sum()
missing_cols = missing_summary[missing_summary > 0]
if len(missing_cols) > 0:
    print(f"\nColumns with missing values: {len(missing_cols)}")
    print(f"Total missing values: {missing_summary.sum():,}")
else:
    print("\n✓ No missing values found")

# ==========================================
# STEP 3: FIX WINDOW COLUMN
# ==========================================
print("\n" + "="*70)
print("STEP 3: FIXING WINDOW COLUMN")
print("="*70)

def fix_window_value(value):
    """Convert WINDOW column values to standardized format"""
    if pd.isna(value):
        return value
    
    value = str(value).strip().upper()
    
    mapping = {
        '0-2': '0-2', '2-4': '2-4', '4-6': '4-6', '6-12': '6-12',
        'ABOVE_12': 'ABOVE_12', '>12': 'ABOVE_12',
        '4-FEB': '2-4', '2-APR': '2-4', '6-APR': '4-6',
        '4-JUN': '4-6', '12-JUN': '6-12', '6-DEC': '6-12',
        'ABOVE 12': 'ABOVE_12', 'ABOVE12': 'ABOVE_12',
    }
    
    return mapping.get(value, value)

if 'WINDOW' in df.columns:
    df['WINDOW'] = df['WINDOW'].apply(fix_window_value)
    
    # Create numeric version
    window_numeric_mapping = {'0-2': 1, '2-4': 2, '4-6': 3, '6-12': 4, 'ABOVE_12': 5}
    df['WINDOW_NUMERIC'] = df['WINDOW'].map(window_numeric_mapping)
    
    print(f"✓ WINDOW column standardized")
    print(f"✓ WINDOW_NUMERIC created")
    print(f"\nDistribution:")
    print(df['WINDOW'].value_counts().sort_index().to_string())
else:
    print("⚠️  WINDOW column not found")

# ==========================================
# STEP 4: FIX AGE_PERCENTIL COLUMN
# ==========================================
print("\n" + "="*70)
print("STEP 4: FIXING AGE_PERCENTIL COLUMN")
print("="*70)

def fix_age_percentil_value(value):
    """Convert AGE_PERCENTIL to standardized format"""
    if pd.isna(value):
        return value
    
    value = str(value).strip().upper().replace(' ', '')
    
    mapping = {
        '10TH': '10th', '20TH': '20th', '30TH': '30th', '40TH': '40th',
        '50TH': '50th', '60TH': '60th', '70TH': '70th', '80TH': '80th',
        '90TH': '90th', 'ABOVE90TH': 'Above 90th', 'ABOVE90': 'Above 90th',
        '>90TH': 'Above 90th', '>90': 'Above 90th',
    }
    
    if value in mapping:
        return mapping[value]
    if 'ABOVE' in value or '>' in value:
        return 'Above 90th'
    
    return value.lower().capitalize() if 'TH' in value else value

if 'AGE_PERCENTIL' in df.columns:
    df['AGE_PERCENTIL'] = df['AGE_PERCENTIL'].apply(fix_age_percentil_value)
    
    # Create numeric versions
    age_percentil_numeric_mapping = {
        '10th': 1, '20th': 2, '30th': 3, '40th': 4, '50th': 5,
        '60th': 6, '70th': 7, '80th': 8, '90th': 9, 'Above 90th': 10
    }
    df['AGE_PERCENTIL_NUMERIC'] = df['AGE_PERCENTIL'].map(age_percentil_numeric_mapping)
    
    age_percentil_value_mapping = {
        '10th': 10, '20th': 20, '30th': 30, '40th': 40, '50th': 50,
        '60th': 60, '70th': 70, '80th': 80, '90th': 90, 'Above 90th': 95
    }
    df['AGE_PERCENTIL_VALUE'] = df['AGE_PERCENTIL'].map(age_percentil_value_mapping)
    
    print(f"✓ AGE_PERCENTIL standardized")
    print(f"✓ AGE_PERCENTIL_NUMERIC created (1-10)")
    print(f"✓ AGE_PERCENTIL_VALUE created (10-95)")
else:
    print("⚠️  AGE_PERCENTIL column not found")

# ==========================================
# STEP 5: BINARY ENCODING WITH LABELS
# ==========================================
print("\n" + "="*70)
print("STEP 5: BINARY ENCODING WITH DESCRIPTIVE LABELS")
print("="*70)

# Define binary columns to encode
binary_columns_to_encode = [
    'AGE_ABOVE65', 'GENDER',
    'DISEASE GROUPING 1', 'DISEASE GROUPING 2', 'DISEASE GROUPING 3',
    'DISEASE GROUPING 4', 'DISEASE GROUPING 5', 'DISEASE GROUPING 6',
    'HTN', 'IMMUNOCOMPROMISED', 'OTHER', 'ICU'
]

# Universal binary mapping
binary_mapping = {
    0: 0, 1: 1, 0.0: 0, 1.0: 1, '0': 0, '1': 1,
    True: 1, False: 0, 'True': 1, 'False': 0,
    'TRUE': 1, 'FALSE': 0, 'true': 1, 'false': 0,
    'T': 1, 'F': 0, 't': 1, 'f': 0,
    'Yes': 1, 'No': 0, 'YES': 1, 'NO': 0,
    'yes': 1, 'no': 0, 'Y': 1, 'N': 0,
    'Male': 1, 'Female': 0, 'MALE': 1, 'FEMALE': 0,
    'male': 1, 'female': 0, 'M': 1, 'F': 0
}

# Custom labels for specific columns
label_mappings = {
    'GENDER': {0: 'Female', 1: 'Male'},
    'AGE_ABOVE65': {0: 'Age ≤65', 1: 'Age >65'},
    'ICU': {0: 'Not Admitted', 1: 'Admitted'},
    'HTN': {0: 'No HTN', 1: 'Has HTN'},
    'IMMUNOCOMPROMISED': {0: 'Not Immunocompromised', 1: 'Immunocompromised'},
    'OTHER': {0: 'No Other Conditions', 1: 'Has Other Conditions'}
}

default_label_mapping = {0: 'No', 1: 'Yes'}

# Encode columns
encoding_stats = []

for col in binary_columns_to_encode:
    if col in df.columns:
        binary_col = f"{col}_BINARY"
        label_col = f"{col}_LABEL"
        
        # Create binary version
        df[binary_col] = df[col].map(binary_mapping)
        
        # Fallback to numeric conversion if mapping failed
        if df[binary_col].isnull().sum() > df[col].isnull().sum():
            df[binary_col] = pd.to_numeric(df[col], errors='coerce').astype('Int64')
        
        # Create label version
        if col in label_mappings:
            df[label_col] = df[binary_col].map(label_mappings[col])
        else:
            df[label_col] = df[binary_col].map(default_label_mapping)
        
        # Track statistics
        count_0 = (df[binary_col] == 0).sum()
        count_1 = (df[binary_col] == 1).sum()
        pct_1 = (count_1 / (count_0 + count_1) * 100) if (count_0 + count_1) > 0 else 0
        
        encoding_stats.append({
            'Column': col,
            'Count_0': count_0,
            'Count_1': count_1,
            'Percentage_1': f"{pct_1:.1f}%"
        })
        
        print(f"✓ {col:<25} → {binary_col}, {label_col}")

print(f"\n✓ Encoded {len(encoding_stats)} binary columns")

# ==========================================
# STEP 6: CLINICAL FEATURE ENGINEERING
# ==========================================
print("\n" + "="*70)
print("STEP 6: CLINICAL FEATURE ENGINEERING")
print("="*70)

# Heart Rate features
heart_rate_cols = [col for col in df.columns if 'HEART' in col.upper() and 'RATE' in col.upper() and 'MEAN' in col.upper()]
if len(heart_rate_cols) > 0:
    hr_col = heart_rate_cols[0]
    df['HEART_RATE_NORMAL'] = ((df[hr_col] >= 60) & (df[hr_col] <= 100)).astype(int)
    df['HEART_RATE_STATUS'] = df[hr_col].apply(
        lambda x: 'Normal' if 60 <= x <= 100 else ('Low' if x < 60 else 'High') if pd.notna(x) else 'Unknown'
    )
    df['HEART_RATE_DEVIATION'] = df[hr_col] - 80
    print(f"✓ Heart rate features created from {hr_col}")

# Blood Pressure features
bp_cols = [col for col in df.columns if 'BLOODPRESSURE' in col.upper() and 'SYSTOLIC' in col.upper() and 'MEAN' in col.upper()]
if len(bp_cols) > 0:
    bp_col = bp_cols[0]
    df['BP_SYSTOLIC_NORMAL'] = ((df[bp_col] >= 90) & (df[bp_col] <= 120)).astype(int)
    df['BP_SYSTOLIC_STATUS'] = df[bp_col].apply(
        lambda x: 'Normal' if 90 <= x <= 120 else ('Low' if x < 90 else 'High') if pd.notna(x) else 'Unknown'
    )
    print(f"✓ Blood pressure features created from {bp_col}")

# Respiratory Rate features
resp_cols = [col for col in df.columns if 'RESPIRATORY' in col.upper() and 'RATE' in col.upper() and 'MEAN' in col.upper()]
if len(resp_cols) > 0:
    rr_col = resp_cols[0]
    df['RESP_RATE_NORMAL'] = ((df[rr_col] >= 12) & (df[rr_col] <= 20)).astype(int)
    df['RESP_RATE_STATUS'] = df[rr_col].apply(
        lambda x: 'Normal' if 12 <= x <= 20 else ('Low' if x < 12 else 'High') if pd.notna(x) else 'Unknown'
    )
    print(f"✓ Respiratory rate features created from {rr_col}")

# Temperature features
temp_cols = [col for col in df.columns if 'TEMPERATURE' in col.upper() and 'MEAN' in col.upper()]
if len(temp_cols) > 0:
    temp_col = temp_cols[0]
    df['TEMPERATURE_NORMAL'] = ((df[temp_col] >= 36.1) & (df[temp_col] <= 37.2)).astype(int)
    df['TEMPERATURE_STATUS'] = df[temp_col].apply(
        lambda x: 'Normal' if 36.1 <= x <= 37.2 else ('Low' if x < 36.1 else 'High') if pd.notna(x) else 'Unknown'
    )
    print(f"✓ Temperature features created from {temp_col}")

# Count abnormal vitals
abnormal_cols = [col for col in df.columns if '_NORMAL' in col]
if len(abnormal_cols) > 0:
    df['ABNORMAL_VITALS_COUNT'] = df[abnormal_cols].apply(lambda row: (row == 0).sum(), axis=1)
    print(f"✓ ABNORMAL_VITALS_COUNT created ({len(abnormal_cols)} vital signs tracked)")

# ==========================================
# STEP 7: RISK SCORING
# ==========================================
print("\n" + "="*70)
print("STEP 7: CREATING RISK SCORES")
print("="*70)

risk_components = []

# Age risk
if 'AGE_PERCENTIL_VALUE' in df.columns:
    df['AGE_RISK'] = df['AGE_PERCENTIL_VALUE'] / 100
    risk_components.append('AGE_RISK')
    print("✓ AGE_RISK component created")

# Vitals risk
if 'ABNORMAL_VITALS_COUNT' in df.columns:
    max_abnormal = df['ABNORMAL_VITALS_COUNT'].max()
    if max_abnormal > 0:
        df['VITALS_RISK'] = df['ABNORMAL_VITALS_COUNT'] / max_abnormal
        risk_components.append('VITALS_RISK')
        print("✓ VITALS_RISK component created")

# Comorbidities risk
comorbidity_cols = [col for col in df.columns if any(disease in col.upper() 
                    for disease in ['DISEASE', 'DIABETES', 'HTN', 'IMMUNOSUPPRESSION', 'IMMUNOCOMPROMISED'])]
comorbidity_cols = [col for col in comorbidity_cols if '_BINARY' not in col and '_LABEL' not in col]

if len(comorbidity_cols) > 0:
    df['COMORBIDITIES_COUNT'] = df[comorbidity_cols].sum(axis=1)
    max_comorbid = df['COMORBIDITIES_COUNT'].max()
    if max_comorbid > 0:
        df['COMORBIDITIES_RISK'] = df['COMORBIDITIES_COUNT'] / max_comorbid
        risk_components.append('COMORBIDITIES_RISK')
        print(f"✓ COMORBIDITIES_RISK component created ({len(comorbidity_cols)} conditions)")

# Calculate overall risk score
if len(risk_components) > 0:
    df['RISK_SCORE'] = df[risk_components].mean(axis=1) * 100
    df['RISK_CATEGORY'] = pd.cut(df['RISK_SCORE'], 
                                   bins=[0, 25, 50, 75, 100],
                                   labels=['Low', 'Medium', 'High', 'Critical'])
    
    print(f"✓ RISK_SCORE created (0-100 scale)")
    print(f"✓ RISK_CATEGORY created")
    print(f"\nRisk Distribution:")
    print(df['RISK_CATEGORY'].value_counts().to_string())
else:
    print("⚠️  No risk components available")

# ==========================================
# STEP 8: IMPUTE MISSING VALUES
# ==========================================
print("\n" + "="*70)
print("STEP 8: IMPUTING MISSING VALUES")
print("="*70)

# Store PATIENT_VISIT_IDENTIFIER
if 'PATIENT_VISIT_IDENTIFIER' in df.columns:
    patient_ids = df['PATIENT_VISIT_IDENTIFIER'].copy()
    print("✓ Preserved PATIENT_VISIT_IDENTIFIER")

# Sort by patient and window
if 'PATIENT_VISIT_IDENTIFIER' in df.columns and 'WINDOW' in df.columns:
    df = df.sort_values(['PATIENT_VISIT_IDENTIFIER', 'WINDOW'])
    print("✓ Data sorted by patient and time window")

# Forward fill within patient groups
if 'PATIENT_VISIT_IDENTIFIER' in df.columns:
    cols_to_ffill = [col for col in df.columns if col != 'PATIENT_VISIT_IDENTIFIER']
    df[cols_to_ffill] = df.groupby('PATIENT_VISIT_IDENTIFIER')[cols_to_ffill].ffill()
    print("✓ Forward fill completed within patient groups")
    
    # Verify PATIENT_VISIT_IDENTIFIER preserved
    if 'PATIENT_VISIT_IDENTIFIER' not in df.columns:
        df['PATIENT_VISIT_IDENTIFIER'] = patient_ids
        print("✓ Restored PATIENT_VISIT_IDENTIFIER")

# Get numeric columns for median imputation
exclude_patterns = ['_BINARY', '_LABEL', '_MISSING', 'IDENTIFIER', '_NUMERIC', '_CATEGORY', '_STATUS']
numeric_cols = df.select_dtypes(include=[np.number]).columns
cols_to_impute = [col for col in numeric_cols if not any(pattern in col for pattern in exclude_patterns)]

if len(cols_to_impute) > 0:
    print(f"✓ Imputing {len(cols_to_impute)} numeric columns with median")
    imputer = SimpleImputer(strategy='median')
    df[cols_to_impute] = imputer.fit_transform(df[cols_to_impute])
    print(f"✓ Imputation complete")
    print(f"✓ Remaining missing values: {df.isnull().sum().sum()}")

# ==========================================
# STEP 9: FEATURE SCALING
# ==========================================
print("\n" + "="*70)
print("STEP 9: FEATURE SCALING FOR MACHINE LEARNING")
print("="*70)

# Columns to exclude from scaling
exclude_from_scaling = ['_BINARY', '_LABEL', '_MISSING', 'IDENTIFIER', '_NUMERIC', 
                        '_CATEGORY', '_STATUS', 'ICU', 'GENDER']
numeric_cols = df.select_dtypes(include=[np.number]).columns
cols_to_scale = [col for col in numeric_cols if not any(pattern in col for pattern in exclude_from_scaling)]

print(f"Scaling {len(cols_to_scale)} features...")

# Create three types of scaling
scalers = {
    'StandardScaler': StandardScaler(),
    'MinMaxScaler': MinMaxScaler(),
    'RobustScaler': RobustScaler()
}

scaling_summary = []

for scaler_name, scaler in scalers.items():
    scaled_data = scaler.fit_transform(df[cols_to_scale])
    suffix = scaler_name.replace('Scaler', '').upper()
    scaled_cols = [f"{col}_{suffix}" for col in cols_to_scale]
    
    df_scaled = pd.DataFrame(scaled_data, columns=scaled_cols, index=df.index)
    df = pd.concat([df, df_scaled], axis=1)
    
    scaling_summary.append({
        'Scaler': scaler_name,
        'Features_Scaled': len(cols_to_scale),
        'Mean_After': df_scaled.mean().mean(),
        'Std_After': df_scaled.std().mean()
    })
    
    print(f"  ✓ {scaler_name}: Created {len(scaled_cols)} scaled features")

print(f"✓ Feature scaling complete")

# ==========================================
# STEP 10: CREATE DATE/TIME FEATURES
# ==========================================
print("\n" + "="*70)
print("STEP 10: CREATING DATE/TIME FEATURES FOR TRENDING")
print("="*70)

if 'WINDOW_NUMERIC' in df.columns:
    base_date = pd.Timestamp('2024-01-01')
    window_to_days = {1: 1, 2: 2, 3: 4, 4: 8, 5: 15}
    df['DAY_OFFSET'] = df['WINDOW_NUMERIC'].map(window_to_days)
    df['OBSERVATION_DATE'] = base_date + pd.to_timedelta(df['DAY_OFFSET'], unit='D')
    
    df['YEAR'] = df['OBSERVATION_DATE'].dt.year
    df['MONTH'] = df['OBSERVATION_DATE'].dt.month
    df['MONTH_NAME'] = df['OBSERVATION_DATE'].dt.strftime('%B')
    df['DAY'] = df['OBSERVATION_DATE'].dt.day
    df['DAY_OF_WEEK'] = df['OBSERVATION_DATE'].dt.day_name()
    
    print(f"✓ Date/time features created for 30-day trend analysis")
else:
    print("⚠️  WINDOW_NUMERIC not available for date features")

# ==========================================
# STEP 11: SAVE PROCESSED DATASET
# ==========================================
print("\n" + "="*70)
print("STEP 11: SAVING PROCESSED DATASET")
print("="*70)

# Save main dataset
output_file = r'C:\Data\Kaggle_ICU_PowerBI_Ready_COMPLETE.csv'
df.to_csv(output_file, index=False)
print(f"✓ Main dataset saved: {output_file}")

# Save binary encoding summary
if len(encoding_stats) > 0:
    encoding_df = pd.DataFrame(encoding_stats)
    encoding_file = r'C:\Data\Binary_Encoding_Summary.csv'
    encoding_df.to_csv(encoding_file, index=False)
    print(f"✓ Binary encoding summary saved: {encoding_file}")

# Save scaling summary
scaling_df = pd.DataFrame(scaling_summary)
scaling_file = r'C:\Data\Feature_Scaling_Summary.csv'
scaling_df.to_csv(scaling_file, index=False)
print(f"✓ Scaling summary saved: {scaling_file}")

# ==========================================
# STEP 12: GENERATE POWER BI DAX CODE
# ==========================================
print("\n" + "="*70)
print("STEP 12: GENERATING POWER BI DAX CODE")
print("="*70)

dax_measures = []

# Basic KPI measures
dax_measures.append("""
-- Total Patients
Total Patients = COUNTROWS(ICU_Data)

-- ICU Admissions
ICU Admissions = COUNTROWS(FILTER(ICU_Data, ICU_Data[ICU_BINARY] = 1))

-- ICU Rate
ICU Rate = 
DIVIDE(
    [ICU Admissions],
    [Total Patients],
    0
) * 100

-- Average Risk Score
Avg Risk Score = AVERAGE(ICU_Data[RISK_SCORE])

-- High-Risk Patients
High-Risk Patients = 
COUNTROWS(
    FILTER(
        ICU_Data,
        ICU_Data[RISK_CATEGORY] IN {"High", "Critical"}
    )
)
""")

# Measures for each binary column
for stat in encoding_stats:
    col = stat['Column']
    measure_name = col.replace(' ', '_').replace('-', '')
    binary_col = f"{col}_BINARY"
    
    dax_measures.append(f"""
-- {col} Metrics
% {measure_name} = 
DIVIDE(
    COUNTROWS(FILTER(ICU_Data, ICU_Data[{binary_col}] = 1)),
    COUNTROWS(ICU_Data),
    0
) * 100

Count_{measure_name} = 
COUNTROWS(FILTER(ICU_Data, ICU_Data[{binary_col}] = 1))
""")

# Save DAX code
dax_file = r'C:\Data\PowerBI_DAX_Measures_COMPLETE.txt'
with open(dax_file, 'w') as f:
    f.write("="*70 + "\n")
    f.write("POWER BI DAX MEASURES - COMPLETE SET\n")
    f.write("="*70 + "\n\n")
    f.write("Instructions:\n")
    f.write("1. Open Power BI Desktop\n")
    f.write("2. Import your dataset: Kaggle_ICU_PowerBI_Ready_COMPLETE.csv\n")
    f.write("3. Go to: Modeling > New Measure\n")
    f.write("4. Copy and paste each measure below\n\n")
    f.write("="*70 + "\n\n")
    
    for measure in dax_measures:
        f.write(measure)
        f.write("\n" + "-"*70 + "\n")

print(f"✓ DAX measures saved: {dax_file}")
print(f"✓ Generated {len(dax_measures)} DAX measures")

# ==========================================
# STEP 12B: SAVE EDA SUMMARY REPORT
# ==========================================
print("\n" + "="*70)
print("STEP 12B: SAVING EDA SUMMARY REPORT")
print("="*70)

# Create comprehensive EDA report
eda_report_file = r'C:\Data\EDA_Summary_Report.txt'

with open(eda_report_file, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("EXPLORATORY DATA ANALYSIS SUMMARY REPORT\n")
    f.write("ICU Prediction Dataset\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("="*70 + "\n\n")
    
    # Dataset Overview
    f.write("1. DATASET OVERVIEW\n")
    f.write("-"*70 + "\n")
    f.write(f"   Rows: {len(df):,}\n")
    f.write(f"   Columns: {len(df.columns):,}\n")
    f.write(f"   Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
    
    # Column Summary
    f.write("2. COLUMN CATEGORIES\n")
    f.write("-"*70 + "\n")
    f.write(f"   Binary encoded columns: {len([c for c in df.columns if '_BINARY' in c])}\n")
    f.write(f"   Label columns: {len([c for c in df.columns if '_LABEL' in c])}\n")
    f.write(f"   Scaled features (Standard): {len([c for c in df.columns if '_STANDARD' in c])}\n")
    f.write(f"   Scaled features (MinMax): {len([c for c in df.columns if '_MINMAX' in c])}\n")
    f.write(f"   Scaled features (Robust): {len([c for c in df.columns if '_ROBUST' in c])}\n\n")
    
    # Data Types
    f.write("3. DATA TYPES\n")
    f.write("-"*70 + "\n")
    dtype_counts = df.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        f.write(f"   {dtype}: {count} columns\n")
    f.write("\n")
    
    # Missing Values
    f.write("4. MISSING VALUES\n")
    f.write("-"*70 + "\n")
    total_missing = df.isnull().sum().sum()
    f.write(f"   Total missing values: {total_missing:,}\n")
    if total_missing > 0:
        missing_by_col = df.isnull().sum()
        missing_cols = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
        f.write(f"   Columns with missing: {len(missing_cols)}\n\n")
        f.write("   Top 10 columns with most missing:\n")
        for col, count in missing_cols.head(10).items():
            pct = (count / len(df)) * 100
            f.write(f"      {col}: {count:,} ({pct:.1f}%)\n")
    else:
        f.write("   No missing values!\n")
    f.write("\n")
    
    # Clinical Metrics
    f.write("5. KEY CLINICAL METRICS\n")
    f.write("-"*70 + "\n")
    
    if 'ICU_BINARY' in df.columns:
        icu_rate = df['ICU_BINARY'].mean() * 100
        f.write(f"   ICU Admission Rate: {icu_rate:.2f}%\n")
    
    if 'GENDER_BINARY' in df.columns:
        female_pct = ((df['GENDER_BINARY'] == 0).sum() / len(df)) * 100
        male_pct = ((df['GENDER_BINARY'] == 1).sum() / len(df)) * 100
        f.write(f"   Gender: Female {female_pct:.1f}%, Male {male_pct:.1f}%\n")
    
    if 'RISK_SCORE' in df.columns:
        f.write(f"   Risk Score: Mean={df['RISK_SCORE'].mean():.2f}, ")
        f.write(f"Median={df['RISK_SCORE'].median():.2f}, ")
        f.write(f"Range=[{df['RISK_SCORE'].min():.2f}, {df['RISK_SCORE'].max():.2f}]\n")
    
    if 'RISK_CATEGORY' in df.columns:
        f.write("\n   Risk Distribution:\n")
        for cat, count in df['RISK_CATEGORY'].value_counts().sort_index().items():
            pct = (count / len(df)) * 100
            f.write(f"      {cat}: {count:,} ({pct:.1f}%)\n")
    
    f.write("\n")
    
    # Descriptive Statistics
    f.write("6. DESCRIPTIVE STATISTICS (NUMERIC COLUMNS)\n")
    f.write("-"*70 + "\n")
    f.write(df.describe().to_string())
    f.write("\n\n")
    
    # Binary Column Summary
    if len(encoding_stats) > 0:
        f.write("7. BINARY COLUMN ENCODING SUMMARY\n")
        f.write("-"*70 + "\n")
        for stat in encoding_stats:
            f.write(f"   {stat['Column']}:\n")
            f.write(f"      0 (No): {stat['Count_0']:,}\n")
            f.write(f"      1 (Yes): {stat['Count_1']:,}\n")
            f.write(f"      Percentage: {stat['Percentage_1']}\n\n")
    
    # Window Distribution
    if 'WINDOW' in df.columns:
        f.write("8. TIME WINDOW DISTRIBUTION\n")
        f.write("-"*70 + "\n")
        for window, count in df['WINDOW'].value_counts().sort_index().items():
            pct = (count / len(df)) * 100
            f.write(f"   {window}: {count:,} ({pct:.1f}%)\n")
        f.write("\n")
    
    f.write("="*70 + "\n")
    f.write("END OF REPORT\n")
    f.write("="*70 + "\n")

print(f"✓ EDA summary report saved: {eda_report_file}")

# ==========================================
# STEP 13: COMPREHENSIVE EDA SUMMARY
# ==========================================
print("\n" + "="*70)
print("STEP 13: COMPREHENSIVE EXPLORATORY DATA ANALYSIS SUMMARY")
print("="*70)

# Final dataset shape
print(f"\n📊 FINAL DATASET OVERVIEW:")
print(f"   Shape: {df.shape}")
print(f"   Rows: {len(df):,}")
print(f"   Columns: {len(df.columns):,}")

# Final column list
print(f"\n📋 FINAL COLUMN LIST ({len(df.columns)} total):")
final_cols = df.columns.tolist()
for i, col in enumerate(final_cols[:30], 1):
    print(f"   {i:3d}. {col}")
if len(final_cols) > 30:
    print(f"   ... and {len(final_cols) - 30} more columns")

# Column categories
print(f"\n📂 COLUMN CATEGORIES:")
binary_cols = [c for c in df.columns if '_BINARY' in c]
label_cols = [c for c in df.columns if '_LABEL' in c]
status_cols = [c for c in df.columns if '_STATUS' in c]
normal_cols = [c for c in df.columns if '_NORMAL' in c]
risk_cols = [c for c in df.columns if 'RISK' in c]
scaled_standard = [c for c in df.columns if '_STANDARD' in c]
scaled_minmax = [c for c in df.columns if '_MINMAX' in c]
scaled_robust = [c for c in df.columns if '_ROBUST' in c]

print(f"   • Original data columns: {len(df.columns) - len(binary_cols) - len(label_cols) - len(scaled_standard) - len(scaled_minmax) - len(scaled_robust)}")
print(f"   • Binary encoded (_BINARY): {len(binary_cols)}")
print(f"   • Label columns (_LABEL): {len(label_cols)}")
print(f"   • Status columns (_STATUS): {len(status_cols)}")
print(f"   • Normal indicators (_NORMAL): {len(normal_cols)}")
print(f"   • Risk-related columns: {len(risk_cols)}")
print(f"   • StandardScaler features: {len(scaled_standard)}")
print(f"   • MinMaxScaler features: {len(scaled_minmax)}")
print(f"   • RobustScaler features: {len(scaled_robust)}")

# Data types summary
print(f"\n🔤 DATA TYPES SUMMARY:")
dtype_counts = df.dtypes.value_counts()
for dtype, count in dtype_counts.items():
    print(f"   • {dtype}: {count} columns")

# Missing values summary
print(f"\n❓ MISSING VALUES SUMMARY:")
total_missing = df.isnull().sum().sum()
print(f"   • Total missing values: {total_missing:,}")
if total_missing > 0:
    missing_by_col = df.isnull().sum()
    missing_cols = missing_by_col[missing_by_col > 0].sort_values(ascending=False)
    print(f"   • Columns with missing values: {len(missing_cols)}")
    print(f"\n   Top 10 columns with most missing values:")
    for col, count in missing_cols.head(10).items():
        pct = (count / len(df)) * 100
        print(f"      - {col}: {count:,} ({pct:.1f}%)")
else:
    print(f"   ✓ No missing values!")

# Final descriptive statistics
print(f"\n📈 FINAL DESCRIPTIVE STATISTICS:")
print(df.describe().to_string())

# Key clinical metrics summary
print(f"\n🏥 KEY CLINICAL METRICS:")

if 'ICU_BINARY' in df.columns:
    icu_rate = df['ICU_BINARY'].mean() * 100
    icu_count = df['ICU_BINARY'].sum()
    print(f"   • ICU Admission Rate: {icu_rate:.2f}% ({icu_count:,} patients)")

if 'GENDER_BINARY' in df.columns:
    female_count = (df['GENDER_BINARY'] == 0).sum()
    male_count = (df['GENDER_BINARY'] == 1).sum()
    female_pct = (female_count / len(df)) * 100
    male_pct = (male_count / len(df)) * 100
    print(f"   • Gender Distribution:")
    print(f"      - Female: {female_count:,} ({female_pct:.1f}%)")
    print(f"      - Male: {male_count:,} ({male_pct:.1f}%)")

if 'AGE_ABOVE65_BINARY' in df.columns:
    age_above_65 = df['AGE_ABOVE65_BINARY'].sum()
    age_above_65_pct = (age_above_65 / len(df)) * 100
    print(f"   • Age >65: {age_above_65:,} ({age_above_65_pct:.1f}%)")

if 'HTN_BINARY' in df.columns:
    htn_count = df['HTN_BINARY'].sum()
    htn_pct = (htn_count / len(df)) * 100
    print(f"   • Hypertension: {htn_count:,} ({htn_pct:.1f}%)")

if 'IMMUNOCOMPROMISED_BINARY' in df.columns:
    immuno_count = df['IMMUNOCOMPROMISED_BINARY'].sum()
    immuno_pct = (immuno_count / len(df)) * 100
    print(f"   • Immunocompromised: {immuno_count:,} ({immuno_pct:.1f}%)")

if 'RISK_SCORE' in df.columns:
    print(f"   • Risk Score:")
    print(f"      - Mean: {df['RISK_SCORE'].mean():.2f}")
    print(f"      - Median: {df['RISK_SCORE'].median():.2f}")
    print(f"      - Min: {df['RISK_SCORE'].min():.2f}")
    print(f"      - Max: {df['RISK_SCORE'].max():.2f}")

if 'RISK_CATEGORY' in df.columns:
    print(f"   • Risk Category Distribution:")
    for category, count in df['RISK_CATEGORY'].value_counts().sort_index().items():
        pct = (count / len(df)) * 100
        print(f"      - {category}: {count:,} ({pct:.1f}%)")

if 'ABNORMAL_VITALS_COUNT' in df.columns:
    print(f"   • Abnormal Vitals:")
    print(f"      - Mean count: {df['ABNORMAL_VITALS_COUNT'].mean():.2f}")
    print(f"      - Patients with ≥1 abnormal: {(df['ABNORMAL_VITALS_COUNT'] > 0).sum():,}")

if 'COMORBIDITIES_COUNT' in df.columns:
    print(f"   • Comorbidities:")
    print(f"      - Mean count: {df['COMORBIDITIES_COUNT'].mean():.2f}")
    print(f"      - Patients with ≥1 comorbidity: {(df['COMORBIDITIES_COUNT'] > 0).sum():,}")

# Window distribution
if 'WINDOW' in df.columns:
    print(f"\n⏱️  TIME WINDOW DISTRIBUTION:")
    for window, count in df['WINDOW'].value_counts().sort_index().items():
        pct = (count / len(df)) * 100
        print(f"   • {window}: {count:,} ({pct:.1f}%)")

# Memory usage
print(f"\n💾 MEMORY USAGE:")
memory_mb = df.memory_usage(deep=True).sum() / 1024**2
print(f"   • Total: {memory_mb:.2f} MB")
print(f"   • Per row: {memory_mb / len(df) * 1024:.2f} KB")

print(f"\n✓ Comprehensive EDA summary complete")

# ==========================================
# STEP 14: FINAL SUMMARY & STATISTICS
# ==========================================
print("\n" + "="*70)
print("STEP 14: FINAL PIPELINE SUMMARY")
print("="*70)

print(f"""
📊 DATASET STATISTICS:
   • Total Rows: {len(df):,}
   • Total Columns: {len(df.columns):,}
   • Missing Values: {df.isnull().sum().sum():,}

🔢 BINARY ENCODING:
   • Binary columns encoded: {len(encoding_stats)}
   • Columns with _BINARY suffix: {len([c for c in df.columns if '_BINARY' in c])}
   • Columns with _LABEL suffix: {len([c for c in df.columns if '_LABEL' in c])}

🏥 CLINICAL FEATURES:
   • Vital signs status: {len([c for c in df.columns if '_STATUS' in c])}
   • Normal indicators: {len([c for c in df.columns if '_NORMAL' in c])}
   • Risk scoring: {'✓' if 'RISK_SCORE' in df.columns else '✗'}

📈 FEATURE ENGINEERING:
   • Scaled features (3 scalers): {len(cols_to_scale) * 3}
   • Date/time features: {len([c for c in df.columns if c in ['OBSERVATION_DATE', 'YEAR', 'MONTH', 'DAY']])}
   • Comorbidities tracking: {'✓' if 'COMORBIDITIES_COUNT' in df.columns else '✗'}
""")

if 'ICU_BINARY' in df.columns:
    icu_rate = df['ICU_BINARY'].mean() * 100
    print(f"🎯 ICU ADMISSION RATE: {icu_rate:.2f}%")

if 'GENDER_BINARY' in df.columns:
    print(f"\n👥 GENDER DISTRIBUTION:")
    print(df['GENDER_LABEL'].value_counts().to_string())

if 'RISK_CATEGORY' in df.columns:
    print(f"\n⚠️  RISK DISTRIBUTION:")
    print(df['RISK_CATEGORY'].value_counts().to_string())

print(f"\n📁 FILES CREATED:")
print(f"   1. {output_file}")
print(f"   2. {encoding_file}")
print(f"   3. {scaling_file}")
print(f"   4. {dax_file}")
print(f"   5. {eda_report_file}")
print(f"\n   Total files: 5")

print(f"\n✨ NEXT STEPS:")
print(f"   1. Open Power BI Desktop")
print(f"   2. Import: Kaggle_ICU_PowerBI_Ready_COMPLETE.csv")
print(f"   3. Copy DAX measures from: PowerBI_DAX_Measures_COMPLETE.txt")
print(f"   4. Build your dashboards using:")
print(f"      • _BINARY columns for calculations")
print(f"      • _LABEL columns for visualizations")
print(f"   5. Refer to the Power BI Implementation Guide for detailed instructions")

print("\n" + "="*70)
print("🎉 PIPELINE COMPLETE - DATA READY FOR POWER BI!")
print("="*70)

# ==========================================
# STEP 15: VERIFICATION CHECKS
# ==========================================
print("\n" + "="*70)
print("STEP 15: VERIFICATION CHECKS")
print("="*70)

checks_passed = 0
checks_total = 0

# Check 1: PATIENT_VISIT_IDENTIFIER preserved
checks_total += 1
if 'PATIENT_VISIT_IDENTIFIER' in df.columns:
    print("✅ PATIENT_VISIT_IDENTIFIER preserved")
    checks_passed += 1
else:
    print("❌ PATIENT_VISIT_IDENTIFIER missing")

# Check 2: No missing values in key columns
checks_total += 1
if 'ICU_BINARY' in df.columns and df['ICU_BINARY'].isnull().sum() == 0:
    print("✅ ICU_BINARY has no missing values")
    checks_passed += 1
else:
    print("⚠️  ICU_BINARY has missing values or doesn't exist")

# Check 3: All binary columns are 0/1
checks_total += 1
binary_cols = [c for c in df.columns if '_BINARY' in c]
all_valid = True
for col in binary_cols:
    unique_vals = df[col].dropna().unique()
    if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
        all_valid = False
        break

if all_valid and len(binary_cols) > 0:
    print(f"✅ All {len(binary_cols)} binary columns contain only 0/1")
    checks_passed += 1
else:
    print("⚠️  Some binary columns have unexpected values")

# Check 4: Risk scores in valid range
checks_total += 1
if 'RISK_SCORE' in df.columns:
    risk_min = df['RISK_SCORE'].min()
    risk_max = df['RISK_SCORE'].max()
    if 0 <= risk_min and risk_max <= 100:
        print(f"✅ Risk scores in valid range: {risk_min:.1f} to {risk_max:.1f}")
        checks_passed += 1
    else:
        print(f"⚠️  Risk scores outside expected range: {risk_min:.1f} to {risk_max:.1f}")
else:
    print("⚠️  RISK_SCORE column not found")

# Check 5: Scaled features created
checks_total += 1
scaled_cols = [c for c in df.columns if any(suffix in c for suffix in ['_STANDARD', '_MINMAX', '_ROBUST'])]
if len(scaled_cols) > 0:
    print(f"✅ {len(scaled_cols)} scaled features created")
    checks_passed += 1
else:
    print("⚠️  No scaled features found")

print(f"\n📊 Verification: {checks_passed}/{checks_total} checks passed")

if checks_passed == checks_total:
    print("✅ All quality checks passed!")
else:
    print("⚠️  Some quality checks failed - please review above")

print("\n" + "="*70)
print("Script execution completed successfully!")
print("="*70)