import pandas as pd
import os

# Define the paths to the datasets
train_file_path = '/content/train.csv'
test_file_path = '/content/test.csv'

# Check if the files exist before attempting to load
if os.path.exists(train_file_path) and os.path.exists(test_file_path):
    # Load the datasets into pandas DataFrames
    train_df = pd.read_csv(train_file_path)
    test_df = pd.read_csv(test_file_path)

    print("Datasets loaded successfully!")
    display(train_df.head())
    display(test_df.head())
else:
    print("Train or test CSV file not found in the /content/ directory. Please ensure they are uploaded.")

# =========================================================
# Data Understanding & Initial Exploration
# =========================================================

# Shapes and column overview
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)
print("\nTrain columns:", list(train_df.columns))
print("Test columns:", list(test_df.columns))

# Dataset info
print("\n--- Train Data Info ---")
train_df.info()
print("\n--- Test Data Info ---")
test_df.info()

# Quick look at missing values
def missing_summary(df):
    missing = df.isnull().sum()
    percent = (missing / len(df)) * 100
    return pd.DataFrame({
        "Missing Values": missing,
        "Missing %": percent.round(2)
    }).sort_values(by="Missing %", ascending=False)

print("\n--- Missing Values (Train) ---")
display(missing_summary(train_df))

print("\n--- Missing Values (Test) ---")
display(missing_summary(test_df))

# Summary statistics (numeric only)
print("\n--- Numeric Summary (Train) ---")
display(train_df.describe().T)

print("\n--- Numeric Summary (Test) ---")
display(test_df.describe().T)

# Check for duplicate Employee IDs
id_col_candidates = [c for c in train_df.columns if "id" in c.lower() or "employee" in c.lower()]
print("\nCandidate ID columns:", id_col_candidates)

for col in id_col_candidates:
    dup_count = train_df[col].duplicated().sum()
    print(f"Duplicate count in train['{col}']: {dup_count}")

# Value distributions for key columns
categorical_cols = ['Gender', 'Company Type', 'WFH Setup Available']
for col in categorical_cols:
    if col in train_df.columns:
        print(f"\n--- {col} Distribution ---")
        display(train_df[col].value_counts(normalize=True).mul(100).round(2).to_frame('%'))

# Target variable distribution
if 'Burn Rate' in train_df.columns:
    print("\n--- Burn Rate Summary ---")
    display(train_df['Burn Rate'].describe())


# ==========================================
# 📦 Generate EDA Summary Data (Tabular Form)
# ==========================================


# ---------- 1. Gender Distribution ----------
gender_dist = (
    train_df['Gender']
    .value_counts(normalize=True)
    .mul(100)
    .reset_index()
    .rename(columns={'index': 'Gender', 'Gender': 'Percentage'})
)
gender_dist['Count'] = train_df['Gender'].value_counts().values
print("\n--- Gender Distribution ---")
display(gender_dist)

# ---------- 2. Company Type Distribution ----------
company_type_dist = (
    train_df['Company Type']
    .value_counts(normalize=True)
    .mul(100)
    .reset_index()
    .rename(columns={'index': 'Company Type', 'Company Type': 'Percentage'})
)
company_type_dist['Count'] = train_df['Company Type'].value_counts().values
print("\n--- Company Type Distribution ---")
display(company_type_dist)

# ---------- 3. WFH Setup Distribution ----------
wfh_dist = (
    train_df['WFH Setup Available']
    .value_counts(normalize=True)
    .mul(100)
    .reset_index()
    .rename(columns={'index': 'WFH Setup Available', 'WFH Setup Available': 'Percentage'})
)
wfh_dist['Count'] = train_df['WFH Setup Available'].value_counts().values
print("\n--- WFH Setup Available Distribution ---")
display(wfh_dist)

# ---------- 4. Missing Value Summary ----------
missing_summary = (
    train_df.isna().sum().reset_index(name='Missing Values')
)
missing_summary['Missing %'] = (missing_summary['Missing Values'] / len(train_df) * 100).round(2)
missing_summary = missing_summary[missing_summary['Missing Values'] > 0].sort_values('Missing %', ascending=False)
print("\n--- Missing Values Summary ---")
display(missing_summary)

# ---------- 5. Outlier Summary ----------
numeric_cols = ['Designation', 'Resource Allocation', 'Mental Fatigue Score', 'Burn Rate']
outlier_summary = []

for col in numeric_cols:
    Q1, Q3 = train_df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    outliers = ((train_df[col] < lower) | (train_df[col] > upper)).sum()
    outlier_summary.append({
        'Feature': col,
        'Outlier Count': outliers,
        'Outlier %': round(outliers / len(train_df) * 100, 2)
    })
outlier_summary = pd.DataFrame(outlier_summary)
print("\n--- Outlier Summary ---")
display(outlier_summary)

# ---------- 6. Numeric Summary ----------
numeric_summary = train_df[numeric_cols].describe().T
numeric_summary['IQR'] = numeric_summary['75%'] - numeric_summary['25%']
print("\n--- Numeric Summary ---")
display(numeric_summary)

# ---------- 7. Correlation Matrix ----------
corr_matrix = train_df[numeric_cols].corr().round(2)
print("\n--- Correlation Matrix ---")
display(corr_matrix)

# ---------- 8. Burn Rate Grouped Insights ----------
burn_gender = train_df.groupby('Gender')['Burn Rate'].mean().reset_index().rename(columns={'Burn Rate':'Avg Burn Rate'})
burn_company = train_df.groupby('Company Type')['Burn Rate'].mean().reset_index().rename(columns={'Burn Rate':'Avg Burn Rate'})
burn_wfh = train_df.groupby('WFH Setup Available')['Burn Rate'].mean().reset_index().rename(columns={'Burn Rate':'Avg Burn Rate'})

print("\n--- Burn Rate by Gender ---")
display(burn_gender)
print("\n--- Burn Rate by Company Type ---")
display(burn_company)
print("\n--- Burn Rate by WFH Setup ---")
display(burn_wfh)

# ---------- Export all summaries ----------
eda_summaries = {
    "gender_dist": gender_dist,
    "company_type_dist": company_type_dist,
    "wfh_dist": wfh_dist,
    "missing_summary": missing_summary,
    "outlier_summary": outlier_summary,
    "numeric_summary": numeric_summary,
    "corr_matrix": corr_matrix,
    "burn_gender": burn_gender,
    "burn_company": burn_company,
    "burn_wfh": burn_wfh
}

# Save each summary to CSV for reference or to feed back to ChatGPT
os.makedirs("eda_outputs", exist_ok=True)
for name, df in eda_summaries.items():
    df.to_csv(f"eda_outputs/{name}.csv", index=False)

print("\n✅ All summary datasets exported to 'eda_outputs/' folder.")


# ---------- Missing Values Summary ----------
# Calculate missing values and their percentage
missing_summary = (
    train_df.isna().sum().reset_index(name='Missing Values')
)
missing_summary.rename(columns={'index': 'Feature'}, inplace=True)
missing_summary['Missing %'] = (
    missing_summary['Missing Values'] / len(train_df) * 100
).round(2)

# Filter only features with missing values
missing_summary = missing_summary[
    missing_summary['Missing Values'] > 0
].sort_values('Missing %', ascending=False)

# Display styled summary
display(
    missing_summary.style
    .background_gradient(cmap="Reds")
    .set_caption("Missing Values Summary")
)

# ---------- Outlier Summary ----------
# Define numeric columns to check for outliers
numeric_cols = ['Designation', 'Resource Allocation', 'Mental Fatigue Score', 'Burn Rate']
outlier_summary = []

# Loop through each numeric column
for col in numeric_cols:
    Q1, Q3 = train_df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count outliers
    outlier_count = ((train_df[col] < lower_bound) | (train_df[col] > upper_bound)).sum()
    outlier_percent = round(outlier_count / len(train_df) * 100, 2)

    # Append results
    outlier_summary.append({
        'Feature': col,
        'Outlier Count': outlier_count,
        'Outlier %': outlier_percent
    })

# Convert to DataFrame
outlier_summary_df = pd.DataFrame(outlier_summary)

# Display styled summary
display(
    outlier_summary_df.style
    .background_gradient(cmap="Blues")
    .set_caption("Outlier Summary")
)


# Visualization Libraries
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['figure.figsize'] = (8, 5)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# Ensure the output directory exists
output_dir = "/content/"
os.makedirs(output_dir, exist_ok=True)

# Gender Distribution
plt.figure()
sns.countplot(data=train_df, x='Gender', palette='pastel')
plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(output_dir, "gender_distribution.png"))
#plt.close()

#Company Type Distribution
plt.figure()
sns.countplot(data=train_df, x='Company Type', palette='muted')
plt.title("Company Type Distribution")
plt.xlabel("Company Type")
plt.ylabel("Count")
plt.tight_layout()
#plt.savefig(os.path.join(output_dir, "company_type_distribution.png"))
#plt.close()

#WFH Setup Availability
plt.figure()
sns.countplot(data=train_df, x='WFH Setup Available', palette='Set2')
plt.title("WFH Setup Availability")
plt.xlabel("WFH Setup Available")
plt.ylabel("Count")
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(output_dir, "wfh_setup_availability.png"))
#plt.close()

#Burn Rate Distribution
plt.figure()
sns.histplot(train_df['Burn Rate'].dropna(), kde=True, color='teal')
plt.title("Distribution of Burn Rate")
plt.xlabel("Burn Rate")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(output_dir, "burn_rate_distribution.png"))
#plt.close()

# Correlation Heatmap (Numeric Features)
plt.figure(figsize=(6,5))
numeric_cols = ['Designation', 'Resource Allocation', 'Mental Fatigue Score', 'Burn Rate']
sns.heatmap(train_df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix of Numeric Variables")
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
#plt.close()

# Burn Rate by WFH Setup
plt.figure()
sns.barplot(
    data=train_df,
    x='WFH Setup Available',
    y='Burn Rate',
    estimator='mean',
    errorbar=None,
    palette='cool'
)
plt.title("Average Burn Rate by WFH Setup")
plt.xlabel("WFH Setup")
plt.ylabel("Average Burn Rate")
plt.tight_layout()
plt.show()
#plt.savefig(os.path.join(output_dir, "burn_rate_by_wfh.png"))
#plt.close()

print(f"Charts saved to {output_dir}")



from datetime import datetime
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

train = train_df.copy()
test  = test_df.copy()

# Conservative imputation strategy:
# - For numeric fields (Resource Allocation, Mental Fatigue Score) we use median imputation
# - For Burn Rate (target) we will NOT impute in train; instead we'll keep rows with missing target separate.
# - Created boolean indicators for originally-missing values so model can learn missingness signals.

for col in ['Resource Allocation', 'Mental Fatigue Score']:
    train[col + '_missing'] = train[col].isnull()
    test[col + '_missing']  = test[col].isnull()

#Separating out train rows with missing target (Burn Rate) so they are not used for supervised training
train_with_target = train[train['Burn Rate'].notnull()].reset_index(drop=True)
train_without_target = train[train['Burn Rate'].isnull()].reset_index(drop=True)
print("Train rows with target:", train_with_target.shape[0])
print("Train rows without target (kept aside):", train_without_target.shape[0])

# Deriving tenure feature from Date of Joining
# Parse date and compute tenure in years relative to a reference date (use today's date)
def compute_tenure(df, date_col='Date of Joining', ref_date=None):
    # parse date column (be permissive)
    df[date_col + '_dt'] = pd.to_datetime(df[date_col], errors='coerce')
    if ref_date is None:
        ref_date = pd.Timestamp.today()
    df['tenure_years'] = (ref_date - df[date_col + '_dt']).dt.days / 365.25
    # if some dates failed to parse, create an indicator
    df['doj_missing'] = df[date_col + '_dt'].isnull()
    return df

# apply to train_with_target, train_without_target, and test
ref_date = pd.Timestamp.today()
train_with_target = compute_tenure(train_with_target, ref_date=ref_date)
train_without_target = compute_tenure(train_without_target, ref_date=ref_date)
test = compute_tenure(test, ref_date=ref_date)

# Identify feature sets
id_col = 'Employee ID'
target_col = 'Burn Rate'

categorical_cols = ['Gender', 'Company Type', 'WFH Setup Available']
# keep the newly created missing flags and tenure in numeric columns
numeric_cols = [
    'Designation',
    'Resource Allocation',
    'Mental Fatigue Score',
    'tenure_years'
]
# include missing flag columns as numeric features too (0/1)
numeric_cols += ['Resource Allocation_missing', 'Mental Fatigue Score_missing', 'doj_missing']

# Build preprocessing pipeline
# - Numeric pipeline: median impute (for Resource Allocation, Mental Fatigue Score, tenure if needed) + StandardScaler
# - Categorical pipeline: OneHotEncoder (handle_unknown='ignore')
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),   # fills remaining numeric NaNs (should be none for test but safe)
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),  # if any unexpected missing
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # Corrected parameter
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ],
    remainder='drop'  # drop any other columns
)

#Fit preprocessor on training data (only rows with target) and transform train/test
X_train = train_with_target.drop(columns=[id_col, 'Date of Joining', 'Date of Joining_dt', target_col, 'Policy Start Date_dt'] , errors='ignore')
# ensure columns used by transformer exist in X_train
# If some expected cols aren't present (unlikely), raise an informative error
missing_expected = [c for c in numeric_cols + categorical_cols if c not in X_train.columns]
if missing_expected:
    raise KeyError(f"Missing expected columns prior to preprocessing: {missing_expected}")

# Fit transformer
preprocessor.fit(X_train)

# Transform datasets
X_train_transformed = preprocessor.transform(X_train)
# create DataFrame with column names (numeric cols + encoded categorical names)
encoded_cat_cols = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols).tolist()
final_feature_names = numeric_cols + encoded_cat_cols
X_train_df = pd.DataFrame(X_train_transformed, columns=final_feature_names, index=train_with_target.index)

# Prepare test X (drop ID and raw date col)
X_test_input = test.drop(columns=[id_col, 'Date of Joining', 'Date of Joining_dt'], errors='ignore')
X_test_transformed = preprocessor.transform(X_test_input)
X_test_df = pd.DataFrame(X_test_transformed, columns=final_feature_names, index=test.index)

#Prepare target arrays
y_train = train_with_target[target_col].astype(float).reset_index(drop=True)

# Persist processed artifacts for modeling
X_train_df.to_csv("neuro_X_train_features.csv", index=False)
X_test_df.to_csv("neuro_X_test_features.csv", index=False)
train_with_target[[id_col, target_col]].to_csv("neuro_train_with_target_ids.csv", index=False)
train_without_target.to_csv("neuro_train_without_target.csv", index=False)  # kept for future prediction/labeling
joblib.dump(preprocessor, "neuro_preprocessor_pipeline.pkl")

print("Saved: neuro_X_train_features.csv, neuro_X_test_features.csv, neuro_preprocessor_pipeline.pkl")

# Quick sanity checks: shapes and sample rows
print("X_train shape:", X_train_df.shape)
print("X_test shape: ", X_test_df.shape)
display(X_train_df.head())
display(X_test_df.head())


#model training and evaluation
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
import joblib

# Load processed data
X_train = pd.read_csv("neuro_X_train_features.csv")
y_train = pd.read_csv("neuro_train_with_target_ids.csv")["Burn Rate"]

# Train-validation split
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
}

#Function to evaluate models
def evaluate_model(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    r2 = r2_score(y_val, preds)
    return mae, rmse, r2, model

# Evaluate all
results = []
for name, model in models.items():
    mae, rmse, r2, fitted = evaluate_model(model, X_tr, y_tr, X_val, y_val)
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R²": r2
    })

results_df = pd.DataFrame(results).sort_values("RMSE")
display(results_df)

# @title
# Visualize model comparison (publication-ready)
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.figure(figsize=(9, 5))
sns.barplot(x="Model", y="RMSE", data=results_df, palette="Blues_d")
plt.title("Model Comparison — RMSE", fontsize=14, weight="bold")
plt.ylabel("RMSE (Lower is Better)")
plt.xlabel("")
plt.xticks(rotation=15)
plt.tight_layout()
#plt.show()
plt.savefig('model_comparison_r2.png', bbox_inches='tight')
plt.close()

#Best model selection
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
best_model.fit(X_train, y_train)

# Save best model
joblib.dump(best_model, f"best_model_{best_model_name.replace(' ', '_').lower()}.pkl")
print(f"Best model saved: {best_model_name}")

# feature importance visualization for tree-based models
if hasattr(best_model, "feature_importances_"):
    feature_importance = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)[:15]
    print(feature_importance)
    plt.figure(figsize=(8,5))
    sns.barplot(x=feature_importance.values, y=feature_importance.index, palette="viridis")
    plt.title(f"Top 15 Feature Importances — {best_model_name}", fontsize=13, weight="bold")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.show()


!pip install shap --quiet


import shap
import pickle
import pandas as pd
import joblib # Import joblib

# Load model and test data
model_path = "best_model_gradient_boosting.pkl"
X_test_path = "neuro_X_test_features.csv"

# Correctly load the model using joblib.load
best_model = joblib.load(model_path)

X_test = pd.read_csv(X_test_path)
display(X_test.head())

# Create SHAP Tree Explainer
explainer = shap.TreeExplainer(best_model)

# Compute SHAP values for test data
shap_values = explainer.shap_values(X_test)

# Global importance plot
shap.summary_plot(shap_values, X_test, plot_type="bar")
plt.savefig('shap_global_importance_bar.png', bbox_inches='tight')
plt.close()

shap.summary_plot(shap_values, X_test)

# Pick one sample
index = 5  # change this to any index you want

shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[index,:], X_test.iloc[index,:])

!pip install lime --quiet
from lime import lime_tabular
import matplotlib.pyplot as plt # Import matplotlib

explainer_lime = lime_tabular.LimeTabularExplainer(
    training_data = X_test.values,
    feature_names = X_test.columns,
    mode = "regression"
)

i = 10  # Example index
exp = explainer_lime.explain_instance(X_test.iloc[i].values, best_model.predict)

# Save the LIME plot figure
fig = exp.as_pyplot_figure() # Get the figure object
fig.savefig('/content/lime_employee_example.png', bbox_inches='tight') # Save the figure
plt.close(fig) # Close the figure after saving

exp.show_in_notebook(show_table=True) # Display the plot and table in notebook



# === Convert to DataFrame for inspection ===
shap_df = pd.DataFrame(shap_values, columns=X_test.columns)
shap_summary = shap_df.abs().mean().sort_values(ascending=False)
print("=== Mean Absolute SHAP Values (Feature Importance) ===")
print(shap_summary)


# @title
# Summary (bar) plot — global importance
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("Global Feature Importance (SHAP Values)")
plt.tight_layout()
plt.savefig("shap_outputs/shap_global_importance_bar.png", dpi=300)
plt.close()

# SHAP summary (dot) plot — global distribution of effects
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.title("Feature Impact on Burnout Predictions (SHAP Summary)")
plt.tight_layout()
plt.savefig("shap_outputs/shap_summary_plot.png", dpi=300)
plt.close()

# Optional: dependence plot for top 2 important features
top_features = shap_summary.head(2).index.tolist()
for feature in top_features:
    plt.figure()
    shap.dependence_plot(feature, shap_values, X_test, show=False)
    plt.title(f"Dependence of {feature} on Burnout Prediction")
    plt.tight_layout()
    plt.savefig(f"shap_outputs/shap_dependence_{feature}.png", dpi=300)
    plt.close()

print(f"✅ All SHAP plots saved to: {os.path.abspath('shap_outputs/')}")

# @title
from IPython.core.display import display, HTML
import base64

# Helper function to embed charts inline
def embed_image(filename, caption):
    try:
        with open(filename, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        return f"""
        <div style="text-align:center; margin: 20px 0;">
            <img src="data:image/png;base64,{data}" alt="{caption}" style="width:80%; border-radius:10px; box-shadow:0 0 10px rgba(0,0,0,0.1);">
            <p style="font-size:14px; color:#555;"><em>{caption}</em></p>
        </div>
        """
    except FileNotFoundError:
        return f"<p style='color:red; text-align:center;'>⚠️ {filename} not found</p>"

# Embed all images using the function
gender_img = embed_image('gender_distribution.png', 'Burn Rate by Gender')
company_img = embed_image('company_type_distribution.png', 'Burn Rate by Company Type')
wfh_img = embed_image('burn_rate_by_wfh.png', 'Burn Rate by WFH Setup')
model_img = embed_image('/content/model_comparison_r2.png', 'Model Comparison R²')
shap_img = embed_image('shap_outputs/shap_global_importance_bar.png', 'SHAP Feature Importance')
lime_img = embed_image('lime_employee_example.png', 'LIME Example')

# Inject embedded images into HTML
html_report = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Proactive Insights for Employee Well-being</title>
<style>
    body {{ font-family: Arial, sans-serif; line-height: 1.6; margin: 20px; }}
    h1, h2, h3, h4 {{ color: #1F4E79; }}
    h1 {{ border-bottom: 3px solid #1F4E79; padding-bottom: 10px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
    th {{ background-color: #1F4E79; color: white; }}
    tr:nth-child(even){{background-color: #f2f2f2;}}
    .chart {{ text-align: center; margin: 15px 0; }}
    .section {{ margin-bottom: 30px; }}
</style>
</head>
<body>

<h1>Proactive Insights for Employee Well-being: Predicting Burnout with Machine Learning</h1>

<div class="section">
<h2>1. Employee Burnout Overview</h2>
<p>Employee burnout is a state of emotional, mental, and physical exhaustion caused by prolonged stress and overwork. It negatively impacts productivity, engagement, and overall organizational health. Common signs include fatigue, reduced job performance, and increased absenteeism. Addressing burnout proactively ensures a healthier, more resilient workforce and reduces turnover.</p>
</div>

<div class="section">
<h2>2. Importance of Data-Driven Burnout Prediction</h2>
<p>Using historical employee data, predictive models can identify patterns and early indicators of burnout. By leveraging data science, organizations can:</p>
<ul>
<li>Prioritize high-risk employees for intervention</li>
<li>Optimize resource allocation and workload distribution</li>
<li>Design targeted wellness programs</li>
<li>Measure the effectiveness of interventions over time</li>
</ul>
</div>

<div class="section">
<h2>3. Exploratory Data Analysis (EDA) Highlights</h2>

<h3>Dataset Summary</h3>
<table>
<tr><th>Property</th><th>Value</th></tr>
<tr><td>Training Records</td><td>22,750</td></tr>
<tr><td>Test Records</td><td>12,250</td></tr>
<tr><td>Columns</td><td>Employee ID, Date of Joining, Gender, Company Type, WFH Setup, Designation, Resource Allocation, Mental Fatigue Score, Burn Rate</td></tr>
<tr><td>Missing Values</td><td>Mental Fatigue Score: 9.3%, Resource Allocation: 6.1%, Burn Rate: 4.9%</td></tr>
<tr><td>Gender Distribution</td><td>Female: 52.3%, Male: 47.7%</td></tr>
<tr><td>Company Type</td><td>Service: 65.2%, Product: 34.8%</td></tr>
<tr><td>WFH Setup</td><td>Yes: 54.0%, No: 46.0%</td></tr>
</table>

<div class="chart">
<h4>Burn Rate by Gender</h4>
{gender_img}
</div>

<div class="chart">
<h4>Burn Rate by Company Type</h4>
{company_img}
</div>

<div class="chart">
<h4>Burn Rate by WFH Setup</h4>
{wfh_img}
</div>

</div>

<div class="section">
<h2>4. Model Performance</h2>
<table>
<tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr>
<tr><td>Gradient Boosting</td><td>0.0476</td><td>0.0601</td><td>0.9051</td></tr>
<tr><td>Random Forest</td><td>0.0486</td><td>0.0626</td><td>0.8970</td></tr>
<tr><td>Ridge Regression</td><td>0.0535</td><td>0.0707</td><td>0.8686</td></tr>
<tr><td>Linear Regression</td><td>0.0535</td><td>0.0707</td><td>0.8686</td></tr>
</table>

<p><strong>Best Performing Model:</strong> Gradient Boosting (highest R² and lowest RMSE)</p>
<div class="chart">
<h4>Model Comparison (R²)</h4>
{model_img}
</div>
</div>

<div class="section">
<h2>5. Explainability: SHAP & LIME</h2>

<h3>Global Feature Importance (SHAP)</h3>
<p>Mental Fatigue Score and Resource Allocation are the most influential predictors for burnout. All other features have minimal global impact.</p>
<table>
<tr><th>Feature</th><th>Mean SHAP Value</th></tr>
<tr><td>Mental Fatigue Score</td><td>0.110</td></tr>
<tr><td>Resource Allocation</td><td>0.048</td></tr>
<tr><td>Designation</td><td>0.005</td></tr>
<tr><td>WFH Setup Available</td><td>0.003–0.002</td></tr>
<tr><td>Others</td><td>&lt;0.001</td></tr>
</table>

<div class="chart">
<h4>SHAP Feature Importance</h4>
{shap_img}
</div>

<h3>Local Predictions (LIME Example)</h3>
<p>Individual predictions show nuanced effects. For example, one employee with higher workload and low tenure had burnout predicted mostly by Resource Allocation and Mental Fatigue Score.</p>
<div class="chart">
{lime_img}
</div>
</div>


<div class="section">
<h2>6. Recommendations</h2>
<ul>
<li>Focus interventions on employees with high <strong>Mental Fatigue Scores</strong> and excessive workload.</li>
<li>Consider flexible work arrangements to reduce burnout risk.</li>
<li>Monitor and periodically reassess burnout predictions to adapt interventions.</li>
<li>Leverage SHAP and LIME explanations for personalized employee support and HR decision-making.</li>
<li>Expand dataset with longitudinal metrics to improve model robustness.</li>
</ul>
</div>

<div class="section">

<h2>7. Conclusion</h2>
<p>The project demonstrates a reproducible workflow for predicting employee burnout using Gradient Boosting. Mental fatigue and resource allocation dominate the predictions, making them key actionable levers. By combining model performance with explainability tools, NeuroWell Analytics can implement targeted interventions and monitor workforce well-being proactively.</p>
</div>

</body>
</html>
"""

display(HTML(html_report))