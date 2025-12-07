# app2.py
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(__file__)  # Current folder
MODEL_PATH = os.path.join(BASE_DIR, "attrition_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
DATA_PATH = os.path.join(BASE_DIR, "WA_Fn-UseC_-HR-Employee-Attrition.csv")

# -----------------------------
# Load Model and Scaler
# -----------------------------
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# -----------------------------
# Load Dataset for Visualization
# -----------------------------
df = pd.read_csv(DATA_PATH)

# -----------------------------
# Streamlit Page Setup
# -----------------------------
st.set_page_config(page_title="HR Analytics Dashboard", layout="wide")
st.title("📊 HR Analytics Dashboard")

# Tabs
tab1, tab2 = st.tabs(["📈 Analytics Dashboard", "🤖 Attrition Prediction"])

# =======================================
# TAB 1: ANALYTICS DASHBOARD
# =======================================
with tab1:
    st.header("Employee Attrition Insights")
    
    # ----------------- KPI Cards -----------------
    total_employees = df.shape[0]
    total_attrition = df['Attrition'].value_counts().get('Yes', 0)
    attrition_rate = round((total_attrition / total_employees) * 100, 2)
    avg_income_leavers = round(df[df['Attrition']=='Yes']['MonthlyIncome'].mean(), 2)
    avg_income_stayers = round(df[df['Attrition']=='No']['MonthlyIncome'].mean(), 2)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Employees", total_employees)
    col2.metric("Total Attrition", total_attrition)
    col3.metric("Attrition Rate (%)", f"{attrition_rate}%")
    col4.metric("Avg Income - Leavers", f"₹{avg_income_leavers}")
    st.markdown(f"Avg Income - Stayers: ₹{avg_income_stayers}")
    
    st.markdown("---")
    
    # ----------------- Graphs -----------------
    
    # Attrition Count
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Attrition Count")
        fig1 = plt.figure(figsize=(6,4))
        sns.countplot(x='Attrition', data=df, palette='Set2')
        st.pyplot(fig1)
    
    # Attrition by Department
    with col2:
        st.subheader("Attrition by Department")
        fig2 = plt.figure(figsize=(6,4))
        sns.countplot(x='Department', hue='Attrition', data=df, palette='coolwarm')
        plt.xticks(rotation=45)
        st.pyplot(fig2)
    
    # Attrition by Gender
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Attrition by Gender")
        fig3 = plt.figure(figsize=(6,4))
        sns.countplot(x='Gender', hue='Attrition', data=df, palette='pastel')
        st.pyplot(fig3)
    
    # Attrition by OverTime
    with col4:
        st.subheader("Attrition by OverTime")
        fig4 = plt.figure(figsize=(6,4))
        sns.countplot(x='OverTime', hue='Attrition', data=df, palette='viridis')
        st.pyplot(fig4)
    
    # Age Distribution by Attrition
    st.subheader("Age Distribution by Attrition")
    fig_age = plt.figure(figsize=(8,5))
    sns.histplot(data=df, x='Age', hue='Attrition', multiple='stack', palette='Set1', bins=15)
    st.pyplot(fig_age)
    
    # Years at Company vs Attrition
    st.subheader("Years at Company vs Attrition")
    fig_tenure = plt.figure(figsize=(8,5))
    sns.histplot(data=df, x='YearsAtCompany', hue='Attrition', multiple='stack', palette='Set2', bins=15)
    st.pyplot(fig_tenure)
    
    # Job Role vs Attrition
    st.subheader("Attrition by Job Role")
    fig_jobrole = plt.figure(figsize=(10,5))
    sns.countplot(x='JobRole', hue='Attrition', data=df, palette='coolwarm')
    plt.xticks(rotation=45)
    st.pyplot(fig_jobrole)
    
    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    fig5 = plt.figure(figsize=(12,6))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, cmap='coolwarm', annot=False)
    st.pyplot(fig5)
    
    # ----------------- Insights & Recommendations -----------------
    st.markdown("---")
    st.header("💡 Insights & Recommendations")

    # Calculate insights
    dept_attrition = df.groupby('Department')['Attrition'].apply(lambda x: (x=='Yes').mean()*100).sort_values(ascending=False)
    overtime_attrition = df.groupby('OverTime')['Attrition'].apply(lambda x: (x=='Yes').mean()*100)
    avg_income_diff = df[df['Attrition']=='No']['MonthlyIncome'].mean() - df[df['Attrition']=='Yes']['MonthlyIncome'].mean()

    # Insights display
    st.subheader("Key Insights:")
    st.markdown(f"1. **Department with highest attrition:** {dept_attrition.idxmax()} ({dept_attrition.max():.2f}%)")
    st.markdown(f"2. **Employees working overtime have higher attrition:** Yes → {overtime_attrition.get('Yes',0):.2f}%, No → {overtime_attrition.get('No',0):.2f}%")
    st.markdown(f"3. **Average income of leavers is lower than stayers by ₹{avg_income_diff:.2f}")
    st.markdown(f"4. **Younger employees (Age < 30) have higher attrition rates** — focus on engagement and growth opportunities.")
    st.markdown(f"5. **Employees with <3 years at company are leaving more frequently** — onboarding & retention programs needed.")

    st.subheader("Recommendations:")
    st.markdown("- Introduce flexible work hours to reduce attrition from overtime.")
    st.markdown("- Implement retention programs for high-risk departments (e.g., Sales).")
    st.markdown("- Offer competitive salary packages or incentives to younger employees.")
    st.markdown("- Conduct employee satisfaction surveys and improve work-life balance.")
    st.markdown("- Focus on career growth and internal mobility for employees with <3 years tenure.")


# =======================================
# TAB 2: PREDICTION FORM
# =======================================
with tab2:
    st.header("Predict Employee Attrition")
    st.sidebar.header("🔍 Enter Employee Details")

    # -----------------------------
    # User Inputs
    # -----------------------------
    age = st.sidebar.slider("Age", 18, 60, 30)
    daily_rate = st.sidebar.number_input("Daily Rate", 100, 2000, 1000)
    distance_from_home = st.sidebar.slider("Distance From Home (km)", 1, 50, 5)
    education = st.sidebar.selectbox("Education (1-5)", [1,2,3,4,5])
    environment_satisfaction = st.sidebar.selectbox("Environment Satisfaction (1-4)", [1,2,3,4])
    job_involvement = st.sidebar.selectbox("Job Involvement (1-4)", [1,2,3,4])
    job_level = st.sidebar.selectbox("Job Level (1-5)", [1,2,3,4,5])
    job_satisfaction = st.sidebar.selectbox("Job Satisfaction (1-4)", [1,2,3,4])
    marital_status = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    monthly_income = st.sidebar.number_input("Monthly Income", 1000, 20000, 5000)
    monthly_rate = st.sidebar.number_input("Monthly Rate", 1000, 30000, 15000)
    num_companies_worked = st.sidebar.slider("Num Companies Worked", 0, 10, 3)
    overtime = st.sidebar.selectbox("OverTime", ["No", "Yes"])
    percent_salary_hike = st.sidebar.slider("Percent Salary Hike", 10, 25, 12)
    performance_rating = st.sidebar.selectbox("Performance Rating (1-4)", [1,2,3,4])
    relationship_satisfaction = st.sidebar.selectbox("Relationship Satisfaction (1-4)", [1,2,3,4])
    stock_option_level = st.sidebar.selectbox("Stock Option Level (0-3)", [0,1,2,3])
    total_working_years = st.sidebar.slider("Total Working Years", 0, 40, 10)
    training_times_last_year = st.sidebar.slider("Training Times Last Year", 0, 10, 2)
    work_life_balance = st.sidebar.selectbox("Work Life Balance (1-4)", [1,2,3,4])
    years_at_company = st.sidebar.slider("Years at Company", 0, 40, 5)
    years_in_current_role = st.sidebar.slider("Years in Current Role", 0, 20, 3)
    years_since_last_promotion = st.sidebar.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_curr_manager = st.sidebar.slider("Years with Current Manager", 0, 20, 3)
    department = st.sidebar.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    job_role = st.sidebar.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director",
        "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"
    ])
    business_travel = st.sidebar.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    education_field = st.sidebar.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"])
    hourly_rate = st.sidebar.number_input("Hourly Rate", 30, 100, 80)
    standard_hours = st.sidebar.number_input("Standard Hours", 80, 100, 80)
    employee_count = st.sidebar.number_input("Employee Count", 1, 10, 1)
    employee_number = st.sidebar.number_input("Employee Number", 1000, 10000, 9999)
    over18 = 1  # All employees are over 18

    # -----------------------------
    # Encode categorical variables
    # -----------------------------
    overtime_num = 1 if overtime == "Yes" else 0
    gender_num = 1 if gender == "Male" else 0
    marital_map = {"Single": 2, "Married": 1, "Divorced": 0}
    department_map = {"Sales": 2, "Research & Development": 1, "Human Resources": 0}
    travel_map = {"Non-Travel":0, "Travel_Rarely":1, "Travel_Frequently":2}
    education_field_map = {"Life Sciences":0, "Medical":1, "Marketing":2, "Technical Degree":3, "Other":4}
    jobrole_map = {
        "Sales Executive":0, "Research Scientist":1, "Laboratory Technician":2,
        "Manufacturing Director":3, "Healthcare Representative":4, "Manager":5,
        "Sales Representative":6, "Research Director":7, "Human Resources":8
    }

    # -----------------------------
    # Create DataFrame
    # -----------------------------
    new_employee = {
        'Age': age,
        'DailyRate': daily_rate,
        'DistanceFromHome': distance_from_home,
        'Education': education,
        'EnvironmentSatisfaction': environment_satisfaction,
        'JobInvolvement': job_involvement,
        'JobLevel': job_level,
        'JobSatisfaction': job_satisfaction,
        'MaritalStatus': marital_map[marital_status],
        'MonthlyIncome': monthly_income,
        'MonthlyRate': monthly_rate,
        'NumCompaniesWorked': num_companies_worked,
        'OverTime': overtime_num,
        'PercentSalaryHike': percent_salary_hike,
        'PerformanceRating': performance_rating,
        'RelationshipSatisfaction': relationship_satisfaction,
        'StockOptionLevel': stock_option_level,
        'TotalWorkingYears': total_working_years,
        'TrainingTimesLastYear': training_times_last_year,
        'WorkLifeBalance': work_life_balance,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': years_in_current_role,
        'YearsSinceLastPromotion': years_since_last_promotion,
        'YearsWithCurrManager': years_with_curr_manager,
        'Department': department_map[department],
        'Gender': gender_num,
        'BusinessTravel': travel_map[business_travel],
        'EducationField': education_field_map[education_field],
        'JobRole': jobrole_map[job_role],
        'HourlyRate': hourly_rate,
        'StandardHours': standard_hours,
        'EmployeeCount': employee_count,
        'EmployeeNumber': employee_number,
        'Over18': over18
    }

    new_df = pd.DataFrame([new_employee])

    # -----------------------------
    # Align with scaler feature order
    # -----------------------------
    expected_features = scaler.feature_names_in_
    new_df = new_df.reindex(columns=expected_features, fill_value=0)

    # -----------------------------
    # Prediction
    # -----------------------------
    if st.sidebar.button("Predict Attrition"):
        scaled_input = scaler.transform(new_df)
        prediction = model.predict(scaled_input)
        probability = model.predict_proba(scaled_input)

        if prediction[0] == 1:
            st.error(f"⚠ The employee is LIKELY to LEAVE. (Confidence: {round(max(probability[0])*100,2)}%)")
        else:
            st.success(f"✅ The employee is LIKELY to STAY. (Confidence: {round(max(probability[0])*100,2)}%)")

        # -----------------------------
        # Feature Importance for Logistic Regression
        # -----------------------------
        features = scaler.feature_names_in_
        importances = model.coef_[0]  # coefficients for positive class
        feat_df = pd.DataFrame({'Feature': features, 'Importance': abs(importances)}).sort_values(by='Importance', ascending=False)

        st.subheader("🔑 Feature Importance for Prediction")
        fig_feat = plt.figure(figsize=(10,6))
        sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis')
        st.pyplot(fig_feat)

        # -----------------------------
        # Optional: SHAP Explanation
        # -----------------------------
        # import shap
        # explainer = shap.LinearExplainer(model, scaled_input)
        # shap_values = explainer.shap_values(scaled_input)
        # st.subheader("✨ SHAP Explanation for this Employee")
        # shap.initjs()
        # shap.force_plot(explainer.expected_value, shap_values, new_df)

