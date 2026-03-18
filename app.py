import streamlit as st
import pickle
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.preprocess import prepare_input

# ================== PAGE CONFIG ==================
st.set_page_config(
    page_title="ChurnAI Platform",
    page_icon="🚀",
    layout="wide"
)

# ================== GLOBAL CSS ==================
st.markdown("""
<style>
/* Hero Section */
.hero {
    width: 100%;
    height: 400px;
    border-radius: 16px;
    margin-bottom: 30px;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    background: linear-gradient(135deg,#2563EB,#7C3AED);
}

/* Dashboard Cards */
.card {
    background: #F8FAFC;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    margin-bottom: 20px;
    text-align: center;
}

/* Dashboard Background Gradient */
.dashboard {
    background: linear-gradient(135deg,#E0E7FF,#F0F9FF);
    padding: 20px;
    border-radius: 16px;
}
</style>
""", unsafe_allow_html=True)

# ================== LOAD MODEL ==================
model = pickle.load(open("model/churn_model.pkl","rb"))
with open("model/model_columns.json") as f:
    cols = json.load(f)

df = pd.read_csv("data/Telco_Customer_Churn.csv")
df["Churn_num"] = df["Churn"].map({"Yes":1,"No":0})

# ================== SIDEBAR NAVIGATION ==================
menu = st.sidebar.radio("Navigation", ["Home","Dashboard","Prediction","Insights"])

# ================== HOME PAGE ==================
if menu == "Home":
    st.markdown("""
    <div class="hero">
        <div>
            <h1>🚀 AI Customer Churn Prediction Platform</h1>
            <p>Predict churn, identify high-risk customers, and optimize business revenue.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Platform Capabilities")
    col1, col2 = st.columns(2)
    with col1:
        st.image("https://images.unsplash.com/photo-1551288049-bebda4e38f71", width=600)
    with col2:
        st.markdown("""
        - ✅ Predict churn probability  
        - ✅ Identify high-risk customers  
        - ✅ Business intelligence dashboards  
        - ✅ Interactive visualizations with charts and KPIs  
        - ✅ Data-driven insights for management
        """)

# ================== DASHBOARD ==================
elif menu == "Dashboard":
    st.title("📊 Dashboard Overview")
    st.markdown('<div class="dashboard">', unsafe_allow_html=True)

    # KPI CARDS
    total_customers = len(df)
    churned = df["Churn_num"].sum()
    churn_rate = round((churned/total_customers)*100,2)
    avg_charges = round(df["MonthlyCharges"].mean(),2)
    high_tenure = df["tenure"].max()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", int(churned))
    col3.metric("Churn Rate %", churn_rate)
    col4.metric("Avg Monthly Charges ($)", avg_charges)

    st.markdown("---")

    # Charts
    colA, colB = st.columns(2)
    with colA:
        fig1 = px.histogram(df, x="tenure", color="Churn",
                            nbins=20, color_discrete_map={"Yes":"#7C3AED","No":"#2563EB"},
                            title="Tenure Distribution by Churn")
        st.plotly_chart(fig1, use_container_width=True)
    with colB:
        fig2 = px.pie(df, names="Churn", color="Churn",
                      color_discrete_map={"Yes":"#7C3AED","No":"#2563EB"},
                      title="Overall Churn %")
        fig2.update_traces(textinfo='percent+label')
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # Contract Insights
    st.subheader("Contract Type Insights")
    contract_group = df.groupby("Contract")["Churn_num"].agg(["sum","count"]).reset_index()
    contract_group["Churn %"] = round(contract_group["sum"]/contract_group["count"]*100,2)
    fig3 = px.bar(contract_group, x="Contract", y="Churn %",
                  color="Contract", title="Churn % by Contract Type",
                  color_discrete_sequence=["#2563EB","#7C3AED","#C084FC"])
    st.plotly_chart(fig3, use_container_width=True)

    # Meaningful Insights
    st.subheader("Additional Insights")
    st.markdown(f"""
    - Month-to-month contract has the highest churn rate: **{contract_group.loc[contract_group['Contract']=='Month-to-month','Churn %'].values[0]}%**  
    - Average monthly charges: **${avg_charges}**  
    - Long-tenure customers are less likely to churn (max tenure: {high_tenure} months)  
    - Fiber optic users have slightly higher churn than DSL and No Internet users
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# ================== PREDICTION ==================
elif menu == "Prediction":
    st.title("🔮 Predict Customer Churn")
    st.markdown("Fill in the customer details:")

    col1, col2, col3 = st.columns(3)
    tenure = col1.slider("Tenure (Months)", 0, 72, 12)
    monthly = col2.number_input("Monthly Charges ($)", 0.0, 500.0, 70.0)
    contract = col3.selectbox("Contract Type", ["Month-to-month","One year","Two year"])

    internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
    paperless = st.selectbox("Paperless Billing", ["Yes","No"])

    if st.button("Predict Churn Risk"):
        data = {"tenure": tenure, "MonthlyCharges": monthly, "Contract": contract,
                "InternetService": internet, "PaperlessBilling": paperless}
        arr = prepare_input(data, cols)
        prob = model.predict_proba(arr)[0][1]
        score = int(prob*100)

        st.metric("Churn Risk %", score)
        if score > 70:
            st.error("High Risk 🔴")
        elif score > 40:
            st.warning("Medium Risk 🟠")
        else:
            st.success("Low Risk 🟢")

# ================== INSIGHTS ==================
elif menu == "Insights":
    st.title("📊 Advanced Insights")

    # High-Risk Customers Table
    st.subheader("High-Risk Customers")
    risky = df[(df["Contract"]=="Month-to-month") & (df["MonthlyCharges"]>75)]
    st.dataframe(risky.head(50))

    # Churn by Contract Type Stacked Chart
    st.subheader("Churn by Contract Type")
    contract_churn = df.groupby("Contract")["Churn_num"].agg(["sum","count"]).reset_index()
    contract_churn["No Churn"] = contract_churn["count"] - contract_churn["sum"]
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(x=contract_churn["Contract"], y=contract_churn["No Churn"],
                             name="No Churn", marker_color="#2563EB"))
    fig_bar.add_trace(go.Bar(x=contract_churn["Contract"], y=contract_churn["sum"],
                             name="Churn", marker_color="#7C3AED"))
    fig_bar.update_layout(barmode='stack', title="Churn by Contract Type")
    st.plotly_chart(fig_bar, use_container_width=True)

    # Overall Churn Pie
    st.subheader("Overall Churn %")
    fig_pie = px.pie(df, names="Churn", color="Churn",
                     color_discrete_map={"Yes":"#7C3AED","No":"#2563EB"})
    fig_pie.update_traces(textinfo='percent+label')
    st.plotly_chart(fig_pie, use_container_width=True)

    # Key Metrics
    st.subheader("Key Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Churn Rate %", round(df["Churn_num"].mean()*100,2))
    col2.metric("Avg Monthly Charges ($)", round(df["MonthlyCharges"].mean(),2))
    col3.metric("High-Risk Customers", len(risky))

    # Business Insights
    st.markdown("### Business Insights")
    st.info("""
    - Month-to-month + High Charges → Highest churn risk  
    - Fiber optic users churn more than DSL and No Internet users  
    - Long-tenure customers have lower churn probability  
    - Management can focus retention efforts on high-risk groups
    """)