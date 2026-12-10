
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Ganesh Todkari | Strategy & Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"

NAME = "Ganesh Todkari"
EMAIL = "ganesh697todkari@gmail.com"
LINKEDIN = "https://www.linkedin.com/in/ganeshtodkari/"
GITHUB = "https://github.com/GaneshTodkari"
PORTFOLIO = "https://portfolio-gt.streamlit.app/"

# ---------------- STYLING ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.hero {
    padding: 28px 0 20px 0;
}

.hero h1 {
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.hero h3 {
    font-size: 19px;
    font-weight: 500;
    color: #5B9BD5;
}

.hero p {
    font-size: 16px;
    line-height: 1.8;
}

.section-title {
    font-size: 25px;
    font-weight: 650;
    margin-top: 30px;
    margin-bottom: 15px;
}

.info-card {
    padding: 18px;
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 12px;
    margin-bottom: 12px;
    height: 100%;
}

.info-card h4 {
    margin-top: 0;
}

.tag {
    display: inline-block;
    background: rgba(91,155,213,0.13);
    color: #5B9BD5;
    padding: 5px 10px;
    border-radius: 6px;
    margin: 3px;
    font-size: 12px;
}

.subtext {
    color: gray;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    profile = ASSETS_DIR / "profile.png"

    if profile.exists():
        st.image(str(profile), use_container_width=True)

    st.markdown("## Ganesh Todkari")
    st.caption("Strategy Analyst | Business & Data Analytics")

    st.markdown("---")

    st.markdown("### Connect")

    st.markdown(f"[✉️ Email]({ 'mailto:' + EMAIL })")
    st.markdown(f"[🔗 LinkedIn]({LINKEDIN})")
    st.markdown(f"[💻 GitHub]({GITHUB})")

    st.markdown("---")

    resume = ASSETS_DIR / "resume.pdf"

    if resume.exists():
        with open(resume, "rb") as file:
            st.download_button(
                "📄 Download Resume",
                data=file,
                file_name="Ganesh_Todkari_Resume.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    st.caption("Pune, Maharashtra, India")


# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <h1>Hi, I'm Ganesh Todkari 👋</h1>
    <h3>Strategy Analyst | Business Analytics | BI & Data Analytics</h3>
    <p>
    I work at the intersection of business strategy, data analytics and
    process improvement. My work involves transforming business
    requirements into management reports, KPI frameworks, dashboards
    and structured reporting processes.
    </p>
    <p>
    Alongside my professional experience, I have developed projects
    involving Python, SQL, machine learning, data visualization,
    business intelligence and process digitization.
    </p>
</div>
""", unsafe_allow_html=True)

# ---------------- QUICK HIGHLIGHTS ----------------

c1, c2, c3, c4 = st.columns(4)

c1.metric("Current Role", "Strategy Analyst")
c2.metric("Core BI Tools", "Power BI | Tableau")
c3.metric("Analytics", "Python | SQL")
c4.metric("Education", "MBA | B.Sc CS")

st.markdown("---")


# ---------------- ABOUT ----------------

st.markdown('<div class="section-title">About Me</div>',
            unsafe_allow_html=True)

st.write("""
I am an MBA (Information Technology) graduate with a background in
Computer Science and an interest in business analytics, decision
support systems and technology-driven business improvement.

Currently, I work as a Strategy Analyst at Krsnaa Diagnostics Limited,
where I support management reporting, financial and operational
performance monitoring, KPI development, departmental tracking and
business process coordination.

My role also involves working with business teams and external
technology partners to translate departmental requirements into
structured data requirements for enterprise reporting initiatives.

My earlier projects helped me develop practical exposure to machine
learning, Python, SQL, Power BI, business process analysis,
automation and data-driven problem solving.

I enjoy understanding business problems first and then identifying
how data, technology and analytical tools can help solve them.
""")


# ---------------- EXPERIENCE ----------------

st.markdown('<div class="section-title">Professional Experience</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
<h4>Strategy Analyst | Krsnaa Diagnostics Limited</h4>
<p class="subtext">Pune, India | June 2026 – Present</p>

<ul>
<li>Prepare management MIS reports, dashboards, presentations and
departmental tracking sheets to support business performance monitoring.</li>

<li>Work on financial and operational reporting, including revenue,
cost, EBITDA, PAT and project-level performance analysis.</li>

<li>Develop and maintain Tableau and Power BI dashboards to present
business information and performance indicators.</li>

<li>Coordinate with departments to understand reporting requirements,
define KPIs and improve data consistency.</li>

<li>Support enterprise Data Lake initiatives by translating business
requirements into KPI definitions and structured data requirements.</li>

<li>Act as a coordination bridge between internal business teams,
management and the external Data Lake technology vendor.</li>

<li>Contribute to process documentation, SOPs, reporting workflows
and departmental tracking mechanisms.</li>
</ul>

</div>
""", unsafe_allow_html=True)


# ---------------- SKILLS ----------------

st.markdown('<div class="section-title">Skills & Technologies</div>',
            unsafe_allow_html=True)

skill_groups = {
    "Business Analysis & Strategy": [
        "Requirement Gathering", "Stakeholder Management",
        "Business Process Analysis", "Gap Analysis",
        "Process Mapping", "SOP Documentation",
        "KPI Development", "Data Governance",
        "UAT", "SDLC", "Agile"
    ],

    "Business Intelligence & Reporting": [
        "Power BI", "DAX", "Power Query", "Tableau",
        "Advanced Excel", "Pivot Tables", "XLOOKUP",
        "Management MIS", "Dashboard Development",
        "Data Visualization"
    ],

    "Programming & Data Analytics": [
        "Python", "SQL", "Pandas", "NumPy",
        "MySQL", "DuckDB", "Data Cleaning",
        "EDA", "Statistical Analysis", "ETL"
    ],

    "Machine Learning & AI": [
        "Scikit-learn", "Random Forest", "XGBoost",
        "Classification", "Regression", "Model Evaluation",
        "NLP Fundamentals", "Generative AI Fundamentals"
    ],

    "Business & Technical Concepts": [
        "Data Modeling", "Star Schema",
        "Financial Analysis", "Process Digitization",
        "Data Validation", "Reporting Automation",
        "Business Intelligence"
    ]
}

for category, skills in skill_groups.items():

    st.markdown(f"**{category}**")

    tags = "".join(
        f'<span class="tag">{skill}</span>'
        for skill in skills
    )

    st.markdown(tags, unsafe_allow_html=True)
    st.write("")


# ---------------- PROJECTS ----------------

st.markdown('<div class="section-title">Selected Projects</div>',
            unsafe_allow_html=True)

st.caption(
    "A combination of professional analytics work and independent "
    "projects developed across business intelligence, data science "
    "and process digitization."
)

tab1, tab2, tab3 = st.tabs([
    "Business Intelligence",
    "Data Science & ML",
    "Business Analysis & Automation"
])

with tab1:

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>📊 Financial Performance & P&L Dashboard</h4>
        <p>Tableau-based financial performance analysis covering
        budget versus actual revenue, cost, EBITDA, PAT and
        project-level profitability.</p>
        <p class="subtext">Tableau | Financial Analysis | KPI Reporting</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h4>🏬 Contoso Global Sales Analytics</h4>
        <p>Designed an executive sales dashboard with a star schema,
        DAX measures, profitability analysis, geographical drill-down
        and interactive filters.</p>
        <p class="subtext">Power BI | DAX | Data Modeling</p>
        </div>
        """, unsafe_allow_html=True)

        st.page_link(
            "pages/4_🏬_Contoso_Retail.py",
            label="Explore Contoso Project",
            icon="📈"
        )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>📦 Retail Sales & Inventory Analytics</h4>
        <p>Business intelligence project focused on sales performance,
        product analysis, inventory monitoring and business KPIs.</p>
        <p class="subtext">Power BI | Business Intelligence | Analytics</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h4>📊 Insurance Fraud Claims Analysis</h4>
        <p>Analytical dashboard project focused on claims patterns,
        fraud indicators and performance monitoring.</p>
        <p class="subtext">Power BI | Data Analysis | Visualization</p>
        </div>
        """, unsafe_allow_html=True)


with tab2:

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>📈 Retail Demand Forecasting</h4>
        <p>Machine learning project exploring historical sales patterns
        and demand forecasting to support inventory planning.</p>
        <p class="subtext">Python | Pandas | Scikit-learn | Forecasting</p>
        </div>
        """, unsafe_allow_html=True)

        st.page_link(
            "pages/1_📈_Retail_Demand_Forecasting.py",
            label="Explore Forecasting Project",
            icon="📈"
        )

    with col2:
        st.markdown("""
        <div class="info-card">
        <h4>🛡️ Credit Card Security Analysis</h4>
        <p>Machine learning and business intelligence project focused
        on transaction risk analysis, fraud detection and model
        evaluation. Dataset and model are being rebuilt.</p>
        <p class="subtext">Python | SQL | Machine Learning | Power BI</p>
        </div>
        """, unsafe_allow_html=True)

        st.page_link(
            "pages/2_🛡️_Credit_Card_Security_Analysis.py",
            label="Explore Security Project",
            icon="🛡️"
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>🏠 Real Estate Pricing Engine</h4>
        <p>Predictive analytics project exploring property attributes
        and their relationship with residential property prices.</p>
        <p class="subtext">Python | Regression | Data Analysis</p>
        </div>
        """, unsafe_allow_html=True)

        st.page_link(
            "pages/5_🏠_House_Price.py",
            label="Explore Pricing Project",
            icon="🏠"
        )


with tab3:

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h4>🚲 VybeRiders – Business Digitization</h4>
        <p>Analyzed a bike rental business's manual processes and
        implemented a Firebase-based solution for centralized
        customer records, automated billing and owner visibility.</p>
        <p class="subtext">Business Analysis | Firebase | Process Automation</p>
        <p><b>Reported outcome:</b> Billing time reduced from
        10 minutes to approximately 15 seconds per transaction.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h4>⚙️ Business Process & Workflow Analysis</h4>
        <p>Requirements analysis and workflow design covering task
        assignment, approvals, recurring activities, reminders,
        deadline tracking and departmental monitoring.</p>
        <p class="subtext">Requirement Gathering | Workflow Design |
        Process Documentation</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- EDUCATION ----------------

st.markdown('<div class="section-title">Education</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="info-card">
    <h4>🎓 MBA – Information Technology</h4>
    <p>Symbiosis Institute of Computer Studies and Research (SICSR)</p>
    <p class="subtext">2024 – 2026</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
    <h4>🎓 B.Sc – Computer Science</h4>
    <p>D.H.B. Soni College, Solapur</p>
    <p class="subtext">2020 – 2023 | CGPA: 9.30</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- CERTIFICATIONS ----------------

st.markdown('<div class="section-title">Certifications</div>',
            unsafe_allow_html=True)

certifications = [
    "Advanced SQL – HackerRank",
    "Python Programmer – Infosys Springboard",
    "Power BI for Business Professionals – Infosys Springboard",
    "Power BI Foundation – TechA",
    "UiPath Automation Business Analyst Associate Training"
]

for cert in certifications:
    st.markdown(f"- {cert}")


# ---------------- CONTACT ----------------

st.markdown("---")
st.markdown('<div class="section-title">Let's Connect</div>',
            unsafe_allow_html=True)

st.write(
    "Interested in business analytics, decision analytics, "
    "business intelligence and process improvement opportunities."
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"[📧 Email Me](mailto:{EMAIL})")

with c2:
    st.markdown(f"[LinkedIn Profile]({LINKEDIN})")

with c3:
    st.markdown(f"[GitHub Projects]({GITHUB})")

st.markdown("---")

st.caption("© 2026 Ganesh Todkari | Strategy & Analytics Portfolio")
