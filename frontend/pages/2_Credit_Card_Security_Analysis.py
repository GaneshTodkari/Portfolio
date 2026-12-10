import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] { max-width: 1140px; padding-top: 1.1rem; }
    .page-kicker { font-size: 0.84rem; text-transform: uppercase; letter-spacing: 0.08em; color: #0c7b93; font-weight: 700; }
    .panel {
        background: var(--secondary-background-color);
        border: 1px solid rgba(127, 127, 127, 0.16);
        border-radius: 12px;
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
        padding: 1rem 1.1rem;
        margin-bottom: 0.8rem;
    }
    .panel h4 { margin: 0 0 0.35rem 0; }
    .panel p { margin-bottom: 0.2rem; opacity: 0.86; line-height: 1.6; }
    .lead { font-size: 1.05rem; line-height: 1.65; }
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.4rem 0 1rem 0;
    }
    .stat {
        background: var(--secondary-background-color);
        border: 1px solid rgba(127, 127, 127, 0.16);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    .stat-label {
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em;
        font-weight: 800; color: #0c7b93; margin-bottom: 0.25rem;
    }
    .stat-value { font-size: 1.45rem; font-weight: 800; line-height: 1.15; }
    .stat-copy { font-size: 0.86rem; opacity: 0.78; margin: 0.25rem 0 0 0; line-height: 1.45; }
    .step { margin-bottom: 0.7rem; }
    .step strong { color: #0c7b93; }
    .badge-row span {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 0.2rem 0.2rem 0 0;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(12, 123, 147, 0.3);
        background: rgba(12, 123, 147, 0.08);
    }
    @media (max-width: 900px) {
        .stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='page-kicker'>Data Science Case Study · Risk Analytics</div>", unsafe_allow_html=True)
st.title("Credit Card Fraud Detection")

st.markdown(
    """
    <div class="panel">
      <p class="lead">
        An end-to-end fraud detection project: analysis and a classification model in Python, and a business
        dashboard in Tableau. Fraud is very rare, only 0.39% of transactions, so accuracy is meaningless. I judged the
        model on money and alerts instead. On six months of unseen data it blocked <strong>92.6% of fraud value</strong>,
        about $1.05 million of $1.13 million, while sending analysts roughly <strong>31 alerts a day</strong>.
      </p>
      <div class="badge-row">
        <span>Python</span><span>Pandas</span><span>Gradient Boosting</span><span>Logistic Regression</span>
        <span>PR-AUC</span><span>Feature Engineering</span><span>Tableau</span><span>Star Schema</span>
      </div>
    </div>
    <div class="stat-grid">
      <div class="stat">
        <div class="stat-label">Fraud value stopped</div>
        <div class="stat-value">$1.05M</div>
        <p class="stat-copy">of $1.13M on the later test period (92.6%)</p>
      </div>
      <div class="stat">
        <div class="stat-label">Fraud cases caught</div>
        <div class="stat-value">86.6%</div>
        <p class="stat-copy">1,858 of 2,145 (recall)</p>
      </div>
      <div class="stat">
        <div class="stat-label">Analyst load</div>
        <div class="stat-value">~31 / day</div>
        <p class="stat-copy">alerts, about one in three real fraud (30.5%)</p>
      </div>
      <div class="stat">
        <div class="stat-label">PR-AUC</div>
        <div class="stat-value">0.75</div>
        <p class="stat-copy">on the test period, vs 0.30 for a linear baseline; 0.83 on unseen cards</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2, gap="medium")
with col1:
    st.markdown(
        """
        <div class="panel">
          <h4>Situation</h4>
          <p>Banks lose money to card fraud, and analysts can only review a small share of transactions.
          I used the Sparkov simulated credit card dataset from Kaggle to work through the whole data science
          workflow independently.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="panel">
          <h4>Task</h4>
          <p>Build a model that flags the riskiest transactions, so a fraud team reviews few alerts but stops most of
          the fraud value. Then show the result in a dashboard a business reader can use.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("What I did")
st.markdown(
    """
    <div class="panel">
      <div class="step"><strong>1. Understood the data.</strong> 1.3 million training transactions and 555,719 test
      transactions from a later period. Fraud is 0.58% of training and 0.39% of test. No nulls or duplicates, so I
      dropped identifiers such as names, street and transaction number.</div>
      <div class="step"><strong>2. Explored it with hypotheses.</strong> I wrote a prediction before each test. Fraud
      turned out to be night-heavy (84% of cases between 22:00 and 03:59) and to depend on amount within a category.
      Distance from home gave no signal, which I recorded as a rejected hypothesis.</div>
      <div class="step"><strong>3. Engineered features.</strong> Hour of day, log amount, age at the time of purchase,
      distance, and per-card history: time since the last purchase, usual spend, and purchases in the last 24 hours.
      Every history feature uses only past transactions, so the model never sees the future.</div>
      <div class="step"><strong>4. Modelled and tested.</strong> I trained on earlier dates and tested on later ones,
      not a random split. A linear baseline scored 0.30 PR-AUC; gradient boosting scored 0.79 on validation and 0.75 on
      the later test period.</div>
      <div class="step"><strong>5. Stress-tested and chose the cut-off.</strong> I held out whole cards the model had
      never seen (PR-AUC 0.83), removed features to see which mattered, and studied missed fraud by category and hour.
      I picked the alert cut-off by cost: fraud dollars missed plus a $5 review cost per false alarm.</div>
      <div class="step" style="margin-bottom:0;"><strong>6. Built the dashboard.</strong> I organised the scored data
      as a star schema and built a Tableau dashboard that leads with money: fraud stopped, fraud missed, alerts per day,
      and a slider that shows what a different cut-off would do.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Results on the unseen test period")
res_left, res_right = st.columns([1, 1.35], gap="large")
with res_left:
    st.markdown(
        """
        **Confusion matrix** (at the cost-based cut-off)

        | | Flagged | Not flagged |
        |---|---:|---:|
        | **Real fraud** | 1,858 | 287 |
        | **Normal purchase** | 4,224 | 549,350 |

        Fraud missed: **$83,459** (7.4% of fraud value), averaging $291 and concentrated in four rare
        categories where fraud amounts look like normal spending.
        """
    )
with res_right:
    st.markdown(
        """
        | Metric | Value | What it means here |
        |---|---:|---|
        | Accuracy | 99.2% | Misleading: flagging nothing scores 99.6% |
        | Precision | 30.5% | Share of alerts that were real fraud |
        | Recall | 86.6% | Share of real fraud caught |
        | F1 score | 0.45 | Balance of precision and recall |
        | ROC-AUC | 0.945 | Flattered by the huge number of normal purchases |
        | PR-AUC | 0.746 | Ranking quality when fraud is rare; random is about 0.004 |
        """
    )

st.subheader("Key decisions")
d1, d2, d3 = st.columns(3, gap="medium")
decisions = [
    (
        "Why not accuracy or ROC-AUC?",
        "With 0.39% fraud, a model that flags nothing is 99.6% accurate. The linear baseline even had a higher "
        "ROC-AUC (0.96 vs 0.95) but a PR-AUC of only 0.30 against 0.79, so I used PR-AUC and dollars stopped.",
    ),
    (
        "Why a cost-based cut-off, not F1?",
        "F1 treats a missed fraud and a false alarm as equal. Here a missed fraud averages $528 and a review about $5, "
        "so I minimised missed fraud dollars plus $5 per false alarm, chosen on validation data.",
    ),
    (
        "Precision vs recall",
        "Raising the cut-off from about 0.0097 to 0.03 lifts precision from 30.5% to 57.4% and lowers recall from "
        "86.6% to 81.8%. Net benefit is flat across a wide range, so the real decision is analyst capacity.",
    ),
]
for col, (title, copy) in zip((d1, d2, d3), decisions):
    with col:
        st.markdown(f"<div class='panel'><h4>{title}</h4><p>{copy}</p></div>", unsafe_allow_html=True)

st.subheader("Mistakes I caught and fixed")
st.markdown(
    """
    | What went wrong | How I noticed | What I did |
    |---|---|---|
    | Test timestamps were copied from the training file | Validation PR-AUC was 0.79 but test was 0.27, and one feature scored negative importance | Printed the test date range (2019, not 2020), fixed the line and reran everything: test rose to 0.75 |
    | Age was calculated from today's date | The youngest birth year implied a teenager at purchase, but minimum age showed 21 | Recalculated age from the transaction date |
    | Alert cut-off sat on the edge of the search range | Two different review costs gave the same lowest value, 0.01 | Widened the search range and reran; thresholds moved off the edge |
    | Suspected age was acting as a cardholder identifier | Dropping age and a related feature together cost more than either alone | Held out whole unseen cards: age still helped, so the suspicion was rejected |
    """
)

st.subheader("Limits and next steps")
lim_col, next_col = st.columns(2, gap="large")
with lim_col:
    st.markdown(
        """
        **Limits**
        - The data is simulated, so real fraud will be harder and the patterns different.
        - The $5 review cost is an assumption, and the savings figures depend on it.
        - Unseen cards were tested, but not brand-new cards with no history.
        - Differences smaller than about 0.02 PR-AUC are within noise on a single split.
        - The model has not been deployed or monitored.
        """
    )
with next_col:
    st.markdown(
        """
        **What I would do next**
        1. Test class weights and resampling on the boosting model to improve rare categories.
        2. Test the cold-start case: cards in their first days with little history.
        3. Add a merchant risk feature, computed from training data only.
        4. Plan retraining and drift monitoring for a real deployment.
        """
    )

st.markdown(
    """
    <div class="panel" style="margin-top:0.6rem;">
      <h4>What I learned</h4>
      <p>Judge a model by business cost, not accuracy. Guard against leakage. Test claims instead of trusting them.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Model Snapshot")
    st.info(
        "Model: Gradient boosting\n\n"
        "Baseline: Logistic regression\n\n"
        "Split: Time-based\n\n"
        "PR-AUC: 0.75 test · 0.83 unseen cards\n\n"
        "Dashboard: Tableau"
    )
    st.caption("Dataset: Sparkov simulated transactions (Kaggle)")
    st.caption("Developed by Ganesh Todkari")
