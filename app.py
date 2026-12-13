import os
from ai_sql import question_to_sql, is_safe, summarize
import pandas as pd
import pymssql
import streamlit as st
from dotenv import load_dotenv

load_dotenv()


def run_query(sql):
    conn = pymssql.connect(
        server=os.getenv("SQL_SERVER_HOST"),
        port=os.getenv("SQL_SERVER_PORT"),
        user=os.getenv("SQL_SERVER_USER"),
        password=os.getenv("SQL_SERVER_PASSWORD"),
        database=os.getenv("SQL_SERVER_DB"),
    )
    cur = conn.cursor()
    cur.execute(sql)
    cols = [c[0] for c in cur.description]
    rows = cur.fetchall()
    conn.close()
    return pd.DataFrame(rows, columns=cols)


st.set_page_config(page_title="Cold Chain Logistics", layout="wide")
st.title("Cold Chain Logistics Dashboard")

total = run_query("SELECT COUNT(*) AS n FROM dbo.supply_chain")["n"].iloc[0]
st.metric("Total records", f"{total:,}")

st.subheader("Records by risk class")
risk = run_query(
    "SELECT risk_classification, COUNT(*) AS n "
    "FROM dbo.supply_chain GROUP BY risk_classification"
)
st.bar_chart(risk.set_index("risk_classification"))

st.subheader("Average delay probability by risk class")
avg = run_query(
    "SELECT risk_classification, AVG(delay_probability) AS avg_delay_probability "
    "FROM dbo.supply_chain GROUP BY risk_classification"
)
st.bar_chart(avg.set_index("risk_classification"))

st.subheader("First 100 rows")
st.dataframe(run_query("SELECT TOP 100 * FROM dbo.supply_chain"))
st.divider()
st.subheader("Ask a question about the data")
question = st.text_input("Example: How many High Risk records are there?")

if st.button("Ask") and question:
    try:
        sql = question_to_sql(question)
        st.code(sql, language="sql")
        if not is_safe(sql):
            st.error("Blocked: only a single SELECT query is allowed.")
        else:
            df = run_query(sql)
            st.dataframe(df.head(200))
            st.write(summarize(question, df))
    except Exception as e:
        st.error(str(e))