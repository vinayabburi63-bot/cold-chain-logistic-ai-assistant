import os
import pymssql
from dotenv import load_dotenv

load_dotenv()

conn = pymssql.connect(
    server=os.getenv("SQL_SERVER_HOST"),
    port=os.getenv("SQL_SERVER_PORT"),
    user=os.getenv("SQL_SERVER_USER"),
    password=os.getenv("SQL_SERVER_PASSWORD"),
    database=os.getenv("SQL_SERVER_DB"),
)
cur = conn.cursor()

cur.execute("SELECT COUNT(*) FROM dbo.supply_chain")
print("Total rows:", cur.fetchone()[0])

cur.execute("""
    SELECT risk_classification, COUNT(*)
    FROM dbo.supply_chain
    GROUP BY risk_classification
""")
for row in cur.fetchall():
    print(row)

conn.close()

