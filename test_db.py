from sqlalchemy import text

from backend.database import engine


with engine.connect() as connection:
    total = connection.execute(
        text("SELECT COUNT(*) FROM dbo.supply_chain")
    ).scalar_one()
    print("Total rows:", total)

    rows = connection.execute(text("""
        SELECT risk_classification, COUNT(*)
        FROM dbo.supply_chain
        GROUP BY risk_classification
    """)).all()
    for row in rows:
        print(row)

