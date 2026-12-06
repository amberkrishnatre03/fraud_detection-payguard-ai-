import os
import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()


def get_conn():
    return psycopg2.connect(os.getenv("DATABASE_URL"))


def init_db():
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id SERIAL PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                transaction_amt FLOAT,
                card1 FLOAT,
                addr1 FLOAT,
                p_emaildomain TEXT,
                fraud_probability FLOAT,
                risk_tier TEXT,
                decision TEXT
            );
        """)


def log_transaction(amt, card1, addr1, email, prob, tier, decision):
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO transactions (transaction_amt, card1, addr1, p_emaildomain, fraud_probability, risk_tier, decision)
            VALUES (%s, %s, %s, %s, %s, %s, %s);
            """,
            (amt, card1, addr1, email, prob, tier, decision),
        )


def fetch_transactions(limit=200):
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM transactions ORDER BY created_at DESC LIMIT %s;", conn, params=(limit,))


if __name__ == "__main__":
    init_db()
    print("Database ready: 'transactions' table created.")