import json
import os
import re
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()

# Model names change over time. If you get a "404" or "model not found" error,
# open Google AI Studio, pick a current Flash model, and set GEMINI_MODEL in .env
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
# Optional backup model (set GEMINI_FALLBACK_MODEL in .env), used if the first fails
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL")
# Optional: shorter "thinking" can make answers faster, for example: low
# Set GEMINI_THINKING_LEVEL in .env. If Gemini returns a 400 error about it, remove it.
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL")
# Seconds to wait for Google's answer before giving up on one try
TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "90"))

SCHEMA = """
Table: dbo.supply_chain (SQL Server, T-SQL)
Columns: event_time (datetime2), vehicle_gps_latitude, vehicle_gps_longitude,
fuel_consumption_rate, eta_variation_hours, traffic_congestion_level,
warehouse_inventory_level, loading_unloading_time, handling_equipment_availability,
order_fulfillment_status, weather_condition_severity, port_congestion_level,
shipping_costs, supplier_reliability_score, lead_time_days, historical_demand,
iot_temperature, cargo_condition_status, route_risk_level, customs_clearance_time,
driver_behavior_score, fatigue_monitoring_score, disruption_likelihood_score,
delay_probability, risk_classification (varchar: 'Low Risk', 'Moderate Risk',
'High Risk'), delivery_time_deviation.
All columns are float except event_time and risk_classification.
"""

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|exec|execute|merge|"
    r"grant|revoke|into|xp_\w+)\b",
    re.I,
)

# HTTP errors that are temporary, so it is worth trying again
RETRY_CODES = (429, 500, 503)


def _call(model, prompt, key):
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    if THINKING_LEVEL:
        payload["generationConfig"] = {
            "thinkingConfig": {"thinkingLevel": THINKING_LEVEL}
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def ask_gemini(prompt):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing in your .env file")

    models = [PRIMARY_MODEL]
    if FALLBACK_MODEL:
        models.append(FALLBACK_MODEL)

    last_error = "Unknown error"
    for model in models:
        timeouts = 0
        for wait in (0, 3, 8):  # up to 3 tries per model
            time.sleep(wait)
            try:
                return _call(model, prompt, key)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8")[:300]
                last_error = f"Gemini error {e.code} ({model}): {detail}"
                if e.code not in RETRY_CODES:
                    raise RuntimeError(last_error)
            except (TimeoutError, urllib.error.URLError, ConnectionError) as e:
                reason = getattr(e, "reason", e)
                last_error = (
                    f"No answer from Gemini ({model}) after {TIMEOUT}s: {reason}"
                )
                timeouts += 1
                if timeouts >= 2:  # do not keep waiting on a model that is not answering
                    break
    raise RuntimeError(last_error)


def question_to_sql(question):
    # Remove stray quote marks that can be typed or pasted at the ends
    question = question.strip().strip("\"'\u201c\u201d\u2018\u2019").strip()
    prompt = f"""Write ONE T-SQL SELECT query for SQL Server.
{SCHEMA}
Rules: a single SELECT statement only; use TOP (not LIMIT) to limit rows;
no comments; return ONLY the SQL, with no explanation and no markdown.
Question: {question}"""
    text = ask_gemini(prompt)
    return text.replace("```sql", "").replace("```", "").strip()


def is_safe(sql):
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        return False
    if not re.match(r"^select\b", s, re.I):
        return False
    return not FORBIDDEN.search(s)


def summarize(question, df):
    preview = df.head(20).to_string(index=False)
    return ask_gemini(
        f"Question: {question}\nQuery result (up to 20 rows):\n{preview}\n"
        "Answer the question in 2 or 3 simple sentences, using only these results."
    )


if __name__ == "__main__":
    # Quick connection test: run   python ai_sql.py
    start = time.time()
    print("Model:", PRIMARY_MODEL)
    print("Reply:", ask_gemini("Reply with the single word: ready"))
    print(f"Worked, took {time.time() - start:.1f} seconds")