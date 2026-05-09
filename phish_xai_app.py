"""
phish_xai_app.py
Phish-XAI — Clean Version (LLaMA override + Auto Screenshot)
"""

import streamlit as st
import pandas as pd
import re
import joblib
import shap
import datetime
import dns.resolver
import dkim
import spf
import requests
import os
import traceback
import numpy as np
import scipy.sparse
from email import message_from_string, policy
from urllib.parse import urlparse, urlunparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from ollama import chat
import subprocess

# -------------------------
# Streamlit setup
# -------------------------
st.set_page_config(page_title="Phish-XAI — LLaMA Override + Screenshot", layout="wide")
st.title("🕵️‍♂️ Phish-XAI — Explainable Phishing Detector")

DATASET_PATH = "sample_10_emails.csv"
MODEL_FILE = "phish_model.pkl"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# -------------------------
# Dataset & model utilities
# -------------------------
def load_dataset(path):
    df = pd.read_csv(path)
    df["label"] = df["label"].replace(
        {"phishing": 1, "legitimate": 0, "spam": 1, "ham": 0}
    ).astype(int)
    return df

def train_model(df):
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    X = vec.fit_transform(df.email_text.astype(str))
    y = df.label
    X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_train, Y_train)
    joblib.dump((model, vec), MODEL_FILE)
    return model, vec

# -------------------------
# URL helpers
# -------------------------
def parse_urls(text):
    return re.findall(r'https?://[^\s\'"<>]+', text)

def url_flags(u):
    flags = []
    p = urlparse(u)
    hostname = p.hostname or ""
    if "@" in p.netloc:
        flags.append("@ in domain")
    if re.match(r"^\d+\.\d+\.\d+\.\d+$", hostname):
        flags.append("uses raw IP")
    if len(u) > 120:
        flags.append("very long URL")
    if len(hostname.split(".")) >= 4:
        flags.append("many subdomains")
    if "xn--" in hostname:
        flags.append("punycode / IDN")
    return flags

def follow_redirects(url, timeout=10):
    try:
        resp = requests.get(url, allow_redirects=True, timeout=timeout, headers={"User-Agent":"Mozilla/5.0"})
        chain = [r.url for r in resp.history] + [resp.url]
        return chain, resp.status_code, None
    except Exception as e:
        return [], None, str(e)

def get_root_url(url):
    p = urlparse(url)
    if not p.scheme:
        return urlunparse(("https", p.netloc or url, "/", "", "", ""))
    return urlunparse((p.scheme, p.netloc, "/", "", "", ""))

# -------------------------
# External screenshot trigger
# -------------------------
def auto_screenshot_external(url):
    """
    Runs the separate take_screenshot.py script automatically for a given URL.
    Returns the saved screenshot path (or error message).
    """
    try:
        result = subprocess.run(
            ["python", "take_screenshot.py", url],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode == 0:
            path = result.stdout.strip()
            if path and os.path.exists(path):
                return path
            else:
                return f"(Screenshot not found: {path})"
        else:
            return f"(Screenshot process failed: {result.stderr})"
    except subprocess.TimeoutExpired:
        return "(Screenshot timeout)"
    except Exception as e:
        return f"(Screenshot error: {e})"

# -------------------------
# LLaMA helpers
# -------------------------
def extract_llama_text(response):
    try:
        if isinstance(response, dict):
            msg = response.get("message") or response.get("response") or response.get("results")
            if isinstance(msg, dict) and "content" in msg:
                return msg["content"]
            if isinstance(msg, str):
                return msg
            if isinstance(msg, list) and len(msg) and isinstance(msg[0], dict) and "content" in msg[0]:
                return msg[0]["content"]
        if hasattr(response, "message") and isinstance(response.message, dict) and "content" in response.message:
            return response.message["content"]
        return str(response)
    except Exception:
        return str(response)

def decide_label_from_llama(text):
    if not text:
        return None, None

    s = text.lower().strip()

    # ✅ Handle clear negations first
    neg_legit_patterns = [
        r"\bnot\s+(a\s+)?phishing\b",
        r"\bnot\s+(an\s+)?attack\b",
        r"\bnot\s+(a\s+)?scam\b",
        r"\bappears\s+(to\s+be\s+)?legitimate\b",
        r"\blooks\s+legit(?:imate)?\b",
        r"\bseems\s+safe\b",
    ]
    for pat in neg_legit_patterns:
        if re.search(pat, s):
            return "Legitimate", 0.95

    # ✅ Clear phishing indicators
    phishing_patterns = [
        r"\bthis\s+is\s+(a\s+)?phishing\b",
        r"\bphishing\s+email\b",
        r"\bphish(?:ing)?\b",
        r"\bmalicious\b",
        r"\bsuspicious\b",
        r"\bscam\b",
        r"\bfraud\b",
    ]
    for pat in phishing_patterns:
        if re.search(pat, s):
            return "Phishing", 0.95

    # ✅ Clear legitimacy indicators
    legit_patterns = [
        r"\blegit(?:imate)?\b",
        r"\bsafe\b",
        r"\btrusted\b",
        r"\bverified\b",
        r"\bsecure\b",
    ]
    for pat in legit_patterns:
        if re.search(pat, s):
            return "Legitimate", 0.95

    # ✅ Default: uncertain
    return None, None


def explain_with_llama(structured, plain):
    """Generate human-readable explanation via local Ollama LLaMA 3.1."""
    try:
        messages = [
            {"role": "system", "content": "You are an expert cybersecurity analyst."},
            {"role": "user", "content": f"Analyze this email evidence:\n{structured}\n\nSummary:\n{plain}\n\nExplain why it may be phishing or legitimate, list suspicious clues, and provide 3 user safety tips."}
        ]
        response = chat(model="llama3.1", messages=messages)
        return response["message"]["content"]
    except Exception as e:
        return f"(LLaMA explanation failed: {e})"

# -------------------------
# Main
# -------------------------
df = load_dataset(DATASET_PATH)
model, vec = train_model(df)

st.write("---")
st.header("📧 Analyze Email Content")
raw = st.text_area("Paste the full email source (headers + body):", height=300)

if st.button("Analyze"):
    if not raw.strip():
        st.warning("Please paste an email first.")
        st.stop()

    try:
        msg = message_from_string(raw, policy=policy.default)
        frm = msg.get("From", "")
        domain_match = re.search(r"@([\w\.-]+)", frm)
        domain = domain_match.group(1) if domain_match else None

        urls = parse_urls(raw)
        url_report = {u: url_flags(u) for u in urls}
        body_part = msg.get_body(preferencelist=("plain",))
        body_text = body_part.get_content() if body_part else raw

        # Model prediction
        X = vec.transform([body_text])
        model_prob = float(model.predict_proba(X)[0][1])
        model_label = "Phishing" if model_prob > 0.5 else "Legitimate"

        # SHAP
        try:
            X_dense = X.toarray() if scipy.sparse.issparse(X) else np.array(X)
            expl = shap.TreeExplainer(model)
            sv = expl.shap_values(X_dense)
            shap_class = sv[1] if isinstance(sv, list) and len(sv) >= 2 else sv
            shap_arr = np.ravel(shap_class)[: len(vec.get_feature_names_out())]
            top_idx = np.argsort(np.abs(shap_arr))[-10:][::-1]
            top_words = [(vec.get_feature_names_out()[i], float(shap_arr[i])) for i in top_idx]
            st.subheader("🔍 Top Influential Words (SHAP)")
            st.table(pd.DataFrame(top_words, columns=["word", "impact"]))
        except Exception as e:
            st.warning(f"SHAP explanation skipped: {e}")

        structured_items = [
            f"Domain: {domain}",
            f"Model (original): {model_label} ({model_prob*100:.1f}%)"
        ]
        for u, flags in url_report.items():
            structured_items.append(f"URL: {u} | flags: {flags}")
        structured = "\n".join(structured_items)

        st.subheader("Structured Evidence")
        st.code(structured)

        # LLaMA explanation
        st.subheader("🤖 LLaMA 3.1 Explanation")
        llm_text = explain_with_llama(structured, body_text)
        st.markdown(llm_text)

        llama_label, llama_conf = decide_label_from_llama(llm_text)
        final_label = model_label
        final_prob = model_prob

        if llama_label is not None:
            final_label = llama_label
            final_prob = llama_conf

        st.subheader("🧾 Final Assessment")
        st.write(f"**Final Decision:** {final_label} ({final_prob*100:.1f}%)")

        # --- Automatic screenshot ---
        if urls:
            first_url = urls[0]
            st.write("---")
            st.subheader("🔗 Link Forensics & Screenshot (Automatic)")
            st.write(f"First link found: {first_url}")

            chain, status, err = follow_redirects(first_url, timeout=12)
            if err:
                st.warning(f"Error following redirects: {err}")
            else:
                st.write("Redirect chain:")
                for i, u in enumerate(chain):
                    st.write(f"{i+1}. {u}")

                final = chain[-1] if chain else first_url
                st.info("🖼️ Capturing screenshot... Please wait a few seconds.")
                ss_path = auto_screenshot_external(final)

                if os.path.exists(ss_path):
                    st.image(ss_path, caption="Final page screenshot", use_container_width=True)
                    st.success(f"Screenshot saved: {ss_path}")
                else:
                    st.warning(f"Could not capture screenshot: {ss_path}")
        else:
            st.info("No URLs found; skipping screenshots.")

    except Exception as e:
        st.error(f"Error during analysis: {e}")
        st.text(traceback.format_exc())

st.write("---")
st.caption("Phish-XAI — Powered by LLaMA & Random Forest | Clean Edition")
