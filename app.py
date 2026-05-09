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
import time


st.set_page_config(page_title="Phish-XAI Forensics (Auto Screenshot)", layout="wide")
st.title("🕵️‍♂️ Phish-XAI — Explainable Phishing Detector + Auto Screenshot")
st.write("Analyzes emails for phishing, explains results with LLaMA 3.1 (Ollama), and automatically screenshots the first link found.")

DATASET_PATH = "sample_10_emails.csv"
MODEL_FILE = "phish_model.pkl"
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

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
            timeout=40
        )
        if result.returncode == 0:
            path = result.stdout.strip()
            if os.path.exists(path):
                return path
            else:
                return f"(Screenshot not found: {path})"
        else:
            return f"(Screenshot process failed: {result.stderr})"
    except subprocess.TimeoutExpired:
        return "(Screenshot timeout)"
    except Exception as e:
        return f"(Screenshot error: {e})"


def spf_check(ip, mailfrom, helo):
    try:
        r, m = spf.check2(i=ip, s=mailfrom, h=helo)
        return r
    except Exception:
        return "error"

def dkim_check(raw):
    try:
        return dkim.verify(raw.encode("utf-8", errors="ignore"))
    except Exception:
        return False

def dmarc_check(domain):
    try:
        ans = dns.resolver.resolve("_dmarc." + domain, "TXT", lifetime=4)
        return " ".join([x.to_text() for x in ans])
    except Exception:
        return None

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

        X = vec.transform([body_text])
        p = float(model.predict_proba(X)[0][1])
        lbl = "Phishing" if p > 0.5 else "Legitimate"
        st.metric("Prediction", lbl, f"{p * 100:.2f}%")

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
            f"Label (model): {lbl} ({p*100:.1f}%)"
        ]
        for u, flags in url_report.items():
            structured_items.append(f"URL: {u} | flags: {flags}")
        structured = "\n".join(structured_items)

        st.subheader("Structured Evidence")
        st.code(structured)

        st.subheader("🤖 LLaMA 3.1 Explanation")
        llm_out = explain_with_llama(structured, body_text)
        st.markdown(llm_out)

        if urls:
            first_url = urls[0]
            st.write("---")
            st.subheader("🔗 Link Forensics & Screenshots (Automatic)")
            st.write(f"First link found: {first_url}")

            chain, status, err = follow_redirects(first_url, timeout=12)
            if err:
                st.warning(f"Error following redirects: {err}")
            else:
                st.write("Redirect chain:")
                for i, u in enumerate(chain):
                    st.write(f"{i+1}. {u}")

                final = chain[-1] if chain else first_url
                st.info("🖼️ Capturing screenshot in background... Please wait 5–10 seconds.")
                ss_path = auto_screenshot_external(final)

                if os.path.exists(ss_path):
                    st.image(ss_path, caption="Final page screenshot", use_column_width=True)
                    st.success(f"Screenshot saved: {ss_path}")
                else:
                    st.warning(f"Could not capture screenshot: {ss_path}")
        else:
            st.info("No URLs found in the email body; skipping screenshots.")

    except Exception as e:
        st.error(f"Error during analysis: {e}")
        st.text(traceback.format_exc())

st.write("---")
st.caption("Phish-XAI — uses LLaMA 3.1 locally via Ollama and Playwright external automation for screenshots.")
