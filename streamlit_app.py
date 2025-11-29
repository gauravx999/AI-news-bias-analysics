# streamlit_app.py
import streamlit as st
from langchain_tools import analyze_article
import os
import validators
import requests
from bs4 import BeautifulSoup

st.set_page_config(page_title="News Bias Analyzer", layout="wide")

st.title("📰 News Bias Analyzer — Streamlit + LangChain + Hugging Face")
st.markdown("""
Paste an article text or a URL. This app will:
- summarize the article,
- check sentence-level subjectivity & loaded language,
- compute a heuristic bias score,
- propose neutral rewrites for flagged sentences.
""")

# Sidebar options
st.sidebar.header("Model configuration")
summ_model = st.sidebar.text_input("Summarizer model (HF)", value="facebook/bart-large-cnn")
sent_model = st.sidebar.text_input("Sentiment model (HF)", value="distilbert-base-uncased-finetuned-sst-2-english")
nli_model = st.sidebar.text_input("NLI model (HF)", value="roberta-large-mnli")
leaning_model = st.sidebar.text_input("Optional political-leaning classifier (HF, optional)", value="")

if leaning_model.strip() == "":
    leaning_model = None

cfg = {"summarizer": summ_model, "sentiment": sent_model, "nli": nli_model, "leaning_model": leaning_model}

# Input area
input_type = st.radio("Input type", ["Paste article text", "URL"], index=0)
text = ""
if input_type == "Paste article text":
    text = st.text_area("Paste the full article text here", height=300)
else:
    url = st.text_input("Article URL")
    if st.button("Fetch URL"):
        if not validators.url(url):
            st.error("That's not a valid URL.")
        else:
            try:
                resp = requests.get(url, timeout=15, headers={"User-Agent": "news-bias-analyzer/1.0"})
                soup = BeautifulSoup(resp.text, "html.parser")
                # naive extraction: take <article> content or big <p> blocks
                article = ""
                article_tag = soup.find("article")
                if article_tag:
                    article = " ".join([p.get_text() for p in article_tag.find_all("p")])
                else:
                    # fallback: join the largest set of <p>
                    ps = soup.find_all("p")
                    article = " ".join([p.get_text() for p in ps])
                if len(article) < 200:
                    st.warning("Fetched content is short. Consider pasting full text manually.")
                text = article
                st.success("Fetched article content (you can edit it before analyzing).")
                st.text_area("Fetched article (editable)", value=text, height=300, key="fetched")
                # ensure we use the edited text if user changed it
                text = st.session_state.get("fetched", text)
            except Exception as e:
                st.error(f"Failed to fetch URL: {e}")

# Analyze button
if st.button("Analyze", key="analyze_button") and text and len(text.strip()) > 50:
    with st.spinner("Running analysis (calls to Hugging Face)..."):
        try:
            result = analyze_article(text, config=cfg)
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    # Layout: summary | meta | evidence
    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Summary")
        st.write(result["summary"])

        st.subheader("Article sentiment (whole)")
        st.json(result["sentiment"])

        st.subheader(f"Bias score: {result['bias_score']} / 100")
        st.progress(result["bias_score"] / 100.0)

        st.subheader("Suggested neutral rewrites for flagged sentences")
        for r in result["rewrites"]:
            st.markdown(f"- **Original:** {r['original']}")
            st.markdown(f"  - **Rewrite:** {r['rewrite']}")
            st.markdown(f"  - **Reason:** {r['reason']}")
    with col2:
        st.subheader("Evidence flags (sentence level)")
        for ev in result["evidence_flags"]:
            st.markdown(f"**Sentence:** {ev.get('sentence')}")
            st.markdown(f"- Type: `{ev.get('type')}`")
            if ev.get("items"):
                st.markdown(f"- Items: {', '.join(ev.get('items'))}")
            if ev.get("score") is not None:
                st.markdown(f"- Score: {ev.get('score'):.3f}")
            st.write("---")

        if result.get("leaning"):
            st.subheader("Political leaning (model)")
            st.write(f"{result['leaning']} (conf: {result.get('leaning_conf')})")

    st.info(f"Analyzed {result.get('sentences_analyzed')} sentences. Adjust models in the sidebar to improve results.")

elif st.button("Analyze", key="analyze_error_button"):
    st.error("Please paste text or provide a URL that fetches >50 chars.")
