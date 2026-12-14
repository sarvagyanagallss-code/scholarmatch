# ScholarMatch — Semantic Faculty & Research Matcher

An NLP-powered web application that matches student research interests and project ideas to faculty labs using a hybrid **TF-IDF + Latent Semantic Analysis (LSA)** retrieval engine.

## Key Features
- **Hybrid Semantic Search:** Combines TF-IDF n-gram matching with TruncatedSVD (LSA) topic embeddings and lets users compare Hybrid vs. Lexical vs. Keyword retrieval side by side.
- **Transparent Match Explanations:** Displays lexical vs. semantic score breakdowns and matched research tags for every result.
- **2D Research Landscape Map:** Visualizes cross-department faculty similarity using a 2D SVD projection in Plotly.
- **Outreach Email Helper:** Generates a tailored research inquiry draft pre-filled with the selected lab's focus areas.

## Run Locally
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run with Docker
```bash
docker build -t scholarmatch .
docker run -p 8501:8501 scholarmatch
```
