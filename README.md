# Brand Sentiment & Voice of Customer Analysis

**Business Question:** What are customers actually saying — and which products and categories need urgent CX attention?

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![NLTK](https://img.shields.io/badge/NLTK-VADER-blue?style=flat)](https://www.nltk.org)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org)

---

## Key Findings

| Finding | Metric | Business Implication |
|---------|--------|----------------------|
| Overall positive rate | ~60% of reviews | Below industry benchmark of ~70% — CX improvement needed |
| Negative rate | ~20% of reviews | ~1-in-5 customers had a poor experience |
| Most common positive themes | Quality, delivery, service | Reinforce in marketing messaging |
| Most common negative themes | Durability, returns, app crashes | Product and CX team action items |
| Highest-risk category | **[Category X]** | Concentrated negative reviews — escalate to product team |

*Note: Replace bracketed values after running the script.*

---

## Business Problem

Customer reviews are one of the richest signals a company can act on — yet most review data sits in databases, never systematically analysed. The consequence:

**1. CX teams react, not anticipate.** Without automated sentiment monitoring, quality degradation is only noticed when NPS surveys come back or a support ticket spike is flagged. By then, churn has already begun.

**2. Marketing copy disconnects from reality.** Marketing teams write about product strengths that customers don't actually care about — while ignoring the genuine differentiators (or pain points) that appear in thousands of reviews.

**3. Product prioritisation is opinion-based.** Without structured VoC data, product roadmaps rely on anecdote rather than frequency-ranked customer evidence.

---

## Methodology

### Sentiment Classification (VADER)
VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based sentiment model optimised for short-form consumer text. Each review receives a compound score from -1 (very negative) to +1 (very positive), classified as:
- **Positive:** compound ≥ 0.05
- **Neutral:** -0.05 < compound < 0.05
- **Negative:** compound ≤ -0.05

### Keyword Extraction
TF-IDF style frequency analysis on unigrams, filtered for stop words. Separate keyword clouds for positive vs. negative reviews reveal what drives satisfaction and dissatisfaction at the word level.

### Trend Analysis
Monthly aggregation of review volume and sentiment share tracks whether brand health is improving or deteriorating over time — a leading indicator for NPS.

---

## Recommendations

1. **Build a 24-hour escalation SLA for 1-star reviews.** These customers are churn risks — fast resolution can recover up to 40% of unhappy customers before they switch.

2. **Route category-level sentiment summaries to product teams weekly.** Categories with declining sentiment scores should trigger a product review sprint.

3. **Use top positive keywords as authentic marketing copy.** Reviews like "fast delivery," "works perfectly," and "exceeded expectations" test better than agency-written copy because they reflect real customer language.

4. **Track monthly % positive as a leading NPS indicator.** Sentiment trend lags actual NPS by 4-6 weeks — acting on sentiment early avoids NPS drops.

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/payaljarviya/brand-sentiment-analysis
cd brand-sentiment-analysis
```

### 2. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn nltk wordcloud
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"
```

### 3. Run the script
```bash
python brand_sentiment_analysis.py
```

### 4. Bring your own data
Replace `generate_reviews()` with:
```python
df = pd.read_csv('your_reviews.csv')
# Required columns: review_text, date, rating, category, product
```

---

## Output Files

| File | Description |
|------|-------------|
| `output/sentiment_overview.png` | Sentiment pie chart, rating distribution, sentiment by category |
| `output/sentiment_trend.png` | Monthly review volume + % positive trend |
| `output/top_keywords.png` | Top keywords for positive vs. negative reviews |
| `output/product_sentiment.png` | Lowest-sentiment products — priority action list |
| `output/sentiment_scores.csv` | Full scored dataset for CRM / BI tool integration |

---

## Skills Demonstrated

- NLP & text analytics (VADER sentiment, keyword extraction)
- Voice of Customer (VoC) programme design
- Customer experience (CX) strategy
- Time-series trend analysis
- Python: `nltk`, `pandas`, `matplotlib`, `seaborn`

---

*Author: Payal Jarviya | MBA Candidate, SKK GSB Seoul | AI & Business Analytics + Marketing Analytics*
