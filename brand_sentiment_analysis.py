"""
Brand Sentiment & Voice of Customer Analysis
=============================================
Author: Payal Jarviya
MBA Candidate | SKK GSB Seoul | AI & Business Analytics

Business Problem:
    Companies collect thousands of customer reviews, support tickets, and social
    mentions — yet most of this text data sits unanalysed. This project builds a
    Voice of Customer (VoC) pipeline that: (1) classifies review sentiment,
    (2) extracts the dominant themes customers talk about, (3) tracks sentiment
    trend over time, and (4) surfaces the highest-impact pain points for the
    product and CX teams.

Dataset: Synthetic product reviews (generated internally — no download needed)
    To adapt: replace `generate_reviews()` with a CSV load of your own reviews.

Instructions:
    pip install pandas numpy matplotlib seaborn nltk wordcloud
    python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords')"
    python brand_sentiment_analysis.py
    Charts saved to output/
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
import re, os, warnings
warnings.filterwarnings('ignore')

# NLTK
import nltk
for resource in ['vader_lexicon', 'stopwords', 'punkt']:
    try:
        nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else resource)
    except LookupError:
        nltk.download(resource, quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords

# Optional: WordCloud (graceful fallback if not installed)
try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

# ─── PALETTE ───────────────────────────────────────────────────────────────────
NAVY   = "#1a3a5c"
BLUE   = "#2E75B6"
GREEN  = "#27AE60"
RED    = "#C0392B"
ORANGE = "#E67E22"
GRAY   = "#95a5a6"
BG     = "#f8f9fa"

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.facecolor': BG,
    'figure.facecolor': 'white',
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
})

os.makedirs('output', exist_ok=True)

# ─── REVIEW TEMPLATES ──────────────────────────────────────────────────────────
POSITIVE_REVIEWS = [
    "Absolutely love this product! The quality exceeded my expectations.",
    "Fast shipping and the item looks exactly as described. Very happy.",
    "Customer service was outstanding — resolved my issue in minutes.",
    "Great value for money. Would definitely recommend to friends.",
    "The packaging was premium and the product works perfectly.",
    "Really impressed with the build quality. Feels solid and durable.",
    "Easy to set up and the instructions were clear. 5 stars.",
    "Bought this as a gift and the recipient was thrilled with it.",
    "Excellent product. Does exactly what it says on the tin.",
    "The app integration is seamless. Makes the experience much better.",
    "Surprisingly good quality at this price point. Very satisfied.",
    "Fast delivery, great communication, and the item is perfect.",
    "Works flawlessly. Setup took less than 5 minutes.",
    "Love how compact it is without sacrificing performance.",
    "Best purchase I have made this year. Highly recommended.",
]

NEUTRAL_REVIEWS = [
    "Product is fine, does what it needs to do. Nothing special.",
    "Average quality for the price. Shipping was on time.",
    "It works as described. Nothing exceptional but no complaints.",
    "Decent product but I expected slightly better finishing.",
    "Took a while to arrive but the product itself is okay.",
    "Instructions could be clearer but figured it out eventually.",
    "Packaging was a bit damaged on arrival, product was fine.",
    "It does the job. Not the most exciting purchase I have made.",
    "Quality is acceptable. Would be better at a lower price.",
    "Reasonably good. Not sure I would buy again at full price.",
]

NEGATIVE_REVIEWS = [
    "Very disappointed. The product stopped working after two weeks.",
    "Customer service was unhelpful and took days to respond.",
    "Arrived damaged and the return process is a nightmare.",
    "Does not match the product description at all. Misleading.",
    "Poor build quality. Feels cheap and plasticky.",
    "Terrible experience. The app crashes constantly.",
    "Would not recommend. Overpriced for what you get.",
    "Product failed after first use. Requesting a refund.",
    "Horrible. Sent the wrong item and took weeks to fix.",
    "Battery life is far worse than advertised. Very frustrating.",
    "Quality has clearly declined compared to older versions.",
    "Instructions are confusing and the product is hard to assemble.",
]

CATEGORIES  = ['Electronics', 'Home & Kitchen', 'Beauty', 'Sports', 'Clothing']
PRODUCTS    = {
    'Electronics'   : ['SmartHub X', 'EarBuds Pro', 'DeskCharge 3'],
    'Home & Kitchen': ['BrewMaster 5', 'AirFresh Plus', 'KnifeSet Elite'],
    'Beauty'        : ['GlowSerum', 'HydraBalm', 'SkinFix Kit'],
    'Sports'        : ['TrailRunner X', 'GripGloves', 'YogaMat Pro'],
    'Clothing'      : ['CoolWeave Tee', 'FlexJeans', 'WarmLayer Jacket'],
}


# ─── 1. GENERATE SYNTHETIC REVIEWS ────────────────────────────────────────────
def generate_reviews(n=1500, seed=42):
    np.random.seed(seed)
    records = []
    # Realistic sentiment mix: ~60% positive, 20% neutral, 20% negative
    sentiment_pool = (
        [(r, 'positive') for r in POSITIVE_REVIEWS] * 6 +
        [(r, 'neutral')  for r in NEUTRAL_REVIEWS]  * 2 +
        [(r, 'negative') for r in NEGATIVE_REVIEWS] * 2
    )
    for i in range(n):
        text, true_sent = sentiment_pool[np.random.randint(len(sentiment_pool))]
        cat  = np.random.choice(CATEGORIES)
        prod = np.random.choice(PRODUCTS[cat])
        # Vary rating by sentiment
        if true_sent == 'positive':
            rating = np.random.choice([4, 5], p=[0.3, 0.7])
        elif true_sent == 'neutral':
            rating = np.random.choice([3, 4], p=[0.7, 0.3])
        else:
            rating = np.random.choice([1, 2], p=[0.6, 0.4])

        date = pd.Timestamp('2023-01-01') + pd.Timedelta(days=int(np.random.randint(0, 365)))
        records.append({
            'review_id': f'R{i+1001}',
            'date': date,
            'category': cat,
            'product': prod,
            'rating': rating,
            'review_text': text,
            'true_sentiment': true_sent,
        })

    df = pd.DataFrame(records).sort_values('date').reset_index(drop=True)
    print(f"\n{'='*60}")
    print(f"  Reviews generated: {len(df):,} | Categories: {df['category'].nunique()}")
    print(f"{'='*60}\n")
    return df


# ─── 2. VADER SENTIMENT SCORING ────────────────────────────────────────────────
def apply_sentiment(df):
    sia = SentimentIntensityAnalyzer()
    scores = df['review_text'].apply(lambda t: sia.polarity_scores(t))
    df['compound'] = scores.apply(lambda s: s['compound'])
    df['pos_score'] = scores.apply(lambda s: s['pos'])
    df['neg_score'] = scores.apply(lambda s: s['neg'])
    df['sentiment'] = df['compound'].apply(
        lambda c: 'positive' if c >= 0.05 else ('negative' if c <= -0.05 else 'neutral')
    )
    acc = (df['sentiment'] == df['true_sentiment']).mean()
    print(f"VADER classification accuracy vs. true labels: {acc:.1%}")
    return df


# ─── 3. KEYWORD EXTRACTION ─────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words('english')) | {
    'product', 'item', 'bought', 'purchase', 'would', 'really', 'good',
    'great', 'also', 'got', 'get', 'could', 'much', 'very', 'bit', 'even',
}

def extract_keywords(text_series, top_n=30):
    all_words = []
    for text in text_series:
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        all_words.extend([w for w in words if w not in STOP_WORDS])
    return Counter(all_words).most_common(top_n)


# ─── 4. VISUALISATIONS ─────────────────────────────────────────────────────────
def plot_sentiment_overview(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Voice of Customer — Sentiment Overview', fontsize=15, fontweight='bold')

    # Sentiment distribution
    ax = axes[0]
    counts = df['sentiment'].value_counts()
    colors = [GREEN, GRAY, RED]
    wedges, texts, autotexts = ax.pie(
        [counts.get('positive', 0), counts.get('neutral', 0), counts.get('negative', 0)],
        labels=['Positive', 'Neutral', 'Negative'],
        colors=colors, autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(11); at.set_fontweight('bold')
    ax.set_title(f'Overall Sentiment\n({len(df):,} reviews)')

    # Rating distribution
    ax = axes[1]
    rating_colors = [RED, RED, ORANGE, GREEN, GREEN]
    rating_counts = df['rating'].value_counts().sort_index()
    bars = ax.bar(rating_counts.index, rating_counts.values,
                  color=rating_colors, edgecolor='white', width=0.6)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                str(int(bar.get_height())), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_xlabel('Star Rating'); ax.set_ylabel('Number of Reviews')
    ax.set_title('Rating Distribution')
    ax.set_xticks([1, 2, 3, 4, 5])

    # Sentiment by category
    ax = axes[2]
    cat_sent = df.groupby(['category', 'sentiment']).size().unstack(fill_value=0)
    cat_sent_pct = cat_sent.div(cat_sent.sum(axis=1), axis=0)
    cat_sent_pct[['negative', 'neutral', 'positive']].plot(
        kind='barh', stacked=True, ax=ax,
        color=[RED, GRAY, GREEN], edgecolor='white'
    )
    ax.set_xlabel('Proportion of Reviews')
    ax.set_title('Sentiment by Category')
    ax.legend(['Negative', 'Neutral', 'Positive'], loc='lower right', fontsize=9)
    ax.set_ylabel('')

    plt.tight_layout()
    plt.savefig('output/sentiment_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/sentiment_overview.png")


def plot_sentiment_trend(df):
    df = df.copy()
    df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()
    monthly = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
    monthly['total'] = monthly.sum(axis=1)
    for s in ['positive', 'neutral', 'negative']:
        if s in monthly.columns:
            monthly[f'{s}_pct'] = monthly[s] / monthly['total']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.suptitle('Sentiment Trend Over Time', fontsize=14, fontweight='bold')

    # Volume
    ax1.stackplot(monthly.index,
                  monthly.get('negative', 0), monthly.get('neutral', 0),
                  monthly.get('positive', 0),
                  labels=['Negative', 'Neutral', 'Positive'],
                  colors=[RED, GRAY, GREEN], alpha=0.8)
    ax1.set_ylabel('Review Volume')
    ax1.legend(loc='upper left', fontsize=9)

    # % Positive rolling avg
    pos_pct = monthly.get('positive_pct', pd.Series(dtype=float))
    ax2.plot(monthly.index, pos_pct, color=GREEN, linewidth=2, label='% Positive')
    ax2.plot(monthly.index, pos_pct.rolling(2).mean(), color=NAVY, linewidth=2,
             linestyle='--', label='Rolling avg')
    ax2.axhline(0.5, color=RED, linestyle=':', linewidth=1, alpha=0.7)
    ax2.set_ylabel('% Positive Reviews')
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('output/sentiment_trend.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/sentiment_trend.png")


def plot_top_keywords(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Top Keywords — Positive vs. Negative Reviews', fontsize=14, fontweight='bold')

    for ax, sent, color, label in zip(
        axes,
        ['positive', 'negative'],
        [GREEN, RED],
        ['Positive Reviews', 'Negative Reviews']
    ):
        subset = df[df['sentiment'] == sent]['review_text']
        kws = extract_keywords(subset, top_n=15)
        if not kws:
            continue
        words, counts = zip(*kws)
        y_pos = range(len(words))
        ax.barh(y_pos, counts, color=color, alpha=0.85, edgecolor='white')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(words, fontsize=10)
        ax.set_xlabel('Frequency')
        ax.set_title(f'Top Keywords — {label}')
        ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig('output/top_keywords.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/top_keywords.png")


def plot_compound_by_product(df):
    top_products = df.groupby('product')['compound'].mean().nsmallest(10).index
    subset = df[df['product'].isin(top_products)]

    fig, ax = plt.subplots(figsize=(10, 6))
    order = subset.groupby('product')['compound'].mean().sort_values().index
    colors = [RED if df[df['product'] == p]['compound'].mean() < 0 else ORANGE
              for p in order]
    means  = [df[df['product'] == p]['compound'].mean() for p in order]
    ax.barh(order, means, color=colors, edgecolor='white')
    ax.axvline(0, color=NAVY, linewidth=1.5, linestyle='--')
    ax.set_xlabel('Mean VADER Compound Score')
    ax.set_title('10 Products with Lowest Average Sentiment\n(Compound Score: -1 = Very Negative, +1 = Very Positive)')

    plt.tight_layout()
    plt.savefig('output/product_sentiment.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: output/product_sentiment.png")


# ─── 5. BUSINESS SUMMARY ───────────────────────────────────────────────────────
def print_summary(df):
    pos_pct = (df['sentiment'] == 'positive').mean()
    neg_pct = (df['sentiment'] == 'negative').mean()
    avg_rating = df['rating'].mean()
    worst_cat = df.groupby('category')['compound'].mean().idxmin()
    best_cat  = df.groupby('category')['compound'].mean().idxmax()

    print(f"\n{'='*60}")
    print(f"  VOICE OF CUSTOMER — BUSINESS SUMMARY")
    print(f"{'='*60}")
    print(f"  Total reviews analysed    : {len(df):,}")
    print(f"  Overall positive rate     : {pos_pct:.1%}")
    print(f"  Overall negative rate     : {neg_pct:.1%}")
    print(f"  Average star rating       : {avg_rating:.2f} / 5.0")
    print(f"\n  Highest sentiment category : {best_cat}")
    print(f"  Lowest sentiment category  : {worst_cat}  ← Priority attention")
    print(f"\n  Strategic Recommendations:")
    print(f"  1. Escalate all 1-2 star reviews to CX team within 24h — reduces churn risk")
    print(f"  2. Investigate {worst_cat} for recurring quality/service issues")
    print(f"  3. Use top positive keywords in marketing copy — voice of real customers")
    print(f"  4. Track monthly sentiment trend as a leading indicator of NPS")
    print(f"{'='*60}\n")


# ─── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n  Brand Sentiment & Voice of Customer Analysis")
    print("  Author: Payal Jarviya | SKK GSB Seoul\n")

    df = generate_reviews(n=1500)
    df = apply_sentiment(df)

    print("\n  Generating charts...")
    plot_sentiment_overview(df)
    plot_sentiment_trend(df)
    plot_top_keywords(df)
    plot_compound_by_product(df)

    print_summary(df)
    df.to_csv('output/sentiment_scores.csv', index=False)
    print("  Full sentiment scores saved: output/sentiment_scores.csv")
    print("  Done.\n")
