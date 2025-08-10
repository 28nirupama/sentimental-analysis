import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Load Excel dataset
df = pd.read_csv("Product Review dataset.csv")


# Display basic info
print("Data Info:\n", df.info())
print("\nSentiment Counts:\n", df['Sentiment'].value_counts())

# Plot class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Sentiment', data=df, palette='pastel')
plt.title('Sentiment Distribution')
plt.savefig("sentiment_distribution.png")
plt.show()

# Review length analysis
df['Review Length'] = df['Review Text'].apply(lambda x: len(str(x).split()))
plt.figure(figsize=(8,4))
sns.histplot(df['Review Length'], bins=10, kde=True)
plt.title('Review Length Distribution')
plt.xlabel('Number of Words')
plt.ylabel('Frequency')
plt.savefig("review_length_distribution.png")
plt.show()

# Word clouds by sentiment
for sentiment in df['Sentiment'].unique():
    text = " ".join(df[df['Sentiment'] == sentiment]['Review Text'])
    wordcloud = WordCloud(width=600, height=300, background_color='white').generate(text)
    plt.figure(figsize=(7,4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'Word Cloud - {sentiment}')
    plt.savefig(f"wordcloud_{sentiment}.png")
    plt.show()
