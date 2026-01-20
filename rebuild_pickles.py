import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Example DataFrame
df = pd.DataFrame({
    "title": ["Inception", "Titanic", "Avengers"],
    "overview": [
        "A thief who steals corporate secrets through dream-sharing technology.",
        "A seventeen-year-old aristocrat falls in love with a kind but poor artist.",
        "Earth's mightiest heroes must come together and learn to fight as a team."
    ]
})

# Create TF-IDF matrix
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["overview"])

# Create indices
indices = pd.Series(data=range(len(df)), index=df["title"])

# Save pickles
with open("df.pkl", "wb") as f:
    pickle.dump(df, f)

with open("indices.pkl", "wb") as f:
    pickle.dump(indices, f)

with open("tfidf_matrix.pkl", "wb") as f:
    pickle.dump(tfidf_matrix, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("Pickles rebuilt successfully ✅")
