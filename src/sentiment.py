import numpy as np
import pandas as pd
from textblob import TextBlob


class SentimentAnalyzer:
    @staticmethod
    def _score_review_fields(reviews) -> float:
        if isinstance(reviews, list):
            scores = [
                TextBlob(str(text)).sentiment.polarity
                for text in reviews
                if str(text).strip()
            ]
            return float(np.mean(scores)) if scores else 0.0

        text = str(reviews).strip()
        return float(TextBlob(text).sentiment.polarity) if text else 0.0

    def calculate_sentiment(self, listing_df: pd.DataFrame) -> pd.DataFrame:
        df = listing_df.copy()
        source_col = "Review_Fields" if "Review_Fields" in df.columns else "Aggregated_Reviews"
        if source_col not in df.columns:
            raise ValueError("Input DataFrame must contain 'Review_Fields' or 'Aggregated_Reviews'.")

        df["Average_Sentiment"] = df[source_col].apply(self._score_review_fields)
        df["Sentiment_Label"] = df["Average_Sentiment"].apply(
            lambda s: "Positive" if s > 0.05 else ("Negative" if s < -0.05 else "Neutral")
        )

        if "Review_Fields" in df.columns:
            df = df.drop(columns=["Review_Fields"])
        return df
