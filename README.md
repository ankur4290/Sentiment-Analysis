# Social Media Sentiment Analysis

## Project Overview
This project uses Machine Learning to analyze the sentiment of social media posts (Twitter). It classifies tweets into three categories: **Positive**, **Negative**, and **Neutral**.

## Folder Structure
- `twitter_training.csv`: The dataset containing tweets and labels.
- `sentiment_analysis.py`: The main Python script for training and evaluation.
- `requirements.txt`: List of Python libraries required.
- `README.md`: Project documentation.

## How to Run
1. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the main script:
   ```bash
   python sentiment_analysis.py
   ```

## Methodology
1. **Data Loading**: Reading the Twitter dataset using Pandas.
2. **Preprocessing**: Cleaning text by removing URLs, punctuation, and converting to lowercase.
3. **Feature Extraction**: Using TF-IDF (Term Frequency-Inverse Document Frequency) to convert text into numbers.
4. **Model Training**: Training Logistic Regression and Naive Bayes models.
5. **Evaluation**: Measuring accuracy on a test set.

## Conclusion
This project demonstrates how traditional machine learning models can effectively classify social media sentiment with basic text preprocessing.

## Limitations
- Only looks at text, ignores images and videos in tweets.
- Does not handle sarcasm very well.
- Requires pre-labeled data for training.
