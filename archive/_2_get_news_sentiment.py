

import numpy as np
import pandas as pd
import feather
import os, sys, re, ast, csv, math, gc, random, enum, argparse, json, requests, time  
from datetime import datetime, timedelta
import matplotlib.pyplot as plt 
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None) # to ensure console display all columns
pd.set_option('display.float_format', '{:0.3f}'.format)
pd.set_option('display.max_row', 50)
plt.style.use('ggplot')
from pathlib import Path
import joblib
from copy import deepcopy

root_folder = "."
projectPath = Path(rf'{root_folder}')

dataPath = projectPath / 'data'
pickleDataPath = dataPath / 'pickle'
modelPath = projectPath / 'models'
configPath = projectPath / 'config'

import pickle
def save_obj(obj, name, path=pickleDataPath):
    with open(path / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)

def load_obj(name, path=pickleDataPath):
    with open(path / f"{name}.pkl", "rb") as f:
        return pickle.load(f)






##############################################################################
## Imports

from src.utils import (
    load_config,
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import BertTokenizer, BertForSequenceClassification



##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
ticker = config['ticker']



##############################################################################
## Main


data_df = pd.read_csv(dataPath / f"{ticker}_news_data.csv")
data_df['published_utc'] = pd.to_datetime(data_df['published_utc'])
data_df['published_ny'] = pd.to_datetime(data_df['published_utc'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
data_df['published_ny_date'] = data_df['published_ny'].dt.date
data_df.dropna(inplace=True)
data_df.reset_index(drop=True, inplace=True)

def clean_text(text):
    cleaned_text = text.replace('\n', '').replace('\t', '').replace('\r', '')
    return cleaned_text
data_df['title'] = data_df['title'].apply(clean_text)
data_df['description'] = data_df['description'].apply(clean_text)
data_df = data_df.sort_values(by='published_ny', ascending=True)
data_df = data_df.drop_duplicates(subset='title', keep='first')
data_df = data_df.drop_duplicates(subset='description', keep='first')
data_df.reset_index(drop=True, inplace=True)
  
## Remove similar news that is published on the same date
unique_dates = data_df['published_ny_date'].unique()
filtered_df = pd.DataFrame()
for _date in unique_dates:
    cur_df = data_df[data_df['published_ny_date'] == _date].copy()
    if len(cur_df) > 1:
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_matrix = tfidf_vectorizer.fit_transform(cur_df['description'])
        cosine_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        cosine_sim_df = pd.DataFrame(cosine_sim_matrix, columns=cur_df.index, index=cur_df.index)
        articles_to_remove = []
        for i, row in cosine_sim_df.iterrows():
            duplicate_indices = row[row >= 0.8].index.tolist()
            if len(duplicate_indices) > 1:
                articles_to_remove.extend(duplicate_indices[1:])
        if len(articles_to_remove) > 0:
            cur_df = cur_df.drop(articles_to_remove)
    filtered_df = pd.concat([filtered_df,  cur_df])
filtered_df.reset_index(drop=True, inplace=True)


vader = SentimentIntensityAnalyzer()
new_words_dict = {
    "bear": - 2.0,
    "bull": + 2.0
}
vader.lexicon.update(new_words_dict)
vader_df = filtered_df.copy()
vader_df["vader_sentiment_score"] = vader_df['title'].apply(lambda t: vader.polarity_scores(t)['compound'])
vader_df = vader_df.loc[vader_df["vader_sentiment_score"] != 0]
vader_df = vader_df.groupby('published_ny_date')['vader_sentiment_score'].mean()
vader_df = vader_df.reset_index()


price_df = pd.read_csv(dataPath / f"spy_data.csv")
price_df['date'] = pd.to_datetime(price_df['date']).dt.date
merge_df = pd.merge(price_df['date'], vader_df, left_on='date', right_on='published_ny_date', how='left')
price_df['vader_sentiment_score'] = merge_df['vader_sentiment_score'].values
sentiment_lookback_days = 10        # To be roughly in line with YFinance max 15 days news history, correspond to 2 weeks, ie 10 trading days
price_df['vader_sentiment_score_rolling'] = price_df['vader_sentiment_score'].fillna(0).rolling(sentiment_lookback_days).sum() / (sentiment_lookback_days - price_df['vader_sentiment_score'].isna().rolling(sentiment_lookback_days).sum())


plt.hist(vader_df['vader_sentiment_score'], bins=100, color='c', alpha=0.6)
plt.show()

plt.hist(price_df['vader_sentiment_score_rolling'], bins=100, color='c', alpha=0.6)
plt.show()


## Finbert
# https://huggingface.co/yiyanghkust/finbert-tone

finbert = BertForSequenceClassification.from_pretrained('yiyanghkust/finbert-tone',num_labels=3)
tokenizer = BertTokenizer.from_pretrained('yiyanghkust/finbert-tone')

# LABEL_0: neutral; LABEL_1: positive; LABEL_2: negative
label_score_map = {0:0, 1:1, 2:-1}

finbert_sentiments = []
for title in filtered_df['title'].values:
    inputs = tokenizer(title, return_tensors="pt", padding=True)
    outputs = finbert(**inputs)[0]
    outputs = outputs.detach().numpy().flatten()
    
    outputs = np.exp(outputs) / np.sum(np.exp(outputs))
    sentiment = 0
    for i in range(len(label_score_map)):
        sentiment += outputs[i] * label_score_map[i]
    finbert_sentiments += [sentiment]
   

finbert_df = filtered_df.copy()
finbert_df["finbert_sentiment_score"] = finbert_sentiments
finbert_df = finbert_df.loc[finbert_df["finbert_sentiment_score"].abs() > 0.05]
finbert_df = finbert_df.groupby('published_ny_date')['finbert_sentiment_score'].mean()
finbert_df = finbert_df.reset_index()

merge_df = pd.merge(price_df['date'], finbert_df, left_on='date', right_on='published_ny_date', how='left')
price_df['finbert_sentiment_score'] = merge_df['finbert_sentiment_score'].values
sentiment_lookback_days = 10        # To be roughly in line with YFinance max 15 days news history, correspond to 2 weeks, ie 10 trading days
price_df['finbert_sentiment_score_rolling'] = price_df['finbert_sentiment_score'].fillna(0).rolling(sentiment_lookback_days).sum() / (sentiment_lookback_days - price_df['finbert_sentiment_score'].isna().rolling(sentiment_lookback_days).sum())

plt.hist(finbert_df['finbert_sentiment_score'], bins=100, color='c', alpha=0.6)
plt.show()

plt.hist(price_df['finbert_sentiment_score_rolling'], bins=100, color='c', alpha=0.6)
plt.show()


macro_data_to_filename_map = {
    'gdp': 'us_gdp_data',
    'cpi': 'us_cpi_data',
    'treasury_3M': 'us_treasury_data',
    'treasury_1Y': 'us_treasury_data',
    'treasury_10Y': 'us_treasury_data',
    'unemployment_rate': 'us_unemployment_rate_data',
    'brent_crude': 'brent_crude_data',
    'gold': 'gold_data',
}
for macro_data in macro_data_to_filename_map:
    macro_df = pd.read_csv(dataPath / f"{macro_data_to_filename_map[macro_data]}.csv")
    if macro_data in ['brent_crude','gold']:
        macro_df['date'] = pd.to_datetime(macro_df['date']).dt.date
        macro_df[f"{macro_data}_chg"] = (macro_df['close'] - macro_df['close'].shift(20)) / macro_df['close'].shift(20)  
        merge_df = pd.merge(price_df['date'], macro_df[['date',f"{macro_data}_chg"]], left_on='date', right_on='date', how='left')
        price_df[f"{macro_data}_chg"] = merge_df[f"{macro_data}_chg"].values
        price_df[f"{macro_data}_chg"] = price_df[f"{macro_data}_chg"].fillna(method='ffill')
    else:
        macro_df['date'] = pd.to_datetime(macro_df['date']).dt.date
        macro_df['publish_date'] = pd.to_datetime(macro_df['publish_date']).dt.date    
        if macro_data in ['treasury_3M','treasury_1Y','treasury_10Y']:
            macro_df[f"{macro_data}_chg"] = (macro_df[macro_data] - macro_df[macro_data].shift(20)) / macro_df[macro_data].shift(20)  
        else:
            macro_df[f"{macro_data}_chg"] = (macro_df[macro_data] - macro_df[macro_data].shift(1)) / macro_df[macro_data].shift(1) 
        
        macro_df = macro_df[(macro_df['publish_date'] >= price_df['date'].min()) & (macro_df['publish_date'] < price_df['date'].max())]

        # Set date to the earliest known date since 1st Jan of current year, to avoid merge issues later
        macro_df['date_map'] = macro_df['publish_date'].apply(lambda x: min(price_df['date'].values[price_df['date'].values > x]))
        macro_df.drop_duplicates('date_map', keep='first', inplace=True)
        merge_df = pd.merge(price_df['date'], macro_df[['date_map',f"{macro_data}_chg"]], left_on='date', right_on='date_map', how='left')
        price_df[f"{macro_data}_chg"] = merge_df[f"{macro_data}_chg"].values
        price_df[f"{macro_data}_chg"] = price_df[f"{macro_data}_chg"].fillna(method='ffill')









