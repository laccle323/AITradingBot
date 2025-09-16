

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
import talib as ta
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb
warnings.filterwarnings("ignore")

from prophet import Prophet
import logging
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").disabled=True


##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
ticker = config['ticker']
model_start_year = 2010



##############################################################################
## Main

model_df = pd.read_csv(dataPath / f"model_data.csv")
model_df['date'] = pd.to_datetime(model_df['date'])
# model_df = model_df[model_df['date'].dt.year >= model_start_year]


## The final selected set of features
features = [
    # 'past_returns_20d','past_returns_50d',
    'past_returns_200d',
    'zscore_20d',
    # 'zscore_50d',
    # 'zscore_200d',
    # 'past_std_20d',
    # 'past_std_50d',
    'past_std_200d',
    # 'rsi',
    # 'vader_sentiment_score_rolling','finbert_sentiment_score_rolling',
    # 'gdp_chg','cpi_chg',
    'unemployment_rate_chg',
    'treasury_3M_chg','treasury_1Y_chg',
    # 'treasury_10Y_chg',
    'brent_crude_chg','gold_chg',
    'arima_forward_returns_5d','arima_forward_returns_10d','arima_forward_returns_20d','arima_forward_returns_60d',
]
targets_init = [
    'forward_price_5d','forward_returns_5d',
    'forward_price_10d','forward_returns_10d',
    'forward_price_20d','forward_returns_20d',
    'forward_price_60d','forward_returns_60d',
]


test_dates = list(model_df[model_df['date'].dt.year >= model_start_year]['date'])

try:
    predictions_dict = load_obj("prophet_predictions")
except:
    predictions_dict = {}

for t in [5, 10, 20, 60]:
    if t not in predictions_dict:
        predictions_dict[t] = {}
    for test_date in test_dates:
        if test_date in predictions_dict[t]:
            continue
        print(f"# Prophet Predictions: {ticker}: {t}: {test_date.date()}")
        train_df = model_df[model_df['date'] <= test_date].copy()
        train_df = train_df.tail(1250)
        forward_date = train_df[f"forward_date_{t}d"].iloc[-1]
        if pd.isna(forward_date):
            continue

        model = Prophet()
        prophet_df = train_df[['date','close']].copy()
        prophet_df.columns = ['ds','y']
        model.fit(prophet_df)
        periods = (pd.to_datetime(forward_date) - prophet_df['ds'].iloc[-1]).days
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        predictions_dict[t][test_date] = {}
        predictions_dict[t][test_date][f'predicted_price_{t}d'] = float(forecast['yhat'].iloc[-1])
        predictions_dict[t][test_date][f'forward_price_{t}d'] = float(train_df[f'forward_price_{t}d'].iloc[-1]  )        
    

save_obj(predictions_dict, "prophet_predictions")


















