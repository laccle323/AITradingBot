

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
from fredapi import Fred
from dateutil.relativedelta import relativedelta
import yfinance as yf

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import BertTokenizer, BertForSequenceClassification
import talib as ta
from statsmodels.tsa.arima.model import ARIMA
import xgboost as xgb
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, TensorDataset
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
from sklearn.preprocessing import MinMaxScaler


# Setting seed for reproducibality
def set_seed(seed: int = 100) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

# Helper function for get_torch_rnn_dataloaders
def get_rnn_dataloader_from_array(
    X_data, y_data, window_size, batch_size,
    is_test_loader=False,
):
    X, y = [], []
    for i in range(window_size, len(X_data)+1):
        feature = X_data[(i-window_size):i,:]
        target = y_data[i-1]
        X.append(feature)
        y.append(target)
    X = torch.tensor(X).float()
    y = torch.tensor(y).long()
    if is_test_loader:
        data_loader = DataLoader(TensorDataset(X, y), batch_size=1)
    else:
        data_loader = DataLoader(TensorDataset(X, y), shuffle=True, batch_size=batch_size)
    return data_loader

# Preparing torch DataLoader
def get_torch_rnn_dataloaders(
    features, target, train_df, test_df, window_size, batch_size,
):

    X_train = past_df.dropna()[features].values
    y_train = past_df.dropna()[target].values
    X_test = test_df[features].values
    y_test = test_df[target].values

    # Apply min max scaling to features
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)

    train_loader = get_rnn_dataloader_from_array(
        X_train, y_train, window_size, batch_size,
        is_test_loader=False,
    )
    test_loader = get_rnn_dataloader_from_array(X_test, y_test, window_size, batch_size, is_test_loader=True)

    return (train_loader, test_loader, scaler)

# Simple 1-layer LSTM model
class LSTMmodel(nn.Module):
    def __init__(self, input_size):
        super(LSTMmodel, self).__init__()
        self.input_size = input_size
        self.recurrent_layer = nn.LSTM(input_size=input_size, hidden_size=128, num_layers=1, batch_first=True)
        self.layer1 = nn.Linear(128, 64)
        self.layer2 = nn.Linear(64, 1)

    def forward(self, x):
        rx, (hn, cn) = self.recurrent_layer(x)
        x = self.layer1(rx[:,-1])
        output = self.layer2(x)
        return output




##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
credentials = load_config(path=configPath / "credentials.yml")
fred = Fred(api_key=credentials['fred_api_key'])
ticker = config['ticker']


##############################################################################
## Main

# The final selected set of features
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
    # 'vader_sentiment_score_rolling',
    'finbert_sentiment_score_rolling',
    # 'gdp_chg','cpi_chg',
    'unemployment_rate_chg',
    'treasury_3M_chg','treasury_1Y_chg',
    # 'treasury_10Y_chg',
    'brent_crude_chg','gold_chg',
    'arima_forward_returns_5d','arima_forward_returns_10d','arima_forward_returns_20d','arima_forward_returns_60d',
]

macro_data_dict = {}

# Get the 3 month, 1 year and 10 year treasury rates
# Series ID for Treasury Rates: DGS3MO, DGS1, DGS10
treasury_3M = fred.get_series('DGS3MO')
treasury_1Y = fred.get_series('DGS1')
treasury_10Y = fred.get_series('DGS10')

treasury = treasury_3M.reset_index()
treasury.columns = ['date','treasury_3M']

treasury_1Y = treasury_1Y.reset_index()
treasury_1Y.columns = ['date','treasury_1Y']
treasury = pd.merge(treasury, treasury_1Y, how='left', on='date')

treasury_10Y = treasury_10Y.reset_index()
treasury_10Y.columns = ['date','treasury_10Y']
treasury = pd.merge(treasury, treasury_10Y, how='left', on='date')

# There is typically a 4 day delay to publish
treasury['publish_date'] = treasury['date'] + timedelta(days=4)
macro_data_dict['treasury_3M'] = treasury.copy()
macro_data_dict['treasury_1Y'] = treasury.copy()
macro_data_dict['treasury_10Y'] = treasury.copy()


# Get the Unemployment Rate
# Series ID for Unemployment Rate: UNRATE
unemployment_rate = fred.get_series('UNRATE')
unemployment_rate = unemployment_rate.reset_index()
unemployment_rate.columns = ['date','unemployment_rate']
unemployment_rate['date'] = pd.to_datetime(unemployment_rate['date'])

# 2025-05-01 refers to May 2025 data
unemployment_rate['date'] = unemployment_rate['date'] + pd.DateOffset(months=1)

# There is typically a 5 day delay to publish
unemployment_rate['publish_date'] = unemployment_rate['date'] + timedelta(days=5)

macro_data_dict['unemployment_rate'] = unemployment_rate.copy()


# Get the Brent Crude price
brent_crude = yf.Ticker("BZ=F").history(period='max')
brent_crude = brent_crude.reset_index()
# Exclude the last bar as it represents an incomplete daily bar, since futures is 24 hour market
brent_crude = brent_crude.head(len(brent_crude) - 1)
brent_crude.columns = ['date','open','high','low','close','volume','dividends','splits']
brent_crude['date'] = pd.to_datetime(brent_crude['date']).dt.tz_localize(None)
macro_data_dict['brent_crude'] = brent_crude.copy()

# Get the Gold price
gold = yf.Ticker("GLD").history(period='max')
gold = gold.reset_index()
gold.columns = ['date','open','high','low','close','volume','dividends','splits','capital_gains']
gold['date'] = pd.to_datetime(gold['date']).dt.tz_localize(None)
macro_data_dict['gold'] = gold.copy()

pulled_data = False
while not pulled_data:
    try:
        yf_ticker = yf.Ticker("^GSPC")
        news = []
        while len(news) == 0:
            news = yf_ticker.get_news(count=1000)
        
        news_df = pd.DataFrame([x['content'] for x in news])
        cols = ['id','pubDate','title','description','summary']
        news_df = news_df[cols]
        pulled_data = True
    except:
        time.sleep(2.5)
        pass

news_df.columns = ['id','published_utc','title','description','summary']
news_df['published_utc'] = pd.to_datetime(news_df['published_utc']).dt.tz_localize(None)  
news_df['published_ny'] = pd.to_datetime(news_df['published_utc'], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
news_df['published_ny_date'] = news_df['published_ny'].dt.date


def clean_text(text):
    cleaned_text = text.replace('\n', '').replace('\t', '').replace('\r', '')
    return cleaned_text
news_df['title'] = news_df['title'].apply(clean_text)
news_df = news_df.sort_values(by='published_ny', ascending=True)
news_df = news_df.drop_duplicates(subset='title', keep='first')
news_df = news_df[['published_ny','published_ny_date','title']]
news_df.dropna(inplace=True)
news_df.reset_index(drop=True, inplace=True)

## Remove similar news that is published on the same date
unique_dates = news_df['published_ny_date'].unique()
filtered_news_df = pd.DataFrame()
for _date in unique_dates:
    cur_df = news_df[news_df['published_ny_date'] == _date].copy()
    if len(cur_df) > 1:
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_matrix = tfidf_vectorizer.fit_transform(cur_df['title'])
        cosine_sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
        cosine_sim_df = pd.DataFrame(cosine_sim_matrix, columns=cur_df.index, index=cur_df.index)
        articles_to_remove = []
        for i, row in cosine_sim_df.iterrows():
            duplicate_indices = row[row >= 0.8].index.tolist()
            if len(duplicate_indices) > 1:
                articles_to_remove.extend(duplicate_indices[1:])
        if len(articles_to_remove) > 0:
            cur_df = cur_df.drop(articles_to_remove)
    filtered_news_df = pd.concat([filtered_news_df,  cur_df])
filtered_news_df.reset_index(drop=True, inplace=True)

## Vader Sentiment
vader = SentimentIntensityAnalyzer()
new_words_dict = {
    "bear": - 2.0,
    "bull": + 2.0
}
vader.lexicon.update(new_words_dict)
vader_df = filtered_news_df.copy()
vader_df["vader_sentiment_score"] = vader_df['title'].apply(lambda t: vader.polarity_scores(t)['compound'])
vader_df = vader_df.loc[vader_df["vader_sentiment_score"] != 0]
vader_df = vader_df.groupby('published_ny_date')['vader_sentiment_score'].mean()
vader_df = vader_df.reset_index()


# Get the SP500 ETF price
model_df = yf.Ticker("SPY").history(period='max')
model_df = model_df.reset_index()
model_df.columns = ['date','open','high','low','close','volume','dividends','splits','capital_gains']
model_df['date'] = pd.to_datetime(model_df['date']).dt.tz_localize(None)

merge_df = pd.merge(model_df['date'].dt.date, vader_df, left_on='date', right_on='published_ny_date', how='left')
model_df['vader_sentiment_score'] = merge_df['vader_sentiment_score'].values
sentiment_lookback_days = 10        # To be roughly in line with YFinance max 15 days news history, correspond to 2 weeks, ie 10 trading days
model_df['vader_sentiment_score_rolling'] = model_df['vader_sentiment_score'].fillna(0).rolling(sentiment_lookback_days).sum() / (sentiment_lookback_days - model_df['vader_sentiment_score'].isna().rolling(sentiment_lookback_days).sum())



## Finbert
# https://huggingface.co/yiyanghkust/finbert-tone
finbert = BertForSequenceClassification.from_pretrained('yiyanghkust/finbert-tone',num_labels=3)
tokenizer = BertTokenizer.from_pretrained('yiyanghkust/finbert-tone')

# LABEL_0: neutral; LABEL_1: positive; LABEL_2: negative
label_score_map = {0:0, 1:1, 2:-1}

finbert_sentiments = []
for title in filtered_news_df['title'].values:
    inputs = tokenizer(title, return_tensors="pt", padding=True)
    outputs = finbert(**inputs)[0]
    outputs = outputs.detach().numpy().flatten()
    
    outputs = np.exp(outputs) / np.sum(np.exp(outputs))
    sentiment = 0
    for i in range(len(label_score_map)):
        sentiment += outputs[i] * label_score_map[i]
    finbert_sentiments += [sentiment]

finbert_df = filtered_news_df.copy()
finbert_df["finbert_sentiment_score"] = finbert_sentiments
finbert_df = finbert_df.loc[finbert_df["finbert_sentiment_score"].abs() > 0.05]
finbert_df = finbert_df.groupby('published_ny_date')['finbert_sentiment_score'].mean()
finbert_df = finbert_df.reset_index()

merge_df = pd.merge(model_df['date'].dt.date, finbert_df, left_on='date', right_on='published_ny_date', how='left')
model_df['finbert_sentiment_score'] = merge_df['finbert_sentiment_score'].values
sentiment_lookback_days = 10        # To be roughly in line with YFinance max 15 days news history, correspond to 2 weeks, ie 10 trading days
model_df['finbert_sentiment_score_rolling'] = model_df['finbert_sentiment_score'].fillna(0).rolling(sentiment_lookback_days).sum() / (sentiment_lookback_days - model_df['finbert_sentiment_score'].isna().rolling(sentiment_lookback_days).sum())

for macro_data in macro_data_dict:
    macro_df = macro_data_dict[macro_data].copy()
    macro_df = macro_df.tail(500)
    if macro_data in ['brent_crude','gold']:
        macro_df['date'] = pd.to_datetime(macro_df['date'])
        macro_df[f"{macro_data}_chg"] = (macro_df['close'] - macro_df['close'].shift(20)) / macro_df['close'].shift(20)  
        merge_df = pd.merge(model_df['date'], macro_df[['date',f"{macro_data}_chg"]], left_on='date', right_on='date', how='left')
        model_df[f"{macro_data}_chg"] = merge_df[f"{macro_data}_chg"].values
        model_df[f"{macro_data}_chg"] = model_df[f"{macro_data}_chg"].fillna(method='ffill')
    else:
        macro_df['date'] = pd.to_datetime(macro_df['date'])
        macro_df['publish_date'] = pd.to_datetime(macro_df['publish_date']) 
        if macro_data in ['treasury_3M','treasury_1Y','treasury_10Y']:
            macro_df[f"{macro_data}_chg"] = (macro_df[macro_data] - macro_df[macro_data].shift(20)) / macro_df[macro_data].shift(20)  
        else:
            macro_df[f"{macro_data}_chg"] = (macro_df[macro_data] - macro_df[macro_data].shift(1)) / macro_df[macro_data].shift(1) 
        
        macro_df = macro_df[(macro_df['publish_date'] >= model_df['date'].min()) & (macro_df['publish_date'] < model_df['date'].max())]

        # Set date to the earliest known date since 1st Jan of current year, to avoid merge issues later
        macro_df['date_map'] = macro_df['publish_date'].apply(lambda x: min(model_df['date'].values[model_df['date'].values > x]))
        macro_df.drop_duplicates('date_map', keep='first', inplace=True)
        merge_df = pd.merge(model_df['date'], macro_df[['date_map',f"{macro_data}_chg"]], left_on='date', right_on='date_map', how='left')
        model_df[f"{macro_data}_chg"] = merge_df[f"{macro_data}_chg"].values
        model_df[f"{macro_data}_chg"] = model_df[f"{macro_data}_chg"].fillna(method='ffill')


# Returns
model_df['past_returns'] = (model_df['close'] - model_df['close'].shift(1)) / model_df['close'].shift(1)
model_df['past_returns_20d'] = (model_df['close'] - model_df['close'].shift(20)) / model_df['close'].shift(20)
model_df['past_returns_50d'] = (model_df['close'] - model_df['close'].shift(50)) / model_df['close'].shift(50)
model_df['past_returns_200d'] = (model_df['close'] - model_df['close'].shift(200)) / model_df['close'].shift(200)

# Normalized Prices
model_df['zscore_20d'] = (model_df['close'] - model_df['close'].rolling(20).mean()) / model_df['close'].rolling(20).std()
model_df['zscore_50d'] = (model_df['close'] - model_df['close'].rolling(50).mean()) / model_df['close'].rolling(50).std()
model_df['zscore_200d'] = (model_df['close'] - model_df['close'].rolling(200).mean()) / model_df['close'].rolling(200).std()

# Volatility
model_df['past_std_20d'] = model_df['past_returns'].rolling(20).std()
model_df['past_std_50d'] = model_df['past_returns'].rolling(50).std()
model_df['past_std_200d'] = model_df['past_returns'].rolling(200).std()

# ARIMA
arima_data_start_year = 2007

arima_df = model_df[['date','close']].copy()
arima_df['date'] = pd.to_datetime(arima_df['date'])
arima_df = arima_df[arima_df['date'].dt.year >= arima_data_start_year]

date_list = list(arima_df['date'].tail(20))
arima_df = arima_df.set_index('date')

warnings.filterwarnings("ignore")
arima_predictions_dict = {}
for t in [5, 10, 20, 60]:
    arima_predictions_dict[t] = {}
    for _date in date_list:
        # print(f"# ARIMA: {ticker}: {t}: {_date}")
        train_df = arima_df[arima_df.index <= _date].copy()

        # We sample the prices at a interval of t
        idx = np.arange(0, len(train_df), t)
        
        # The shift the index right to keep the latest price
        idx = idx + len(train_df) - max(idx) - 1
        
        try:
            model = ARIMA(train_df.iloc[idx]['close'], order=[1, 1, 1])
            model_fit = model.fit()
        except:
            model = ARIMA(train_df.iloc[idx]['close'], order=[1, 1, 1], enforce_stationarity=False)     # In case model fitting failed, which happens sometimes for large t (120), due to low data
            model_fit = model.fit()       
 
        arima_predictions_dict[t][_date] = {}
        arima_predictions_dict[t][_date][f'arima_{t}d'] = model_fit.forecast().values[0]


for t in [5, 10, 20, 60]:
    prediction_df = pd.DataFrame.from_dict(arima_predictions_dict[t]).T
    merge_df = pd.merge(pd.to_datetime(model_df['date']), prediction_df, left_on='date', right_index=True, how='left')
    model_df[f'arima_{t}d'] = merge_df[f'arima_{t}d'].values
    model_df[f'arima_forward_returns_{t}d'] = (model_df[f'arima_{t}d'] - model_df['close']) / model_df['close']


model_df = model_df.tail(20)
model_df = model_df.fillna(0)
model_df.replace([np.inf, -np.inf], 0, inplace=True)
past_df_init = model_df[['date','close'] + features].copy()


# Generic hyperparameters for LSTM
window_size = 10        # window size is 10 as we only have 2 weeks of news data from YFinance

xgboost_model_dict = load_obj("xgboost_model_dict")

predictions_dict = {}
for t in [5, 10, 20, 60]:
    predictions_dict[t] = {}
    past_df = past_df_init.copy()
    past_df[f'forward_returns_{t}d'] = 0
    set_seed(100)
    (train_loader, test_loader, scaler) = get_torch_rnn_dataloaders(features, f'forward_returns_{t}d', past_df, past_df, window_size, 1)
    input_size = len(features)
    model = None
    model = LSTMmodel(input_size).to(device)
    model.load_state_dict(torch.load(modelPath / f"lstm_model_{t}", weights_only=True))
    returns_preds = []
    with torch.no_grad():
        model.eval()
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            returns_preds.append(y_pred.cpu().numpy().flatten()[0])
    returns_preds = np.array(returns_preds)
    returns_pred = float(returns_preds[-1])
    price_pred = float(past_df['close'].tail(1).values[0]) * (1 + returns_pred)

    predictions_dict[t]['lstm'] = {}
    predictions_dict[t]['lstm']['returns_pred'] = returns_pred
    predictions_dict[t]['lstm']['price_pred'] = price_pred

    returns_preds = xgboost_model_dict[t].predict(xgb.DMatrix(past_df[features].copy())) 
    returns_pred = float(returns_preds[-1])
    price_pred = float(past_df['close'].tail(1).values[0]) * (1 + returns_pred)

    predictions_dict[t]['xgboost'] = {}
    predictions_dict[t]['xgboost']['returns_pred'] = returns_pred
    predictions_dict[t]['xgboost']['price_pred'] = price_pred


print(f"###  Predictions as of EOD: {str(pd.Timestamp(past_df['date'].tail(1).values[0]).to_pydatetime().date())}  ###")
print()
for t in [5, 10, 20, 60]:
    for m in ['lstm','xgboost']:
        print(f"# {m}: predicted {t} days price: {predictions_dict[t][m]['price_pred']:,.2f}")
        print(f"# {m}: predicted {t} days returns: {predictions_dict[t][m]['returns_pred']:.2%}")
        print()


###  Predictions as of EOD: 2025-07-03  ###

# lstm: predicted 5 days price: 625.04
# lstm: predicted 5 days returns: -0.05%

# xgboost: predicted 5 days price: 626.11
# xgboost: predicted 5 days returns: 0.12%

# lstm: predicted 10 days price: 625.17
# lstm: predicted 10 days returns: -0.03%

# xgboost: predicted 10 days price: 623.02
# xgboost: predicted 10 days returns: -0.37%

# lstm: predicted 20 days price: 625.19
# lstm: predicted 20 days returns: -0.02%

# xgboost: predicted 20 days price: 631.89
# xgboost: predicted 20 days returns: 1.05%

# lstm: predicted 60 days price: 625.25
# lstm: predicted 60 days returns: -0.01%

# xgboost: predicted 60 days price: 630.43
# xgboost: predicted 60 days returns: 0.81%




