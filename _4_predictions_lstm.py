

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
ticker = config['ticker']
model_start_year = 2010



##############################################################################
## Main

model_df = pd.read_csv(dataPath / f"model_data.csv")
model_df['date'] = pd.to_datetime(model_df['date'])
model_df = model_df[model_df['date'].dt.year >= model_start_year]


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

# Generic hyperparameters for LSTM
window_size = 10        # window size is 10 as we only have 2 weeks of news data from YFinance
batch_size = 32
learning_rate = 0.001
epochs = 100

try:
    predictions_dict = load_obj("lstm_predictions")
except:
    predictions_dict = {}


for t in [5, 10, 20, 60]:
    if t not in predictions_dict:
        predictions_dict[t] = {}

    for test_year in range(2015, 2026):
        print(f"# LSTM Predictions: {ticker}: {t}: {test_year}")

        # Data in the previous years to train the model
        past_df = model_df[model_df['date'].dt.year < test_year].copy()
        past_df = past_df[['date','close'] + features + targets_init]
        past_df = past_df.dropna()
        past_df.replace([np.inf, -np.inf], 0, inplace=True)
        # Since we have only 5 years of news data, we need to retrict data for model training to past 5 years
        past_df = past_df.tail(1250)

        # Make prediction for the current year
        test_df = model_df[model_df['date'].dt.year == test_year].copy()
        test_df = test_df[['date','close'] + features + targets_init]
        test_df = test_df.dropna()
        test_df.replace([np.inf, -np.inf], 0, inplace=True)
        test_dates = list(test_df['date'])  
 
        to_continue = True
        for test_date in test_dates:
            if test_date not in predictions_dict[t]:
                to_continue = False
        if to_continue:
            continue
    
        set_seed(100)
        # Test data need to be windowed, since for the 1st few elements of the test data, model predictions requires past features that are only contained in the past_df
        test_df_windowed = pd.concat([past_df, test_df]).copy()
        test_df_windowed = test_df_windowed.tail(len(test_df) + window_size-1)
        (train_loader, test_loader, scaler) = get_torch_rnn_dataloaders(features, f'forward_returns_{t}d', past_df, test_df_windowed, window_size, batch_size)

        input_size = len(features)
        criterion = nn.MSELoss()        # Use MSE loss for regression
        model = LSTMmodel(input_size).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        for e in range(1, epochs+1):
            train_epoch_loss = 0
            train_epoch_acc = 0
            model.train()
            for X_train_batch, y_train_batch in train_loader:
                if X_train_batch.shape[0] == 1:
                    continue
                X_train_batch, y_train_batch = X_train_batch.to(device), y_train_batch.to(device)
                optimizer.zero_grad()
                y_train_pred = model(X_train_batch)
                train_loss = criterion(y_train_pred, y_train_batch.float())
                train_loss.backward()
                optimizer.step()

        returns_preds = []
        with torch.no_grad():
            model.eval()
            for X_batch, _ in test_loader:
                X_batch = X_batch.to(device)
                y_pred = model(X_batch)
                returns_preds.append(y_pred.cpu().numpy().flatten()[0])
        returns_preds = np.array(returns_preds)

        price_preds = test_df['close'] * (1 + returns_preds)
        for y_pred, y_true, test_date in zip(price_preds, test_df[f'forward_price_{t}d'].values, test_dates):
            predictions_dict[t][test_date] = {}
            predictions_dict[t][test_date][f'predicted_price_{t}d'] = float(y_pred)
            predictions_dict[t][test_date][f'forward_price_{t}d'] = float(y_true)

save_obj(predictions_dict, "lstm_predictions")


















