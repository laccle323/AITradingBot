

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





## The initial features
features_init = [
    'past_returns_20d','past_returns_50d','past_returns_200d',
    'zscore_20d','zscore_50d','zscore_200d',
    'past_std_20d','past_std_50d','past_std_200d',
    'rsi',
    # 'vader_sentiment_score_rolling','finbert_sentiment_score_rolling',
    'gdp_chg','cpi_chg','unemployment_rate_chg',
    'treasury_3M_chg','treasury_1Y_chg','treasury_10Y_chg',
    'brent_crude_chg','gold_chg',
    'arima_forward_returns_5d','arima_forward_returns_10d','arima_forward_returns_20d','arima_forward_returns_60d',
]
targets_init = [
    'forward_price_5d','forward_returns_5d',
    'forward_price_10d','forward_returns_10d',
    'forward_price_20d','forward_returns_20d',
    'forward_price_60d','forward_returns_60d',
]

## To avoid inducing too much look ahead bias, we will only use data from year 2010-2015 to determine the features
# We concat data from all tickers and analyze the behavior in general to avoid overfitting
# Note that news related features are only available since 2020-04-01, and will not be part of the feature selection

idx = model_df['date'].dt.year.isin([2010,2011,2012,2013,2014,2015])
analysis_df = model_df[idx].copy()
analysis_df = analysis_df.set_index('date')
analysis_df = analysis_df[features_init + targets_init]
analysis_df = analysis_df.dropna()
analysis_df.replace([np.inf, -np.inf], 0, inplace=True)





## Method
# 1. Similar to Granger feature selection, we compute the rankings for each of the features for different lookforward periods (5, 10, 20, 60), 
#    based on the selection ordering of the recursive forward feature selection
# 2. For further stability, we repeat 5 times using a 5 fold split
# 2. We then remove the worst performing features based on their average pvalue rank

from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

feature_selection_df = analysis_df.copy()

# Apply min max scaling prior to running the faeture selection algorithm
scaler = MinMaxScaler()
feature_selection_df[features_init] = scaler.fit_transform(feature_selection_df[features_init])

# Get the negative MSE
def get_linear_score(train_df, valid_df, target, features_current):
    model = LinearRegression()
    model.fit(train_df[features_current].values, train_df[target].values)
    preds = model.predict(valid_df[features_current].values)
    score = -mean_squared_error(valid_df[target].values, preds)
    return score

feature_rank_df = None
kf = KFold(n_splits=5)
for i, (train_index, test_index) in enumerate(kf.split(feature_selection_df)):
    print(f"Feature Selection: Fold {i}")
    for t in [5, 10, 20, 60]:
        target = f"forward_price_{t}d"
        train_df = feature_selection_df.iloc[train_index].copy()
        valid_df = feature_selection_df.iloc[test_index].copy()
        features_selected = []
        features_candidate = [c for c in features_init if c not in features_selected].copy()
        while len(features_candidate) > 0:
            score_list = []
            for feature in features_candidate:
                features_current = features_selected.copy()
                features_current += [feature]
                score = get_linear_score(
                    train_df, valid_df, target, features_current,
                )
                score_list += [score]
            # Select the feature that has the lowest MSE (note that argmax is used because negative MSE is returned)
            features_selected += [features_candidate[np.argmax(score_list)]]
            features_candidate = [c for c in features_init if c not in features_selected].copy()

        # Feature rankings based on the selection ordering, those that are selected earlier will have lower rank
        feature_rank_dict = {x: y for (x, y) in zip(features_selected, range(1,len(features_selected)+1))}
        result_df = pd.DataFrame.from_dict(feature_rank_dict, orient='index')
        result_df.columns = [f'feature_rank_f{i}_{t}d']
        if feature_rank_df is None:
            feature_rank_df = result_df.copy()
        else:
            feature_rank_df = pd.merge(feature_rank_df, result_df, how='left', left_index=True, right_index=True)
print()

# Compute the average feature rank. Lower ranked features are prefered (they tend to be selected earlier in a forward feature selection)
feature_rank_df[f'feature_rank_avg'] = feature_rank_df.mean(axis=1)
feature_rank_df.sort_values(f'feature_rank_avg', ascending=False, inplace=True)
print(feature_rank_df[f'feature_rank_avg'])

# zscore_200d                 16.250
# rsi                         15.400
# gdp_chg                     15.250
# cpi_chg                     15.000
# past_returns_50d            14.650
# past_returns_20d            13.500
# past_std_20d                13.150

# zscore_50d                  12.950
# zscore_20d                  12.600
# gold_chg                    11.850
# past_std_50d                11.150
# brent_crude_chg             10.950
# treasury_10Y_chg            10.400
# arima_forward_returns_60d    9.900
# arima_forward_returns_10d    9.350
# past_std_200d                9.200
# arima_forward_returns_20d    9.150
# unemployment_rate_chg        9.100
# treasury_3M_chg              9.000
# arima_forward_returns_5d     8.800
# treasury_1Y_chg              8.250
# past_returns_200d            7.150
# Name: feature_rank_avg, dtype: float64


## The selected features in the first pass
features_init = [
    # 'past_returns_20d','past_returns_50d',
    'past_returns_200d',
    'zscore_20d','zscore_50d',
    # 'zscore_200d',
    # 'past_std_20d',
    'past_std_50d','past_std_200d',
    # 'rsi',
    # 'vader_sentiment_score_rolling','finbert_sentiment_score_rolling',
    # 'gdp_chg','cpi_chg',
    'unemployment_rate_chg',
    'treasury_3M_chg','treasury_1Y_chg','treasury_10Y_chg',
    'brent_crude_chg','gold_chg',
    'arima_forward_returns_5d','arima_forward_returns_10d','arima_forward_returns_20d','arima_forward_returns_60d',
]


## We repeat the procedure once more after removing poor features. This is in case we missed out of certain features that are highly correlated
feature_rank_df = None
kf = KFold(n_splits=5)
for i, (train_index, test_index) in enumerate(kf.split(feature_selection_df)):
    print(f"Feature Selection: Fold {i}")
    for t in [5, 10, 20, 60]:
        target = f"forward_price_{t}d"
        train_df = feature_selection_df.iloc[train_index].copy()
        valid_df = feature_selection_df.iloc[test_index].copy()
        features_selected = []
        features_candidate = [c for c in features_init if c not in features_selected].copy()
        while len(features_candidate) > 0:
            score_list = []
            for feature in features_candidate:
                features_current = features_selected.copy()
                features_current += [feature]
                score = get_linear_score(
                    train_df, valid_df, target, features_current,
                )
                score_list += [score]
            # Select the feature that has the lowest MSE (note that argmax is used because negative MSE is returned)
            features_selected += [features_candidate[np.argmax(score_list)]]
            features_candidate = [c for c in features_init if c not in features_selected].copy()

        # Feature rankings based on the selection ordering, those that are selected earlier will have lower rank
        feature_rank_dict = {x: y for (x, y) in zip(features_selected, range(1,len(features_selected)+1))}
        result_df = pd.DataFrame.from_dict(feature_rank_dict, orient='index')
        result_df.columns = [f'feature_rank_f{i}_{t}d']
        if feature_rank_df is None:
            feature_rank_df = result_df.copy()
        else:
            feature_rank_df = pd.merge(feature_rank_df, result_df, how='left', left_index=True, right_index=True)
print()

# Compute the average feature rank. Lower ranked features are prefered (they tend to be selected earlier in a forward feature selection)
feature_rank_df[f'feature_rank_avg'] = feature_rank_df.mean(axis=1)
feature_rank_df.sort_values(f'feature_rank_avg', ascending=False, inplace=True)
print(feature_rank_df[f'feature_rank_avg'])


# treasury_10Y_chg            10.500
# zscore_50d                  10.100
# past_std_50d                 9.350

# zscore_20d                   9.350
# gold_chg                     8.700
# brent_crude_chg              8.650
# arima_forward_returns_10d    8.350
# treasury_3M_chg              8.050
# arima_forward_returns_5d     7.700
# unemployment_rate_chg        7.150
# arima_forward_returns_60d    7.000
# past_std_200d                6.600
# arima_forward_returns_20d    6.450
# treasury_1Y_chg              6.300
# past_returns_200d            5.750
# Name: feature_rank_avg, dtype: float64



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



















