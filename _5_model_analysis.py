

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

from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score

def rmse(y_true, y_pred):
    rmse_value = np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse_value



##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
ticker = config['ticker']
model_start_year = 2010



##############################################################################
## Main

# models = ['xgboost','lstm']
models = ['xgboost','lstm','prophet']
periods = ['all','covid','trade_war']


result_df = None
for t in [5, 10, 20, 60]:
    result_list = []

    for period in periods:
        for model in models:
            predictions_dict = load_obj(f"{model}_predictions")
            predictions_df = pd.DataFrame(predictions_dict[t]).T
            predictions_df = predictions_df.dropna()
    
            predictions_df['all'] = True
            predictions_df['covid'] = False
            idx = (predictions_df.index >= datetime(2020,2,1)) & (predictions_df.index <= datetime(2020,12,31))
            predictions_df.loc[idx, 'covid'] = True
    
            predictions_df['trade_war'] = False
            idx = (predictions_df.index >= datetime(2018,1,1)) & (predictions_df.index <= datetime(2020,12,31))
            predictions_df.loc[idx, 'trade_war'] = True
    
            period_predictions_df = predictions_df[predictions_df[period]].copy()
            result_dict = {}   
            result_dict['period'] = period 
            result_dict['model'] = model
            result_dict[f'rmse_{t}d'] = rmse(period_predictions_df[f'forward_price_{t}d'], period_predictions_df[f'predicted_price_{t}d'])
            # result_dict[f'mae_{t}d'] = mean_absolute_error(period_predictions_df[f'forward_price_{t}d'], period_predictions_df[f'predicted_price_{t}d'])
            # result_dict[f'mape_{t}d'] = mean_absolute_percentage_error(period_predictions_df[f'forward_price_{t}d'], period_predictions_df[f'predicted_price_{t}d'])
            # result_dict[f'r2_{t}d'] = r2_score(period_predictions_df[f'forward_price_{t}d'], period_predictions_df[f'predicted_price_{t}d'])
            result_list += [deepcopy(result_dict)]

    if result_df is None:
        result_df = pd.DataFrame(result_list).copy()
    else:
        result_df = pd.merge(result_df, pd.DataFrame(result_list).copy(), how='left', on=['period','model'])

print(result_df)
result_df.to_csv(dataPath / 'results.csv', index=False)



## Notes
# 1. We have included prophet to serve as benchmark
# 2. LSTM seems to have better performance during stable market conditions
# 3. XGBoost seems to have better performance during market turmoils
# 4. Both Models outperforms prophet significantly, due to the use of additional features as model inputs

#       period    model  rmse_5d  rmse_10d  rmse_20d  rmse_60d
# 0        all  xgboost    8.991    12.383    18.168    30.204
# 1        all     lstm    7.878    10.976    15.205    25.130
# 2        all  prophet   13.433    15.425    18.060    26.994
# 3      covid  xgboost   11.721    17.095    25.901    25.647
# 4      covid     lstm   11.557    16.747    25.217    33.121
# 5      covid  prophet   25.950    29.155    32.992    36.403
# 6  trade_war  xgboost    7.783    11.066    16.220    22.505
# 7  trade_war     lstm    7.655    10.948    16.042    25.632
# 8  trade_war  prophet   16.392    18.564    21.334    30.198













