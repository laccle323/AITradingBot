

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








##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
credentials = load_config(path=configPath / "credentials.yml")
ticker = config['ticker']
filepath = dataPath / f"{ticker}_news_data.csv"


##############################################################################
## Main

year_list = list(range(2010, datetime.utcnow().year + 1))
month_list = list(range(1, 13))

data_df = pd.DataFrame()
for _year in year_list:
    for _month in month_list:
        if (_year == datetime.utcnow().year) and (_month > datetime.utcnow().month):
            continue
        lte = f"{_year}-{str(_month).zfill(2)}-01"
        lte = str(((pd.to_datetime(lte).to_pydatetime() + timedelta(days=35)).replace(day=1) - timedelta(days=1)).date())
        print(f"{ticker}: Get News Data: {lte}")
        sys.stdout.flush()
        
        url = f"https://api.polygon.io/v2/reference/news?ticker={ticker}&published_utc.lte={lte}&order=desc&limit=1000&sort=published_utc&apiKey={credentials['polygon_api_key']}"
        res = requests.get(url, timeout=3)
        data = res.json()
        data_df_update = pd.DataFrame(data['results'])
        if len(data_df_update) == 0:
            continue
        cols = ['published_utc','publisher','title','description']
        for col in ['keywords','insights']:
            if col not in data_df_update.columns:
                data_df_update[col] = None
        
        data_df_update = data_df_update[cols]
        data_df_update['publisher'] = data_df_update['publisher'].apply(lambda x: x['name'])
        data_df_update['published_utc'] = pd.to_datetime(data_df_update['published_utc']).dt.tz_localize(None)      
        data_df = pd.concat([data_df, data_df_update])
        time.sleep(1)

data_df.sort_values('published_utc', ascending=True, inplace=True)
data_df.reset_index(drop=True, inplace=True)
data_df.drop_duplicates(['published_utc','publisher'], keep='first', inplace=True)
data_df.reset_index(drop=True, inplace=True)
data_df.to_csv(filepath, index=False)

# pd.read_csv(filepath)



















