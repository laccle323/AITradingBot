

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




##############################################################################
## Settings

config = load_config(path=configPath / "settings.yml")
credentials = load_config(path=configPath / "credentials.yml")
fred = Fred(api_key=credentials['fred_api_key'])




##############################################################################
## Main


# Get the US GDP
# Series ID for US GDP: GDP
gdp = fred.get_series('GDP')
# Data is fetched in Billions USD, divide by 1000 to convert into Trillions
gdp = gdp / 1000
gdp = gdp.reset_index()
gdp.columns = ['date','gdp']
gdp['date'] = pd.to_datetime(gdp['date'])

# 2025-01-01 refers to Q1 2025
gdp['date'] = gdp['date'] + pd.DateOffset(months=3)

# Publish date is 1 month after
gdp['publish_date'] = gdp['date'] + pd.DateOffset(months=1)

gdp.to_csv(dataPath / f"us_gdp_data.csv", index=False)


# Get the CPI
# Series ID for CPI: CPIAUCSL
cpi = fred.get_series('CPIAUCSL')
cpi = cpi.reset_index()
cpi.columns = ['date','cpi']
cpi['date'] = pd.to_datetime(cpi['date'])

# 2025-05-01 refers to May 2025 data
cpi['date'] = cpi['date'] + pd.DateOffset(months=1)

# Publish date is 15 days after
cpi['publish_date'] = cpi['date'] + timedelta(days=15)
 
cpi.to_csv(dataPath / f"us_cpi_data.csv", index=False)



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

treasury.to_csv(dataPath / f"us_treasury_data.csv", index=False)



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

unemployment_rate.to_csv(dataPath / f"us_unemployment_rate_data.csv", index=False)



# Get the Brent Crude price
brent_crude = yf.Ticker("BZ=F").history(period='max')
brent_crude = brent_crude.reset_index()

# Exclude the last bar as it represents an incomplete daily bar, since futures is 24 hour market
brent_crude = brent_crude.head(len(brent_crude) - 1)

brent_crude.columns = ['date','open','high','low','close','volume','dividends','splits']
brent_crude['date'] = pd.to_datetime(brent_crude['date']).dt.tz_localize(None)
brent_crude.to_csv(dataPath / f"brent_crude_data.csv", index=False)


# Get the Gold price
gold = yf.Ticker("GLD").history(period='max')
gold = gold.reset_index()
gold.columns = ['date','open','high','low','close','volume','dividends','splits','capital_gains']
gold['date'] = pd.to_datetime(gold['date']).dt.tz_localize(None)
gold.to_csv(dataPath / f"gold_data.csv", index=False)


# Get the SP500 ETF price
spy = yf.Ticker("SPY").history(period='max')
spy = spy.reset_index()
spy.columns = ['date','open','high','low','close','volume','dividends','splits','capital_gains']
spy['date'] = pd.to_datetime(spy['date']).dt.tz_localize(None)
spy.to_csv(dataPath / f"spy_data.csv", index=False)












