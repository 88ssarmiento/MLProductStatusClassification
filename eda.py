# Libraries
# Libraries from third parties
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

# Own libraries
from utils import json2df, inspection, drop_columns, process, corr_features, corr_target

# Variables
path = os.getcwd()
dataframes = os.listdir(path + '/dataframes/')

if __name__ == '__main__':
    # 1. Read data
    print('\n1. Read data and Transform to df')
    if 'df.gzip' not in dataframes:
        # Read data
        data = [json.loads(x) for x in open('MLA_100k_checked_v3.jsonlines')]
        # Transform data to df
        start = time.time()
        df = json2df(data)
        # df = json2df_pll(data, num_workers=1)  # No es mejor
        end = time.time()
        print(f' -Time: {end - start:.2f} s')
        df.to_parquet(path + '/dataframes/df.gzip', compression='gzip')
        print(' -df saved')
    else:
        df = pd.read_parquet(path + '/dataframes/df.gzip')
        print(' -df loaded')

    # 2. Data Inspection
    print('\n2. Inspection')
    print(' -Dataframe information')
    print(df.info())
    items = df['id'].nunique()
    print(f'\n -Unique items: {items}')
    if 'df_obj.gzip' in dataframes:
        df_obj = pd.read_parquet(path + '/dataframes/df_obj.gzip')
        df_num = pd.read_parquet(path + '/dataframes/df_num.gzip')
        df_bool = pd.read_parquet(path + '/dataframes/df_bool.gzip')
        print(' -df types load')
    else:
        df_obj, df_num, df_bool = inspection(df.copy(), items)
        df_obj.astype(str).to_parquet(path + '/dataframes/df_obj.gzip', compression='gzip')
        df_num.astype(str).to_parquet(path + '/dataframes/df_num.gzip', compression='gzip')
        df_bool.astype(str).to_parquet(path + '/dataframes/df_bool.gzip', compression='gzip')
        print(' -df types saved')

    # 3. Initial data cleaning and feature engineering
    print('\n3. Initial data cleaning and feature engineering')
    if 'df_clean.gzip' in dataframes:
        df_clean = pd.read_parquet(path + '/dataframes/df_clean.gzip')
        print(' -df_clean load')
    else:
        # Delete columns
        print(' -Unnecessary columns deleted')
        df, df_obj, df_num, df_bool = drop_columns(df, df_obj, df_num, df_bool)
        # Process
        print(' -Process')
        df_clean = process(df)
        df_clean.to_parquet(path + '/dataframes/df_clean.gzip', compression='gzip')
        print(' -df_clean saved')

    # 4. Exploratory Data Analysis
    print('\n4. Exploratory Data Analysis')
    # 4.1. Class imbalance check
    print('\n4.1. Class imbalance check')
    print(df_clean['condition'].value_counts(normalize=True))
    sns.set_context('talk')
    sns.set_style('white')
    plt.figure(figsize=(10, 10))
    df_clean['condition'].value_counts(normalize=True).plot.bar(color=['green', 'red'])
    plt.savefig(path + '/images/balance.jpg')
    plt.show()
    # 4.2. Correlation
    print('\n4.2. Correlation')
    if 'df_corr_target.gzip' in dataframes:
        df_corr_target = pd.read_parquet(path + '/dataframes/df_corr_target.gzip')
        df_corr_features = pd.read_parquet(path + '/dataframes/df_corr_features.gzip')
        print(' -df_corr load')
    else:
        df_corr_target = corr_target(df_clean, 'condition', path)
        df_corr_features = corr_features(df_clean, 'condition', path)
        df_corr_target.to_parquet(path + '/dataframes/df_corr_target.gzip', compression='gzip')
        df_corr_features.to_parquet(path + '/dataframes/df_corr_features.gzip', compression='gzip')
        print(' -df_corr saved')

    # 5. Data processing and feature engineering
    print('\n5. Data processing and feature engineering')
    if 'df_total.gzip' in dataframes:
        df_total = pd.read_parquet(path + '/dataframes/df_total.gzip')
        print(' -df_total load')
    else:
        df_ctf1 = df_corr_target.rename(columns={'feature': 'feature1', 'corr_target': 'corr_target1'})
        df_ctf2 = df_corr_target.rename(columns={'feature': 'feature2', 'corr_target': 'corr_target2'})
        df_corr_features = df_corr_features.merge(df_ctf1, on='feature1', how='left')
        df_corr_features = df_corr_features.merge(df_ctf2, on='feature2', how='left')
        df_fdrop = df_corr_features.loc[(df_corr_features['corr'] > 0.90) & (df_corr_features['p'] < 0.05)]
        print(df_fdrop)
        df_total = df_clean.drop(['buying_mode_classified', 'available_quantity', 'base_price', 'shipping.mode_me2',
                                  'variations.sold_quantity', 'non_mercado_pago_payment_methods.description_MasterCard',
                                  'non_mercado_pago_payment_methods.description_American Express',
                                  'non_mercado_pago_payment_methods.description_Efectivo',
                                  'non_mercado_pago_payment_methods.description_Visa',
                                  'non_mercado_pago_payment_methods.description_Visa Electron'], axis=1)
        df_total.to_parquet(path + '/dataframes/df_total.gzip', compression='gzip')
        print(' -df_corr saved')
