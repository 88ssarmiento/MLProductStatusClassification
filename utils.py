import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from scipy.stats import pearsonr

# Variables
nowarranty_words = ['sin garantia', 'sin garantía', 'no hay garantia', 'no hay garantía']
new_words = ['new', 'news', 'nuevo', 'nuevos', 'nuevas', 'nueva']
old_words = ['old', 'used', 'usado', 'usados', 'usada', 'usadas', 'antigua', 'antiguos', 'antiguas', 'antiguedad',
             'antiguedades', 'reliquia', 'reliquias']

def json2df(data):
    none_list = ['None', 'none', 'nan', 'NAN', '[]']
    df = pd.json_normalize(data)

    obj_columns = objects_columns(df.copy())
    for col in obj_columns:
        prefix = col
        if '.' in col:
            col = col.split('.')
        try:
            df_extract = pd.json_normalize(data, record_path=col, meta=['id'], record_prefix=prefix + '.',
                                           errors='ignore')
        except (Exception,):
            df_eval = df[[prefix, 'id']]
            df_eval = df_eval.astype(str)
            df_eval[prefix] = df_eval[prefix].replace(none_list, None)
            df_eval = df_eval.dropna(subset=prefix).reset_index(drop=True)
            if not df_eval.empty:
                df_eval[prefix] = df_eval[prefix].apply(lambda x: eval(x))
                eval_data = df_eval.to_dict(orient='records')
                df_extract = pd.json_normalize(eval_data, record_path=prefix, meta=['id'], record_prefix=prefix + '.',
                                               errors='ignore')
                df_extract = df_extract.drop_duplicates(keep='first').reset_index(drop=True)
            else:
                df_extract = df_eval
        if not df_extract.empty:
            df = df.merge(df_extract, on='id', how='outer')
            df = df.drop(prefix, axis=1)
            df = df.rename(columns={prefix + '.0': prefix})
        else:
            df = df.drop(prefix, axis=1)
    return df

def objects_columns(df):
    str_col_idx = (df.dtypes == object)
    obj_columns = []
    for col in df.loc[:, str_col_idx].columns:
        if df[col].apply(lambda x: (isinstance(x, list) or isinstance(x, dict))).any():
            obj_columns.append(col)
    return obj_columns

def inspection(df, items):
    columns = sorted(list(set(df.columns) - {'id'}))
    list_obj = []
    list_num = []
    list_bool = []
    for col in columns:
        # Identify the data type
        column_type = df[col].dtype
        # Description
        if column_type == 'object':
            df[col] = df[col].astype(str)
        s = df[col].describe()
        print(col)
        s['type'] = column_type
        # Eval repeated
        s['multi'] = repeated(df, col, 'id', items)
        # Eval nulls
        s['null'] = sum(df[col].isnull())
        if column_type == 'object':
            # df[col] = df[col].astype(str)
            # s['w_new'] = eval_words(df[col], 'new')
            # s['w_old'] = eval_words(df[col], 'old')
            # s['w_nwarranty'] = eval_words(df[col], 'no_warranty')
            list_obj.append(s)
        elif column_type == 'bool':
            list_bool.append(s)
        else:
            list_num.append(s)
    df_obj = pd.DataFrame(list_obj)
    df_num = pd.DataFrame(list_num)
    df_bool = pd.DataFrame(list_bool)
    return df_obj, df_num, df_bool

def repeated(df, col_eval, col_ref, items):
    try:
        df_column = df.drop_duplicates(subset=[col_eval, col_ref], keep='first')
    except (Exception,):
        df[col_eval] = df[col_eval].astype(str)
        df_column = df.drop_duplicates(subset=[col_eval, col_ref], keep='first')
    if len(df_column) > items:
        return True
    else:
        return False

def drop_columns(df, df_obj, df_num, df_bool):
    delete_columns = {'attributes.attribute_group_name', 'attributes.id', 'attributes.name', 'attributes.value_id',
                      'attributes.value_name', 'catalog_product_id', 'category_id', 'deal_ids', 'differential_pricing',
                      'international_delivery_mode', 'last_updated', 'listing_source',
                      'non_mercado_pago_payment_methods.id', 'non_mercado_pago_payment_methods.type', 'permalink',
                      'pictures.max_size', 'pictures.quality', 'pictures.secure_url', 'pictures.size', 'pictures.url',
                      'secure_thumbnail', 'seller_address.city.id', 'seller_address.city.name',
                      'seller_address.country.id', 'seller_address.country.name', 'seller_address.state.name',
                      'seller_id', 'shipping.dimensions', 'shipping.free_methods.id',
                      'shipping.free_methods.rule.value', 'shipping.free_methods.rule.free_mode', 'site_id',
                      'start_time', 'stop_time', 'subtitle', 'thumbnail', 'variations.attribute_combinations',
                      'variations.id', 'variations.seller_custom_field'}

    df = df.drop(list(set(df.columns) & delete_columns), axis=1)
    df_obj = df_obj.drop(labels=list(set(df_obj.index) & delete_columns))
    df_num = df_num.drop(labels=list(set(df_num.index) & delete_columns))
    df_bool = df_bool.drop(labels=list(set(df_bool.index) & delete_columns))
    return df, df_obj, df_num, df_bool

def dates_months(df, col):
    cond = df[col].isna()
    df_date = df.loc[~cond, :]
    df_date['month'] = pd.to_datetime(df_date[col]).dt.month
    df_date['month'] = df_date['month'].astype(str)
    if sum(cond) > 0:
        df_none = df.loc[cond, :]
        df_none['month'] = 'None'
        df_date = pd.concat([df_date, df_none], axis=0)
    return df_date

def find_words(df, col, words):
    s_word = df[col].apply(lambda x: sum((' ' + j + ' ') in (' ' + x.lower() + ' ') for j in words))
    return s_word

def col_to_cols(df, col):
    df_dummies = pd.get_dummies(df, columns=[col], drop_first=True)
    df_dummies = df_dummies.groupby(by='id', as_index=False).agg('sum').reset_index(drop=True)
    return df_dummies

def process(df):
    # Constants and variables
    none_list = ['None', 'none', 'nan', 'NAN']
    list_bool = ['accepts_mercadopago', 'automatic_relist', 'shipping.free_shipping', 'shipping.local_pick_up']
    list_int = ['available_quantity', 'initial_quantity', 'sold_quantity']
    list_float = ['base_price', 'price']
    list_options = ['buying_mode', 'currency_id', 'listing_type_id', 'non_mercado_pago_payment_methods.description',
                    'seller_address.state.id', 'shipping.mode', 'status', 'sub_status']
    list_variations = ['attributes.attribute_group_id', 'pictures.id', 'tags', 'variations.available_quantity',
                       'variations.picture_ids', 'variations.sold_quantity', 'descriptions']
    list_binary = ['official_store_id', 'original_price', 'parent_item_id', 'shipping.tags', 'variations.price',
                   'video_id']
    df_result = pd.DataFrame()

    # Eval each column
    columns = sorted(list(set(df.columns) - {'id'}))
    for col in columns:
        df_column = df[[col, 'id']].copy()
        # -Initially evaluate the column as string
        df_column[col] = df_column[col].astype(str)
        # Processing for each column classification
        df_column = df_column.drop_duplicates(subset=[col, 'id'], keep='first')
        # -Evaluate target
        if col == 'condition':
            df_column[col] = df_column[col].replace('used', '0')
            df_column[col] = df_column[col].replace('new', '1')
            df_column[col] = df_column[col].astype(np.int64)
        # -Evaluated as binary if they have or not have values
        if col in list_binary:
            df_column = df_column.fillna('None')
            cond = df_column[col].isin(none_list)
            df_column.loc[cond, col] = '0'
            df_column.loc[~cond, col] = '1'
            df_column[col] = df_column[col].astype(np.int64)
            df_column = df_column.groupby(by='id', as_index=False).agg({col: 'sum'}).reset_index(drop=True)
            df_column.loc[df_column[col] > 0, col] = 1
        # -Evaluate the number of variations per record
        elif col in list_variations:
            cond = df_column[col].isin(none_list)
            df_column.loc[cond, col] = None
            df_column = df_column.groupby(by='id', as_index=False).agg({col: 'count'}).reset_index(drop=True)
            df_column[col] = df_column[col].fillna(0)
        # -Evaluate the different options as individual columns
        elif col in list_options:
            df_column = col_to_cols(df_column.copy(), col)
        # -Evaluate the month from the date
        elif col == 'date_created':
            df_date = dates_months(df_column, col)
            df_date = df_date.drop('date_created', axis=1)
            df_column = col_to_cols(df_date.copy(), 'month')
        # -Identifies the presence of words related to the condition
        elif col == 'title':
            df_column[col + '.new'] = find_words(df_column, col, new_words)
            df_column[col + '.old'] = find_words(df_column, col, old_words)
            df_column = df_column.drop(col, axis=1)
        # -Identifies the presence of words related to condition and warranty
        elif col == 'warranty':
            df_column[col + '.new'] = find_words(df_column, col, new_words)
            df_column[col + '.old'] = find_words(df_column, col, old_words)
            df_column[col + '.nowarranty'] = find_words(df_column, col, nowarranty_words)
            df_column = df_column.drop(col, axis=1)
        # -Processing columns identified as boolean
        elif col in list_bool:
            cond = df_column[col].isin(['True'])
            df_column.loc[cond, col] = '1'
            df_column.loc[~cond, col] = '0'
            df_column[col] = df_column[col].astype(np.int64)
        # -Processing columns identified as integer
        elif col in list_int:
            cond = df_column[col].isin(none_list)
            df_column.loc[cond, col] = '0'
            df_column[col] = df_column[col].astype(np.int64)
        # -Processing columns identified as float
        elif col in list_float:
            cond = df_column[col].isin(none_list)
            df_column.loc[cond, col] = '0'
            df_column[col] = df_column[col].astype(np.float64)
            df_column[col] = df_column[col].round(decimals=0)
            df_column[col] = df_column[col].astype(np.int64)
        # -Add results
        if len(df_result) == 0:
            df_result = df_column
        else:
            df_result = pd.merge(df_result, df_column, how='outer', on='id')
    # Organize record by id
    df_result = df_result.sort_values(by='id', ascending=True).reset_index(drop=True)
    # Delete id as identifier
    df_result = df_result.drop('id', axis=1)

    return df_result

def pvalues_df(df):
    dfcols = pd.DataFrame(columns=df.columns)
    df_pval = dfcols.transpose().join(dfcols, how='outer')
    for r in df.columns:
        for c in df.columns:
            corr, pval = pearsonr(df[r], df[c])
            df_pval.loc[r, c] = pval

    df_pval = df_pval.round(4)
    return df_pval

def corr_graph(df_corr, path):
    plt.figure()
    sns.set(rc={'figure.figsize': (10, 10)})
    sns.heatmap(df_corr, square=True, cbar=True, xticklabels=False, yticklabels=False)
    plt.title('Feature correlation')
    plt.show()
    plt.savefig(path + '/images/corr_features.jpg')

def corr_columns(df_corr, df_pval):
    df_pval = df_pval[df_corr.columns]
    df_pval = df_pval.sort_index(axis=0)
    df_corr = df_corr.sort_index(axis=0)

    corr_result = {}
    for corr_col in df_corr.columns:
        if corr_col == 'month.1':
            corr_col = corr_col
        cond_corr = (df_corr[corr_col] > 0.98) | (df_corr[corr_col] < -0.98)
        cond_pval = df_pval[corr_col] < 0.001
        cond_total = cond_corr & cond_pval
        cols = df_corr.index[cond_total].tolist()
        cols.remove(corr_col)
        if cols:
            for col in cols:
                if col in corr_result.keys():
                    if corr_col not in corr_result[col]:
                        corr_result[corr_col] = cols
                else:
                    corr_result[corr_col] = cols

    return corr_result

def corr_target(df, target, path):
    s_target = df[target]
    df_features = df.drop(target, axis=1)
    s_corr = df_features.corrwith(s_target)
    s_corr = s_corr.abs()
    s_corr = s_corr.sort_values(ascending=False)
    sns.set_context('talk')
    sns.set_style('white')
    plt.figure(figsize=(20, 10))
    labels = [label[0:15] + '.' for label in s_corr[0: 10].index]  # 15 caracteres máx por línea
    ax = s_corr[0: 10].plot(kind='bar')
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_title('Correlation between target and features')
    ax.set(ylabel='Correlation', ylim=(0, 0.5))
    plt.tight_layout()
    plt.savefig(path + '/images/corr_target.jpg')
    plt.show()

    df_corr_target = s_corr.to_frame()
    df_corr_target = df_corr_target.reset_index()
    df_corr_target = df_corr_target.rename(columns={'index': 'feature', 0: 'corr_target'})
    return df_corr_target

def unique_corr(df, name):
    inf_index = np.tril_indices_from(df)                                    # Index under diagonal
    np_array = np.array(df)                                                 # df to np array
    np_array[inf_index] = np.nan                                            # Indexes to nan
    df_values = pd.DataFrame(np_array, columns=df.columns, index=df.index)  # New df
    df_result = df_values.stack().to_frame().reset_index().rename(
        columns={'level_0': 'feature1', 'level_1': 'feature2', 0: name})
    return df_result

def corr_features(df, target, path):
    df_features = df.drop(target, axis=1)
    # Pearson corr
    # -Values
    df_corr = df_features.corr(method='pearson')
    df_corr = df_corr.abs()
    corr_graph(df_corr.copy(), path)
    df_corr_val = unique_corr(df_corr, 'corr')
    # -p values
    df_pval = pvalues_df(df_features)
    df_corr_p = unique_corr(df_pval, 'p')

    df_corr_total = df_corr_val.merge(df_corr_p, how='left', on=['feature1', 'feature2'])
    if df_corr_total['p'].isna().sum() > 0:
        df_corr_p = df_corr_p.rename(columns={'feature1': 'x2', 'feature2': 'x1', 'p': 'p2'})
        df_corr_p = df_corr_p.rename(columns={'x2': 'feature2', 'x1': 'feature1'})
        df_corr_total = df_corr_total.merge(df_corr_p, how='left', on=['feature1', 'feature2'])
        df_corr_total.loc[df_corr_total['p'].isna(), 'p'] = df_corr_total['p2']
        df_corr_total = df_corr_total.drop('p2', axis=1)
    return df_corr_total.reset_index(drop=True)

# Modeling
def evaluate_metrics(yt, yp, yprob):
    results = {'Accuracy': np.round(accuracy_score(yt, yp), 3)}
    precision, recall, f_beta, _ = precision_recall_fscore_support(yt, yp)
    results['Recall'] = np.round(recall, 3)
    results['Precision'] = np.round(precision, 3)
    results['F1'] = np.round(f_beta, 3)
    if yprob.ndim != 1:
        yprob = yprob[:, 1]
    results['AUC'] = np.round(roc_auc_score(yt, yprob, average='weighted'), 3)
    return results

def conf_matrix(yt, yp):
    cf_lr = confusion_matrix(yt, yp, normalize='true')
    _, ax = plt.subplots(figsize=(8, 8))
    ax = sns.heatmap(cf_lr, annot=True, fmt='.2f', annot_kws={'size': 40, 'weight': 'bold'}, cmap='Blues')
    labels = ['0', '1']
    ax.set_xticklabels(labels, fontsize=25)
    ax.set_yticklabels(labels, fontsize=25)
    ax.set_title('Confusion Matrix', fontsize=25)
    ax.set_xlabel('Predicted Label', fontsize=25)
    ax.set_ylabel('True Label', fontsize=25)
    return cf_lr

def eval_metrics(results):
    width = 0.2
    fig, axlist = plt.subplots(nrows=3, ncols=1, figsize=(20, 30))
    axlist = axlist.flatten()
    for i, ax in enumerate(axlist):
        plt.figure(figsize=(12, 10), dpi=80)
        if i == 0:
            x = np.arange(2)
            xtics_val = ['Accuracy', 'AUC']
            title = 'General Metrics'
            lr_val = np.array([results['lr']['Accuracy'], results['lr']['AUC']])
            knn_val = np.array([results['knn']['Accuracy'], results['knn']['AUC']])
            svm_val = np.array([results['svm']['Accuracy'], results['svm']['AUC']])
            rf_val = np.array([results['rf']['Accuracy'], results['rf']['AUC']])
            xg_val = np.array([results['xg']['Accuracy'], results['xg']['AUC']])
        elif i == 1:
            x = np.arange(3)
            xtics_val = ['Recall', 'Precision', 'Fscore']
            title = 'Class 1 Metrics'
            lr_val = np.array([results['lr']['Recall'][1], results['lr']['Precision'][1], results['lr']['F1'][1]])
            knn_val = np.array([results['knn']['Recall'][1], results['knn']['Precision'][1], results['knn']['F1'][1]])
            svm_val = np.array([results['svm']['Recall'][1], results['svm']['Precision'][1], results['svm']['F1'][1]])
            rf_val = np.array([results['rf']['Recall'][1], results['rf']['Precision'][1], results['rf']['F1'][1]])
            xg_val = np.array([results['xg']['Recall'][1], results['xg']['Precision'][1], results['xg']['F1'][1]])
        else:
            x = np.arange(3)
            xtics_val = ['Recall', 'Precision', 'Fscore']
            title = 'Class 0 Metrics'
            lr_val = np.array([results['lr']['Recall'][0], results['lr']['Precision'][0], results['lr']['F1'][0]])
            knn_val = np.array([results['knn']['Recall'][0], results['knn']['Precision'][0], results['knn']['F1'][0]])
            svm_val = np.array([results['svm']['Recall'][0], results['svm']['Precision'][0], results['svm']['F1'][0]])
            rf_val = np.array([results['rf']['Recall'][0], results['rf']['Precision'][0], results['rf']['F1'][0]])
            xg_val = np.array([results['xg']['Recall'][0], results['xg']['Precision'][0], results['xg']['F1'][0]])

        plt.bar(x - 0.4, lr_val, width, color='#95a5a6')
        plt.bar(x - 0.2, knn_val, width, color='#95a5a6')
        plt.bar(x, svm_val, width, color='#d35400')
        plt.bar(x + 0.2, rf_val, width, color='#2980b9')
        plt.bar(x + 0.4, xg_val, width, color='#3498db')
        plt.xticks(x, xtics_val)
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.legend(['Log. Reg.', 'KNN', 'SVM', 'Random Forest', 'XGBoost'])
        plt.title(title, fontsize=25)
