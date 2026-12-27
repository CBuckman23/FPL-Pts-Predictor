import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from urllib.request import urlopen
import json
import datetime

#base url for all endpoints
base_url = 'https://fantasy.premierleague.com/api/'
#load the data from api
response = urlopen(base_url+'bootstrap-static/')
data = json.loads(response.read())

#Set up project root
project_root = Path(__file__).resolve().parents[2]

#Make directories to save the processed features to
data_splits_path = project_root/"data"/"splits"
initial_model_path = data_splits_path/"initial_model"

position_model_path = data_splits_path/"position_models"

gk_model_path = position_model_path/"gk_model"

def_model_path = position_model_path/"def_model"

mid_model_path = position_model_path/"mid_model"

fwd_model_path = position_model_path/"fwd_model"



#Functions
def rmse(predictions, targets):
    return np.sqrt(np.mean(np.square(predictions-targets)))

def save_model_stats(predictions, targets, model_name):
    date_time= datetime.datetime.now()
    model_rmse = rmse(predictions, targets)
    model_r2 = r2_score(targets, predictions)
    model_mae = mean_absolute_error(targets, predictions)
    rho, p_value = return_spearman_r(predictions, targets)
    # load the data from api
    response = urlopen(base_url + 'bootstrap-static/')
    data = json.loads(response.read())
    current_gw = next(
        event for event in data['events']
        if event['is_current']
    )
    round_num = current_gw['id']
    results = pd.DataFrame([{
        "model_name": model_name,
        "mae": model_mae,
        "rmse": model_rmse,
        "r2": model_r2,
        "rho": rho,
        "p_value": p_value,
        "round": round_num,
        "Date/Time":date_time
    }])


    results.to_csv(
        project_root/'results/model_performance.csv',
        mode = 'a',
        header = not Path(Path(__file__).resolve().parents[2]/'results/model_performance.csv').exists(),
        index = False
    )



def return_spearman_r(predictions, targets):
    try:
        rho, p_value = spearmanr(predictions, targets)
    except:
        rho, p_value = np.nan, np.nan
    return rho, p_value

def train_model(name, depth, n_estimators, train_inputs, train_targets, val_inputs, val_targets, path):
    model=RandomForestRegressor(max_depth=depth, n_estimators=n_estimators, random_state=42).fit(train_inputs, train_targets)
    model_val_preds=model.predict(val_inputs)
    save_model_stats(model_val_preds, val_targets, name)
    joblib.dump(model, path)


#Load inputs and targets from parquet files
baseline_val_inputs = pd.read_parquet(data_splits_path/'val-inputs.parquet')
baseline_train_targets = pd.Series(pd.read_parquet(data_splits_path/'train-targets.parquet')['target_points'])
baseline_val_targets = pd.Series(pd.read_parquet(data_splits_path/'val-targets.parquet')['target_points'])

initial_train_inputs = pd.read_parquet(initial_model_path/'initial_train_inputs.parquet')
initial_val_inputs = pd.read_parquet(initial_model_path/'initial_val_inputs.parquet')
initial_train_targets = pd.Series(pd.read_parquet(data_splits_path/'train-targets.parquet')['target_points'])
initial_val_targets = pd.Series(pd.read_parquet(data_splits_path/'val-targets.parquet')['target_points'])

gk_train_inputs = pd.read_parquet(gk_model_path/'gk_train_inputs.parquet')
gk_train_targets = pd.Series(pd.read_parquet(gk_model_path/'gk_train_targets.parquet')['target_points'])
gk_val_inputs = pd.read_parquet(gk_model_path/'gk_val_inputs.parquet')
gk_val_targets = pd.Series(pd.read_parquet(gk_model_path/'gk_val_targets.parquet')['target_points'])

def_train_inputs = pd.read_parquet(def_model_path/'def_train_inputs.parquet')
def_train_targets = pd.Series(pd.read_parquet(def_model_path/'def_train_targets.parquet')['target_points'])
def_val_inputs = pd.read_parquet(def_model_path/'def_val_inputs.parquet')
def_val_targets = pd.Series(pd.read_parquet(def_model_path/'def_val_targets.parquet')['target_points'])

mid_train_inputs = pd.read_parquet(mid_model_path/'mid_train_inputs.parquet')
mid_train_targets = pd.Series(pd.read_parquet(mid_model_path/'mid_train_targets.parquet')['target_points'])
mid_val_inputs = pd.read_parquet(mid_model_path/'mid_val_inputs.parquet')
mid_val_targets = pd.Series(pd.read_parquet(mid_model_path/'mid_val_targets.parquet')['target_points'])

fwd_train_inputs = pd.read_parquet(fwd_model_path/'fwd_train_inputs.parquet')
fwd_train_targets = pd.Series(pd.read_parquet(fwd_model_path/'fwd_train_targets.parquet')['target_points'])
fwd_val_inputs = pd.read_parquet(fwd_model_path/'fwd_val_inputs.parquet')
fwd_val_targets = pd.Series(pd.read_parquet(fwd_model_path/'fwd_val_targets.parquet')['target_points'])

#Baseline models
baseline_predictions_mean = [baseline_train_targets.mean()]*len(baseline_val_targets) #Baseline is just predicting the mean
baseline_predictions_last_week = baseline_val_inputs['total_points_2']
baseline_targets = baseline_val_targets

#save_model_stats(baseline_predictions_mean, baseline_targets, 'baseline_mean')
#save_model_stats(baseline_predictions_last_week,baseline_targets, 'baseline_last_week')

#Train models

models_path=project_root/'models'
models_path.mkdir(parents=True, exist_ok=True)
models_position_models_path = models_path/'position_models'
models_position_models_path.mkdir(parents=True, exist_ok=True)
#Initial decision tree model


#initial_dec_tree = DecisionTreeRegressor(max_depth=2, random_state=42).fit(initial_train_inputs, initial_train_targets)
#initial_dec_tree_val_preds = initial_dec_tree.predict(initial_val_inputs)
#save_model_stats(initial_dec_tree_val_preds, initial_val_targets, 'initial_dec_tree')
#joblib.dump(initial_dec_tree, models_path/'initial_dec_tree.joblib')

#Initial random forest model
#initial_ran_for = RandomForestRegressor(max_depth=2, random_state=42).fit(initial_train_inputs, initial_train_targets)
#initial_ran_for_val_preds = initial_ran_for.predict(initial_val_inputs)
#save_model_stats(initial_ran_for_val_preds, initial_val_targets, 'initial_ran_for')
#joblib.dump(initial_ran_for, models_path/'initial_ran_for.joblib')

#Position models
#gk_ran_for = RandomForestRegressor(max_depth=2, random_state=42).fit(gk_train_inputs, gk_train_targets)
#gk_ran_for_val_preds = gk_ran_for.predict(gk_val_inputs)
#save_model_stats(gk_ran_for_val_preds, gk_val_targets, 'gk_ran_for')
#joblib.dump(gk_ran_for, models_position_models_path/'gk_ran_for.joblib')

#def_ran_for = RandomForestRegressor(max_depth=2, random_state=42).fit(def_train_inputs, def_train_targets)
#def_ran_for_val_preds = def_ran_for.predict(def_val_inputs)
#save_model_stats(def_ran_for_val_preds, def_val_targets, 'def_ran_for')
#joblib.dump(def_ran_for, models_position_models_path/'def_ran_for.joblib')

#mid_ran_for = RandomForestRegressor(max_depth=2, random_state=42).fit(mid_train_inputs, mid_train_targets)
#mid_ran_for_val_preds = mid_ran_for.predict(mid_val_inputs)
#save_model_stats(mid_ran_for_val_preds, mid_val_targets, 'mid_ran_for')
#joblib.dump(mid_ran_for, models_position_models_path/'mid_ran_for.joblib')

#fwd_ran_for = RandomForestRegressor(max_depth=2, random_state=42).fit(fwd_train_inputs, fwd_train_targets)
#fwd_ran_for_val_preds = fwd_ran_for.predict(fwd_val_inputs)
#save_model_stats(fwd_ran_for_val_preds, fwd_val_targets, 'fwd_ran_for')
#joblib.dump(fwd_ran_for, models_position_models_path/'fwd_ran_for.joblib')

base_models_path = models_path/'base_models'
base_models_path.mkdir(parents=True, exist_ok=True)
train_model('initial_model_depth4_estimators200', 4, 200, initial_train_inputs, initial_train_targets, initial_val_inputs, initial_val_targets, base_models_path/'initial_model_depth4_estimators200.joblib')