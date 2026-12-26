import pandas as pd
import numpy as np
from pathlib import Path

#Set up project root
project_root = Path(__file__).resolve().parents[2]

#Make directories to save the processed features to
data_splits_path = project_root/"data"/"splits"
data_raw_path = project_root/"data"/"raw"
initial_model_path = data_splits_path/"initial_model"
initial_model_path.mkdir(parents=True, exist_ok=True)
position_model_path = data_splits_path/"position_models"
gk_model_path = position_model_path/"gk_model"
gk_model_path.mkdir(parents=True, exist_ok=True)
def_model_path = position_model_path/"def_model"
def_model_path.mkdir(parents=True, exist_ok=True)
mid_model_path = position_model_path/"mid_model"
mid_model_path.mkdir(parents=True, exist_ok=True)
fwd_model_path = position_model_path/"fwd_model"
fwd_model_path.mkdir(parents=True, exist_ok=True)


train_df = pd.read_parquet(data_raw_path/'train-df.parquet')
val_df = pd.read_parquet(data_raw_path/'val-df.parquet')
train_inputs = pd.read_parquet(data_splits_path/'train-inputs.parquet')
val_inputs = pd.read_parquet(data_splits_path/'val-inputs.parquet')

#Setup features
initial_train_inputs = train_inputs.drop('element_type', axis=1)
initial_val_inputs = val_inputs.drop('element_type', axis=1)
initial_train_inputs.to_parquet(initial_model_path/'initial_train_inputs.parquet', index = False)
initial_val_inputs.to_parquet(initial_model_path/'initial_val_inputs.parquet', index = False)
#targets are the entire target data frame so no change needed

#GK features & targets
gk_train_inputs = train_inputs.loc[train_inputs['element_type']==1]
gk_val_inputs = val_inputs.loc[val_inputs['element_type']==1]

gk_train_inputs = gk_train_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goals_conceded', 'expected_goals_conceded_2','target_fdr', 'target_was_home']]
gk_val_inputs = gk_val_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goals_conceded', 'expected_goals_conceded_2','target_fdr', 'target_was_home']]

gk_train_targets = train_df.loc[train_df['element_type']==1]['target_points']
gk_val_targets = val_df.loc[val_df['element_type']==1]['target_points']

gk_train_inputs.to_parquet(gk_model_path/'gk_train_inputs.parquet', index = False)
gk_val_inputs.to_parquet(gk_model_path/'gk_val_inputs.parquet', index = False)
pd.DataFrame(gk_train_targets).to_parquet(gk_model_path/'gk_train_targets.parquet', index = False)
pd.DataFrame(gk_val_targets).to_parquet(gk_model_path/'gk_val_targets.parquet', index = False)

#DEF features and targets
def_train_inputs = train_inputs.loc[train_inputs['element_type']==2]
def_val_inputs = val_inputs.loc[val_inputs['element_type']==2]

def_train_inputs = def_train_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goals_conceded', 'expected_goals_conceded_2','target_fdr', 'target_was_home']]
def_val_inputs = def_val_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goals_conceded', 'expected_goals_conceded_2','target_fdr', 'target_was_home']]

def_train_targets = train_df.loc[train_df['element_type']==2]['target_points']
def_val_targets = val_df.loc[val_df['element_type']==2]['target_points']

def_train_inputs.to_parquet(def_model_path/'def_train_inputs.parquet', index = False)
def_val_inputs.to_parquet(def_model_path/'def_val_inputs.parquet', index = False)
pd.DataFrame(def_train_targets).to_parquet(def_model_path/'def_train_targets.parquet', index = False)
pd.DataFrame(def_val_targets).to_parquet(def_model_path/'def_val_targets.parquet', index = False)

#MID features and targets
mid_train_inputs = train_inputs.loc[train_inputs['element_type']==3]
mid_val_inputs = val_inputs.loc[val_inputs['element_type']==3]

mid_train_inputs = mid_train_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goal_involvements', 'expected_goal_involvements_2',
     'target_fdr', 'target_was_home']]
mid_val_inputs = mid_val_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goal_involvements', 'expected_goal_involvements_2',
     'target_fdr', 'target_was_home']]

mid_train_targets = train_df.loc[train_df['element_type']==3]['target_points']
mid_val_targets = val_df.loc[val_df['element_type']==3]['target_points']

mid_train_inputs.to_parquet(mid_model_path/'mid_train_inputs.parquet', index = False)
mid_val_inputs.to_parquet(mid_model_path/'mid_val_inputs.parquet', index = False)
pd.DataFrame(mid_train_targets).to_parquet(mid_model_path/'mid_train_targets.parquet', index = False)
pd.DataFrame(mid_val_targets).to_parquet(mid_model_path/'mid_val_targets.parquet', index = False)

#FWD features and targets
fwd_train_inputs = train_inputs.loc[train_inputs['element_type']==4]
fwd_val_inputs = val_inputs.loc[val_inputs['element_type']==4]

fwd_train_inputs = fwd_train_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goal_involvements', 'expected_goal_involvements_2',
     'target_fdr', 'target_was_home']]
fwd_val_inputs = fwd_val_inputs[['total_points', 'total_points_2', 'minutes', 'minutes_2', 'expected_goal_involvements', 'expected_goal_involvements_2',
     'target_fdr', 'target_was_home']]

fwd_train_targets = train_df.loc[train_df['element_type']==4]['target_points']
fwd_val_targets = val_df.loc[val_df['element_type']==4]['target_points']

fwd_train_inputs.to_parquet(fwd_model_path/'fwd_train_inputs.parquet', index = False)
fwd_val_inputs.to_parquet(fwd_model_path/'fwd_val_inputs.parquet', index = False)
pd.DataFrame(fwd_train_targets).to_parquet(fwd_model_path/'fwd_train_targets.parquet', index = False)
pd.DataFrame(fwd_val_targets).to_parquet(fwd_model_path/'fwd_val_targets.parquet', index = False)