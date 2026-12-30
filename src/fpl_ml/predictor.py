from urllib.request import urlopen
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

pd.set_option('display.max_columns', None)

#Current player data
#Player history
#Fixture info
#base url for all endpoints
base_url = 'https://fantasy.premierleague.com/api/'
#load the data from api
response = urlopen(f'{base_url}bootstrap-static/')
data = json.loads(response.read())

players_df = pd.DataFrame(data['elements'])[['id', 'first_name', 'second_name', 'element_type', 'minutes']]
players_df = players_df.loc[players_df['minutes']>45]
players_df = players_df.drop(columns=['minutes'])
#Load detailed data (Fixtures & history)
fixture_list =[]
history_list = []
for id_num in players_df['id']:
    response = urlopen(f'{base_url}element-summary/{id_num}/')
    data = json.loads(response.read())
    if len(data['history'])>=2:
        history_list.append(data['history'][-2])
        history_list.append(data['history'][-1])
        fixture_list.append(data['fixtures'][0])
player_fixture_df = pd.DataFrame(fixture_list)
player_fixture_df = player_fixture_df[['is_home', 'difficulty']]
player_history_df = pd.DataFrame(history_list)

total_points_2_list = []
ict_2_list = []
expected_goal_involvements_2_list = []
expected_goals_conceded_2_list = []
minutes_2_list = []

for _,row in player_history_df.iterrows():
    game_2_row = (player_history_df.loc[(player_history_df['element']==row['element']) & (player_history_df['round']==(row['round']+1))])

    try:
        total_points_2_list.append(game_2_row.iloc[0]['total_points'])
        ict_2_list.append(game_2_row.iloc[0]['ict_index'])
        expected_goal_involvements_2_list.append(game_2_row.iloc[0]['expected_goal_involvements'])
        expected_goals_conceded_2_list.append(game_2_row.iloc[0]['expected_goals_conceded'])
        minutes_2_list.append(game_2_row.iloc[0]['minutes'])

    except:
        total_points_2_list.append(np.nan)
        ict_2_list.append(np.nan)
        expected_goal_involvements_2_list.append(np.nan)
        expected_goals_conceded_2_list.append(np.nan)
        minutes_2_list.append(np.nan)

player_history_df['total_points_2'] = total_points_2_list
player_history_df['ict_index_2'] = ict_2_list
player_history_df['expected_goal_involvements_2'] = expected_goal_involvements_2_list
player_history_df['expected_goals_conceded_2'] = expected_goals_conceded_2_list
player_history_df['minutes_2'] = minutes_2_list

player_history_df.dropna(subset=['total_points_2'], inplace=True, axis=0)
player_data_df = player_history_df.merge(players_df, left_on='element', right_on='id', how='inner')
player_data_df = player_data_df.merge(player_fixture_df, left_index=True, right_index = True, how='inner')
player_data_df.rename(columns = {'is_home': 'target_was_home', 'difficulty':'target_fdr'}, inplace = True)
player_data_df = player_data_df[['element', 'first_name', 'second_name', 'element_type', 'total_points', 'total_points_2', 'minutes', 'minutes_2',
                                   'ict_index', 'ict_index_2', 'expected_goal_involvements',
                                   'expected_goal_involvements_2', 'expected_goals_conceded', 'expected_goals_conceded_2',
                                   'target_was_home', 'target_fdr']]
inputs = player_data_df.drop(columns={'element', 'first_name', 'second_name'})
numeric_columns = ['total_points', 'total_points_2', 'minutes', 'minutes_2',
                                   'ict_index', 'ict_index_2', 'expected_goal_involvements',
                                   'expected_goal_involvements_2', 'expected_goals_conceded', 'expected_goals_conceded_2']
#Scale, encode
#Set up project root
project_root = Path(__file__).resolve().parents[2]
scaler_path = project_root/"scaler_encoder"
scaler = joblib.load(scaler_path/'scaler.joblib')
models_path = project_root/"models"

inputs[numeric_columns] = scaler.transform(inputs[numeric_columns])
encoder = joblib.load(scaler_path/'encoder.joblib')

home_away_codes = {True:1, False:0}
inputs['target_was_home']=inputs['target_was_home'].map(home_away_codes)

encoded_cols = list(encoder.get_feature_names_out(['element_type']))
inputs[encoded_cols]= encoder.transform(inputs[['element_type']])
inputs.drop(columns=['element_type'], inplace=True)

#Make predictions
model = joblib.load(models_path/'base_models'/'initial_model_depth4.joblib')
predictions = model.predict(inputs)
players_df['predicted_score'] = list(predictions) + [0]*(len(players_df.index)-len(predictions))
players_df.sort_values('predicted_score', inplace=True, ascending=False)
players_df = players_df.reset_index(drop=True)
print(players_df.head(20))

#Create "Dream Team"
gk_ids=((players_df['id'].loc[players_df['element_type']==1])[0:2]).to_list()
def_ids=((players_df['id'].loc[players_df['element_type']==2])[0:5]).to_list()
mid_ids=((players_df['id'].loc[players_df['element_type']==3])[0:5]).to_list()
fwd_ids=((players_df['id'].loc[players_df['element_type']==4])[0:3]).to_list()

print(gk_ids, def_ids, mid_ids, fwd_ids)
team_df=players_df.loc[players_df['id'].isin(gk_ids+def_ids+mid_ids+fwd_ids)]
team_df=team_df.sort_values('element_type', ascending=True)
print(team_df.head(15))