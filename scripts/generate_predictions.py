"""Run the trained model over the processed dataset to produce a
predictions.csv for the dashboard. Predictions here are the model's
actual output (plus its real confidence), not a copy of the ground
truth label -- so the dashboard reflects genuine model behavior,
including its mistakes.
"""
import pickle
import pandas as pd
import yaml
from datetime import datetime, timedelta

with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

df = pd.read_csv(config['paths']['processed_data'])

with open(config['paths']['model_output'], 'rb') as f:
    model = pickle.load(f)

features = config['ml_model']['features']
X = df[features]

predicted_labels = model.predict(X)
predicted_proba = model.predict_proba(X)
confidence = predicted_proba.max(axis=1)

label_to_state = {0: 'normal', 1: 'degraded', 2: 'failure'}

# Generate timestamps
start_date = datetime.now() - timedelta(days=30)
timestamps = [start_date + timedelta(hours=i) for i in range(len(df))]

predictions_df = pd.DataFrame({
    'timestamp': timestamps,
    'vibration': df['vibration'],
    'temperature': df['temperature'],
    'current': df['current'],
    'pressure': df['pressure'],
    'actual_state': df['state'],
    'predicted_state': [label_to_state[label] for label in predicted_labels],
    'confidence': confidence,
})

predictions_df.to_csv('data/processed/predictions.csv', index=False)

n_correct = (predictions_df['actual_state'] == predictions_df['predicted_state']).sum()
print(f'Generated {len(predictions_df)} predictions')
print(f'Model agreed with the labeled state on {n_correct}/{len(predictions_df)} rows '
      f'({n_correct / len(predictions_df):.1%})')
print(predictions_df.head())
