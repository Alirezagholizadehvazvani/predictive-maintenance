# Predictive Maintenance System

An end-to-end machine learning pipeline for predictive maintenance: synthetic sensor data generation, a Random Forest classifier, and a real-time monitoring dashboard (Flask or Streamlit).

**Note on the data:** the training data is synthetically generated (`src/data_generator.py`), not real sensor readings. This project is a demonstration of the ML/dashboard pipeline end to end, not a validated model for a real machine — see [Model Performance](#model-performance) below for what that implies about the accuracy numbers.

## Features

- **ML pipeline**: Random Forest classifier trained on vibration, temperature, current, and pressure readings
- **Real-time monitoring**: Interactive Flask dashboard with live predictions and metrics
- **Automated pipeline**: Data generation → preparation → training → prediction, driven by a single `config/config.yaml`
- **Visual analytics**: Chart.js-powered prediction visualization and performance tracking
- **Dual dashboard support**: Both Flask (web-based) and Streamlit (analytics) interfaces

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run these in order from the project root:

```bash
# 1. Generate synthetic sensor data
python src/data_generator.py

# 2. Encode categorical fields and prepare the training set
python src/prepare_data.py

# 3. Train the model and write metrics.json
python src/train_model.py

# 4. Run the model over the dataset to produce predictions for the dashboard
python scripts/generate_predictions.py

# 5. Convert predictions to the JSON format the Flask dashboard reads
python convert_predictions.py
```

### Run the Flask dashboard
```bash
python src/dashboard_flask.py
```
Then open `http://127.0.0.1:5000` in your browser.

### Run the Streamlit dashboard (alternative)
```bash
streamlit run src/dashboard.py
```

## Model Performance

- **Algorithm**: Random Forest Classifier
- **Features**: Vibration, Temperature, Current, Pressure
- **States**: Normal (0), Degraded (1), Failure (2)
- **Accuracy**: ~96% on a held-out test split of the synthetic data (exact number varies slightly by run — see `data/processed/metrics.json` after training)

The synthetic data generator draws each state (normal/degraded/failure) from overlapping distributions rather than fixed, cleanly-separated values, so this accuracy reflects a nontrivial classification problem rather than a lookup. It's still synthetic data, though — it hasn't been validated against real equipment sensor readings, and a production version of this would need real historical failure data, time-series/rolling features (not just point-in-time readings), and a temporal (not random) train/test split so the model is evaluated on data that comes *after* what it trained on.

## Project Structure

```
predictive-maintenance/
├── config/
│   └── config.yaml           # Sensor ranges, model params, paths
├── data/
│   ├── raw/                  # Generated raw sensor data (gitignored)
│   └── processed/            # Processed data, predictions, metrics (gitignored)
├── models/                   # Trained model artifact (gitignored)
├── src/
│   ├── data_generator.py     # Synthetic sensor data generation
│   ├── prepare_data.py       # Encoding / preprocessing
│   ├── train_model.py        # Model training pipeline
│   ├── dashboard_flask.py    # Flask web dashboard
│   └── dashboard.py          # Streamlit analytics dashboard
├── scripts/
│   └── generate_predictions.py # Runs the trained model to produce predictions.csv
├── templates/
│   └── dashboard.html        # Flask dashboard template
├── convert_predictions.py    # CSV to JSON converter for the Flask dashboard
└── requirements.txt
```

## Technologies

- **Backend**: Python 3.x, Flask
- **ML/Data**: scikit-learn, pandas, numpy
- **Visualization**: Chart.js, Streamlit, plotly
- **Configuration**: PyYAML

## Possible Applications

The general approach (sensor thresholds → classifier → monitoring dashboard) is a common pattern in industries like manufacturing, energy, transportation, and data centers. Applying it to a real deployment would require real historical sensor and failure data specific to the equipment in question.

## License

MIT
