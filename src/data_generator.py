import pandas as pd
import numpy as np
import yaml
from pathlib import Path

def generate_sensor_data(config):
    """Generate synthetic sensor data for pump monitoring.

    Each state (normal/degraded/failure) is drawn from a distribution
    centered on a representative value, with spread wide enough that
    neighboring states overlap at their edges. This mimics real sensor
    data, where a "degraded" reading and a borderline "normal" reading
    can look similar, and gives the classifier something nontrivial to
    learn instead of three cleanly separated blobs.
    """
    np.random.seed(42)

    samples_per_state = config['data_generation']['samples_per_state']
    noise = config['data_generation']['noise_factor']

    def sensor_stats(sensor_cfg):
        low, high = sensor_cfg['normal_range']
        normal_mean = (low + high) / 2
        normal_std = (high - low) / 4  # ~95% of normal samples inside the stated range

        warn = sensor_cfg['warning_threshold']
        crit = sensor_cfg['critical_threshold']
        # Center degraded readings partway between normal and the warning
        # threshold, and failure readings partway between warning and
        # critical, rather than pinning them exactly on the threshold.
        degraded_mean = normal_mean + 0.6 * (warn - normal_mean)
        failure_mean = warn + 0.6 * (crit - warn)

        # Std scaled to the gap to the next state so classes overlap at
        # their boundaries but aren't indistinguishable.
        degraded_std = abs(warn - normal_mean) / 3
        failure_std = abs(crit - warn) / 3

        return {
            'normal': (normal_mean, normal_std),
            'degraded': (degraded_mean, degraded_std),
            'failure': (failure_mean, failure_std),
        }

    sensor_names = ['vibration', 'temperature', 'current', 'pressure']
    stats = {name: sensor_stats(config['sensors'][name]) for name in sensor_names}

    label_map = {'normal': 0, 'degraded': 1, 'failure': 2}

    data = []
    for state, label in label_map.items():
        for _ in range(samples_per_state):
            record = {}
            for name in sensor_names:
                mean, std = stats[name][state]
                # Extra multiplicative noise on top of the per-state spread,
                # and occasional sensor-level outliers, so no single reading
                # is a perfect giveaway of the class.
                value = np.random.normal(mean, std) * (1 + np.random.normal(0, noise))
                record[name] = max(value, 0)  # sensor readings shouldn't go negative
            record['state'] = state
            record['label'] = label
            data.append(record)

    df = pd.DataFrame(data)
    return df.sample(frac=1).reset_index(drop=True)  # Shuffle

def main():
    # Load configuration
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    print("Generating synthetic training data...")
    df = generate_sensor_data(config)
    
    # Save to CSV
    output_path = Path('data/raw/training_data.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"✓ Generated {len(df)} samples")
    print(f"✓ Saved to {output_path}")
    print("\nData distribution:")
    print(df['state'].value_counts())
    print("\nSample statistics:")
    print(df.describe())

if __name__ == "__main__":
    main()
