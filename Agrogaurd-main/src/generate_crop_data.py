"""
Generate realistic Crop Recommendation Dataset.
Based on the UCI/Kaggle Crop Recommendation Dataset structure.
Features: N, P, K, temperature, humidity, pH, rainfall -> crop label
"""

import numpy as np
import pandas as pd
import os

# Crop profiles: {crop: (N_mean, N_std, P_mean, P_std, K_mean, K_std,
#                         temp_mean, temp_std, hum_mean, hum_std,
#                         ph_mean, ph_std, rain_mean, rain_std)}
CROP_PROFILES = {
    'rice':        (80, 12, 48, 8, 40, 6, 23.5, 2.5, 82, 5, 6.5, 0.5, 230, 40),
    'maize':       (78, 10, 50, 10, 20, 4, 22.0, 3.0, 65, 8, 6.2, 0.4, 85, 20),
    'chickpea':    (40, 8, 68, 10, 80, 8, 18.5, 3.0, 17, 4, 7.0, 0.3, 75, 15),
    'kidneybeans': (20, 5, 68, 8, 20, 4, 20.0, 2.5, 22, 5, 5.8, 0.4, 105, 20),
    'pigeonpeas':  (20, 5, 68, 8, 20, 5, 27.5, 3.0, 50, 8, 6.0, 0.5, 145, 25),
    'mothbeans':   (20, 5, 48, 8, 20, 4, 28.0, 3.5, 48, 6, 6.8, 0.4, 50, 12),
    'mungbean':    (20, 5, 48, 8, 20, 4, 28.5, 2.5, 85, 4, 6.5, 0.3, 50, 12),
    'blackgram':   (40, 8, 68, 8, 20, 4, 30.0, 2.5, 65, 5, 7.0, 0.3, 68, 15),
    'lentil':      (20, 5, 68, 8, 20, 4, 24.0, 3.0, 65, 6, 7.0, 0.4, 48, 12),
    'pomegranate': (20, 5, 10, 3, 40, 6, 21.5, 3.0, 90, 3, 6.5, 0.4, 110, 20),
    'banana':      (100, 10, 82, 8, 50, 6, 27.0, 2.0, 80, 4, 6.0, 0.3, 105, 18),
    'mango':       (20, 5, 28, 6, 30, 5, 31.5, 2.5, 50, 6, 5.8, 0.4, 95, 20),
    'grapes':      (20, 5, 130, 12, 200, 15, 24.0, 3.5, 82, 4, 6.0, 0.5, 70, 15),
    'watermelon':  (100, 10, 18, 5, 50, 6, 25.5, 2.5, 85, 4, 6.5, 0.3, 50, 12),
    'muskmelon':   (100, 10, 18, 5, 50, 6, 28.5, 2.0, 92, 3, 6.4, 0.3, 25, 8),
    'apple':       (20, 5, 130, 12, 200, 15, 23.0, 3.0, 92, 3, 6.0, 0.5, 115, 20),
    'orange':      (20, 5, 10, 3, 10, 3, 23.0, 3.5, 92, 3, 7.0, 0.4, 110, 20),
    'papaya':      (50, 8, 60, 8, 50, 6, 33.5, 2.0, 92, 3, 6.8, 0.3, 145, 25),
    'coconut':     (20, 5, 10, 3, 30, 5, 27.0, 2.0, 95, 2, 6.0, 0.4, 175, 30),
    'cotton':      (120, 12, 48, 8, 20, 4, 24.0, 3.0, 80, 5, 7.0, 0.3, 80, 18),
    'jute':        (80, 10, 42, 8, 40, 6, 25.0, 2.5, 80, 4, 6.8, 0.4, 175, 25),
    'coffee':      (100, 12, 22, 5, 30, 5, 25.5, 2.0, 58, 6, 6.5, 0.4, 160, 25),
}

def generate_crop_dataset(samples_per_crop=100, seed=42):
    """Generate a realistic crop recommendation dataset."""
    np.random.seed(seed)

    data = []
    for crop, profile in CROP_PROFILES.items():
        (n_m, n_s, p_m, p_s, k_m, k_s,
         t_m, t_s, h_m, h_s, ph_m, ph_s, r_m, r_s) = profile

        for _ in range(samples_per_crop):
            row = {
                'N': max(0, np.random.normal(n_m, n_s)),
                'P': max(0, np.random.normal(p_m, p_s)),
                'K': max(0, np.random.normal(k_m, k_s)),
                'temperature': np.random.normal(t_m, t_s),
                'humidity': np.clip(np.random.normal(h_m, h_s), 5, 100),
                'ph': np.clip(np.random.normal(ph_m, ph_s), 3.5, 9.5),
                'rainfall': max(10, np.random.normal(r_m, r_s)),
                'label': crop
            }
            data.append(row)

    df = pd.DataFrame(data)
    # Round values for realism
    df['N'] = df['N'].round(0).astype(int)
    df['P'] = df['P'].round(0).astype(int)
    df['K'] = df['K'].round(0).astype(int)
    df['temperature'] = df['temperature'].round(2)
    df['humidity'] = df['humidity'].round(2)
    df['ph'] = df['ph'].round(2)
    df['rainfall'] = df['rainfall'].round(2)

    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_crop_dataset()
    output_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'crop_recommendation.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset generated: {df.shape[0]} samples, {df['label'].nunique()} crops")
    print(f"Saved to {output_path}")
    print(df.head())
    print(df['label'].value_counts())
