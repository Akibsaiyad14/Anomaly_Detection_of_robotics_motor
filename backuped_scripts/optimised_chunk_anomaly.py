import os
import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

# Set up logging
logging.basicConfig(filename='processing_log.txt', level=logging.DEBUG, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Function to plot anomalies over time
def plot_anomalies(anomalies, parameter, save_path):
    plt.figure(figsize=(14, 7))
    sns.lineplot(data=anomalies, x='datetime', y=parameter, hue='anomaly_type')
    plt.title(f'{parameter} Anomalies')
    plt.xlabel('Datetime')
    plt.ylabel(parameter)
    plt.legend(title='Anomaly Type')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Function to map anomaly types based on calculated thresholds
def map_anomaly_enhanced(row, thresholds_dict, features):
    motor_speed = (row['motor_number'], row['motor_speed'])
    if motor_speed in thresholds_dict:
        thresholds = thresholds_dict[motor_speed]
        for feature in features:
            if row[feature] > thresholds[feature]['Z_Score_Upper']:
                return f'High {feature}'
            elif row[feature] < thresholds[feature]['Z_Score_Lower']:
                return f'Low {feature}'
    return 'Unknown'

# Function to process data for each motor
def process_motor_data(motor, df_motor_chunk, features):
    try:
        logging.debug(f"Processing motor: {motor}")

        if df_motor_chunk.empty:
            logging.warning(f"No data found for motor: {motor}")
            return

        # Basic Transformations
        scaler = MinMaxScaler()
        scaled_columns = ['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature']
        df_motor_chunk[scaled_columns] = scaler.fit_transform(df_motor_chunk[scaled_columns])

        # Time-Based Features
        df_motor_chunk['hour'] = df_motor_chunk['datetime'].dt.hour
        df_motor_chunk['day_of_week'] = df_motor_chunk['datetime'].dt.dayofweek
        df_motor_chunk['day_of_month'] = df_motor_chunk['datetime'].dt.day
        df_motor_chunk['Torque_Feedback_lag1'] = df_motor_chunk['Torque_Feedback'].shift(1)
        df_motor_chunk['Torque_Feedback_lag2'] = df_motor_chunk['Torque_Feedback'].shift(2)

        # Interaction Features
        df_motor_chunk['torque_ratio'] = df_motor_chunk['Torque_Feedback'] / (df_motor_chunk['Torque_Feedforward'] + 1e-5)
        df_motor_chunk['current_diff'] = df_motor_chunk['Drive_Current_A'] - df_motor_chunk['Drive_Current_B']

        # Statistical Features
        df_motor_chunk['Torque_Feedback_rolling_mean'] = df_motor_chunk['Torque_Feedback'].rolling(window=3).mean()
        df_motor_chunk['Torque_Feedback_rolling_std'] = df_motor_chunk['Torque_Feedback'].rolling(window=3).std()

        # Domain-Specific Features
        df_motor_chunk['current_ratio'] = df_motor_chunk['Drive_Current_A'] / (df_motor_chunk['Drive_Current_B'] + 1e-5)
        df_motor_chunk['temperature_diff'] = df_motor_chunk['IGBT_Temperature'].diff()

        # Drop NaNs created by lag and rolling window features
        df_motor_chunk.dropna(inplace=True)

        if df_motor_chunk.empty:
            logging.warning(f"No data left for motor: {motor} after preprocessing")
            return

        # Calculate thresholds for each motor and speed combination
        grouped = df_motor_chunk.groupby(['motor_number', 'motor_speed'])
        thresholds_list = []

        for (motor_num, speed), group in grouped:
            percentile_95 = group[features].quantile(0.95)
            percentile_5 = group[features].quantile(0.05)
            mean_values = group[features].mean()
            std_dev_values = group[features].std()
            z_score_upper = mean_values + 2 * std_dev_values
            z_score_lower = mean_values - 2 * std_dev_values

            thresholds_df = pd.DataFrame({
                'Motor_Number': motor_num,
                'Motor_Speed': speed,
                'Feature': features,
                'Percentile_95': percentile_95.values,
                'Percentile_5': percentile_5.values,
                'Z_Score_Upper': z_score_upper.values,
                'Z_Score_Lower': z_score_lower.values
            })

            thresholds_list.append(thresholds_df)

        all_thresholds_df = pd.concat(thresholds_list, ignore_index=True)
        thresholds_dict = {}
        for motor_speed, group in all_thresholds_df.groupby(['Motor_Number', 'Motor_Speed']):
            thresholds_dict[motor_speed] = {
                row['Feature']: {
                    'Percentile_95': row['Percentile_95'],
                    'Percentile_5': row['Percentile_5'],
                    'Z_Score_Upper': row['Z_Score_Upper'],
                    'Z_Score_Lower': row['Z_Score_Lower']
                }
                for _, row in group.iterrows()
            }

        # Define features
        X = df_motor_chunk[features]

        # Apply One-Class SVM
        one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
        df_motor_chunk['one_class_svm_score'] = one_class_svm.fit_predict(X)
        anomalies_one_class_svm = df_motor_chunk[df_motor_chunk['one_class_svm_score'] == -1]

        # Map anomaly types
        anomalies_one_class_svm['anomaly_type'] = anomalies_one_class_svm.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict, features=features)

        # Save anomalies to CSV
        svm_output_dir = 'D:/Anomaly_data/anomalies_svm'
        if not os.path.exists(svm_output_dir):
            os.makedirs(svm_output_dir)
        anomalies_one_class_svm.to_csv(os.path.join(svm_output_dir, f'anomalies_one_class_svm_{motor}.csv'), index=False)

        # Plot anomalies for each parameter
        output_dir = 'D:/Anomaly_data/anomaly_plots'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        for parameter in features:
            plot_anomalies(anomalies_one_class_svm, parameter, os.path.join(output_dir, f'{parameter}_anomalies_svm_{motor}.png'))

        logging.info(f"Completed processing for motor: {motor}")

    except Exception as e:
        logging.error(f"Error processing motor: {motor}, Error: {str(e)}")


if __name__ == '__main__':
    # Load the data
    file_path = 'D:/Anomaly_data/merged_data.csv'
    chunk_size = 10000  # Adjust chunk size based on memory availability and processing speed
    start_date = '2023-03-19 07:00:00'
    end_date = '2024-03-22 07:05:00'

    # Calculate total rows in the CSV file
    total_rows = sum(1 for line in open(file_path, 'r'))

    # Iterate over chunks
    chunk_number = 0
    for df_chunk in pd.read_csv(file_path, chunksize=chunk_size, parse_dates=['datetime']):
        chunk_number += 1
        print(f"Processing chunk {chunk_number}/{total_rows // chunk_size + 1}")

        # Filter the chunk based on date range
        df_filtered = df_chunk[(df_chunk['datetime'] >= start_date) & (df_chunk['datetime'] <= end_date)].copy()

        # Define features
        features = ['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature', 
                    'torque_ratio', 'current_diff', 'Torque_Feedback_lag1', 'Torque_Feedback_lag2', 'Torque_Feedback_rolling_mean', 'Torque_Feedback_rolling_std', 
                    'current_ratio', 'temperature_diff', 'hour', 'day_of_week', 'day_of_month']

        # Define motors
        motors = ['M1', 'M2', 'M3', 'M4']

        # Process each motor's data in parallel
        with ProcessPoolExecutor() as executor:
            executor.map(process_motor_data, motors, [df_filtered[df_filtered['motor_number'] == motor].copy() for motor in motors], [features]*len(motors))

    print("Processing completed.")

