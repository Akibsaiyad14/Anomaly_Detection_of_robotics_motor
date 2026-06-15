import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')  # Use the Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
import time
from concurrent.futures import ProcessPoolExecutor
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

# Custom scoring function for permutation importance
def anomaly_score(model, X, y):
    predictions = model.predict(X)
    return np.sum(predictions == y)

# Function to process each motor's data
def process_motor_data(motor, df_filtered, features):
    print(features)
    try:
        logging.debug(f"Processing motor: {motor}")
        # Filter data for the current motor type
        df_motor = df_filtered[df_filtered['motor_number'] == motor].copy()
        logging.debug(f"Data filtered for motor: {motor}, rows: {len(df_motor)}")
        print(df_motor)
        if df_motor.empty:
            logging.warning(f"No data available for motor: {motor}")
            return

        logging.debug(f"Motor {motor} data shape after filtering: {df_motor.shape}")

        # Basic Transformations
        scaler = MinMaxScaler()
        df_motor[['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature']] = scaler.fit_transform(

        logging.debug(f"Motor {motor} data shape after scaling: {df_motor.shape}")

        # Time-Based Features
        df_motor['hour'] = df_motor['datetime'].dt.hour
        df_motor['day_of_week'] = df_motor['datetime'].dt.dayofweek
        df_motor['day_of_month'] = df_motor['datetime'].dt.day
        df_motor['Torque_Feedback_lag1'] = df_motor['Torque_Feedback'].shift(1)
        df_motor['Torque_Feedback_lag2'] = df_motor['Torque_Feedback'].shift(2)
        logging.debug(f"Motor {motor} data shape after adding time-based features: {df_motor.shape}")

        # Interaction Features
        df_motor['torque_ratio'] = df_motor['Torque_Feedback'] / (df_motor['Torque_Feedforward'] + 1e-5)
        df_motor['current_diff'] = df_motor['Drive_Current_A'] - df_motor['Drive_Current_B']

        # Statistical Features
        df_motor['Torque_Feedback_rolling_mean'] = df_motor['Torque_Feedback'].rolling(window=3).mean()
        df_motor['Torque_Feedback_rolling_std'] = df_motor['Torque_Feedback'].rolling(window=3).std()
        logging.debug(f"Motor {motor} data shape after adding interaction and statistical features: {df_motor.shape}")

        # Domain-Specific Features
        df_motor['current_ratio'] = df_motor['Drive_Current_A'] / (df_motor['Drive_Current_B'] + 1e-5)
        df_motor['temperature_diff'] = df_motor['IGBT_Temperature'].diff()

        # Drop NaNs created by lag and rolling window features
        df_motor.dropna(inplace=True)
        logging.debug(f"Motor {motor} data shape after dropping NaNs: {df_motor.shape}")

        # Calculate thresholds for each motor and speed combination
        grouped = df_motor.groupby(['motor_number', 'motor_speed'])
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

        logging.debug(f"Thresholds calculated for motor: {motor}")

        # Define features
        X = df_motor[features]
        logging.debug(f"Motor {motor} feature matrix shape: {X.shape}")

        # Apply Isolation Forest
        # iso_forest = IsolationForest(contamination=0.05, n_jobs=-1, random_state=42)
        # df_motor['iso_forest_score'] = iso_forest.fit_predict(X)
        # anomalies_iso_forest = df_motor[df_motor['iso_forest_score'] == -1]

        # Apply One-Class SVM
        one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
        df_motor['one_class_svm_score'] = one_class_svm.fit_predict(X)
        anomalies_one_class_svm = df_motor[df_motor['one_class_svm_score'] == -1]

        logging.debug(f"Anomalies identified for motor: {motor}")

        # Map anomaly types
        # anomalies_iso_forest['anomaly_type'] = anomalies_iso_forest.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict, features=features)
        anomalies_one_class_svm['anomaly_type'] = anomalies_one_class_svm.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict, features=features)

        logging.debug(f"Anomalies mapped for motor: {motor}")

        # Add datetime column to anomalies DataFrame
        # anomalies_iso_forest = anomalies_iso_forest[['datetime', 'anomaly_type'] + features]
        anomalies_one_class_svm = anomalies_one_class_svm[['datetime', 'anomaly_type'] + features]

        # Save the anomalies to separate files in SVM and Isolation Forest folders
        svm_output_dir = 'D:/Anomaly_data/anomalies_svm'
        # iso_forest_output_dir = 'D:/Anomaly_data/anomalies_isolation_forest'

        if not os.path.exists(svm_output_dir):
            os.makedirs(svm_output_dir)
        # if not os.path.exists(iso_forest_output_dir):
        #     os.makedirs(iso_forest_output_dir)

        # anomalies_iso_forest.to_csv(os.path.join(iso_forest_output_dir, f'anomalies_iso_forest_{motor}.csv'), index=False)
        anomalies_one_class_svm.to_csv(os.path.join(svm_output_dir, f'anomalies_one_class_svm_{motor}.csv'), index=False)

        logging.info(f"Anomalies saved for motor: {motor}")

        # Plot and save anomalies for each parameter
        output_dir = 'D:/Anomaly_data/anomaly_plots'
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for parameter in features:
            # plot_anomalies(anomalies_iso_forest, parameter, os.path.join(output_dir, f'{parameter}_anomalies_iso_forest_{motor}.png'))
            plot_anomalies(anomalies_one_class_svm, parameter, os.path.join(output_dir, f'{parameter}_anomalies_svm_{motor}.png'))

        logging.info(f"Anomaly plots saved for motor: {motor}")

        # Plot and save scatter plot for torque feedback anomalies
        # plt.figure(figsize=(10, 6))
        # plt.scatter(df_motor['datetime'], df_motor['Torque_Feedback'], c=df_motor['iso_forest_score'], cmap='coolwarm', marker='.')
        # plt.title(f'Torque Feedback Anomalies (Isolation Forest) for Motor {motor}')
        # plt.xlabel('Datetime')
        # plt.ylabel('Torque Feedback')
        # plt.savefig(os.path.join(iso_forest_output_dir, f'torque_feedback_anomalies_iso_forest_{motor}.png'))
        # plt.close()

        # plt.figure(figsize=(10, 6))
        # plt.scatter(df_motor['datetime'], df_motor['Torque_Feedback'], label='Normal')
        # plt.scatter(anomalies_iso_forest['datetime'], anomalies_iso_forest['Torque_Feedback'], color='r', label='Anomaly (Isolation Forest)')
        # plt.title(f'Torque Feedback Anomalies for Motor {motor}')
        # plt.xlabel('Datetime')
        # plt.ylabel('Torque Feedback')
        # plt.legend()
        # plt.tight_layout()
        # plt.savefig(os.path.join(iso_forest_output_dir, f'torque_feedback_anomalies_iso_forest_{motor}.png'))
        # plt.close()

        plt.figure(figsize=(10, 6))
        plt.scatter(df_motor['datetime'], df_motor['Torque_Feedback'], label='Normal')
        plt.scatter(anomalies_one_class_svm['datetime'], anomalies_one_class_svm['Torque_Feedback'], color='r', label='Anomaly (One-Class SVM)')
        plt.title(f'Torque Feedback Anomalies for Motor {motor}')
        plt.xlabel('Datetime')
        plt.ylabel('Torque Feedback')
        plt.legend()
        plt.tight_layout() 
        plt.savefig(os.path.join(svm_output_dir, f'torque_feedback_anomalies_one_class_svm_{motor}.png'))
        plt.close()

        # plt.figure(figsize=(10, 6))
        # plt.scatter(df_motor['datetime'], df_motor['Torque_Feedback'], c=df_motor['one_class_svm_score'], cmap='coolwarm', marker='.')
        # plt.title(f'Torque Feedback Anomalies (One-Class SVM) for Motor {motor}')
        # plt.xlabel('Datetime')
        # plt.ylabel('Torque Feedback')
        # plt.savefig(os.path.join(svm_output_dir, f'torque_feedback_anomalies_svm_{motor}.png'))
        # plt.close()

        # logging.info(f"Torque feedback anomalies plotted for motor: {motor}")

        # # Calculate and save permutation feature importances for Isolation Forest
        # perm_importance_iso = permutation_importance(iso_forest, X, df_motor['iso_forest_score'], n_repeats=10, random_state=42, scoring=anomaly_score)
        # sorted_idx_iso = perm_importance_iso.importances_mean.argsort()
        # plt.figure(figsize=(12, 8))
        # plt.boxplot(perm_importance_iso.importances[sorted_idx_iso].T, vert=False, labels=np.array(features)[sorted_idx_iso])
        # plt.title(f'Permutation Feature Importances for Motor {motor} (Isolation Forest)')
        # plt.savefig(os.path.join(iso_forest_output_dir, f'permutation_feature_importance_{motor}.png'))
        # plt.close()

        # Calculate and save permutation feature importances for One-Class SVM
        perm_importance_svm = permutation_importance(one_class_svm, X, df_motor['one_class_svm_score'], n_repeats=10, random_state=42, scoring=anomaly_score)
        sorted_idx_svm = perm_importance_svm.importances_mean.argsort()
        plt.figure(figsize=(12, 8))
        plt.boxplot(perm_importance_svm.importances[sorted_idx_svm].T, vert=False, labels=np.array(features)[sorted_idx_svm])
        plt.title(f'Permutation Feature Importances for Motor {motor} (One-Class SVM)')
        plt.savefig(os.path.join(svm_output_dir, f'permutation_feature_importance_{motor}.png'))
        plt.close()

        logging.info(f"Completed processing for motor: {motor}")

    except Exception as e:
        logging.error(f"Error processing motor: {motor}, Error: {str(e)}")

if __name__ == '__main__':
    # Load the data
    file_path = 'D:/Anomaly_data/sample_data.csv'
    df = pd.read_csv(file_path)

    # Convert the 'datetime' column to datetime type
    df['datetime'] = pd.to_datetime(df['datetime'])

    # Define the date range and filter the data
    start_date = '2023-03-19 07:00:00'
    end_date = '2024-03-22 07:05:00'
    df_filtered = df[(df['datetime'] >= start_date) & (df['datetime'] <= end_date)].copy()

    # Define features
    features = ['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature', 
                'torque_ratio', 'current_diff', 'Torque_Feedback_lag1', 'Torque_Feedback_lag2', 'Torque_Feedback_rolling_mean', 'Torque_Feedback_rolling_std', 
                'current_ratio', 'temperature_diff', 'hour', 'day_of_week', 'day_of_month']

    startTime = time.time()

    # Process each motor's data in parallel
    motors = ['M1', 'M2', 'M3', 'M4']
    with ProcessPoolExecutor() as executor:
        executor.map(process_motor_data, motors, [df_filtered]*len(motors), [features]*len(motors))

    endTime = time.time()
    final = endTime - startTime
    logging.info('Final time of run: %s', final)
    logging.info("Anomalies for each motor have been saved to separate SVM and Isolation Forest folders.")
    logging.info("Permutation feature importances have been saved for each motor.")
