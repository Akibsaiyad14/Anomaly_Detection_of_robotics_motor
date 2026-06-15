import os
import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')  # Use the Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
import seaborn as sns
import time
from concurrent.futures import ProcessPoolExecutor
import logging
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base

# Database connection details
db_host = 'localhost'
db_user = 'akib'
db_password = 'saiyad'
db_name = 'abb_rodi_factory'

# Set up logging
logging.basicConfig(filename='processing_log.txt', level=logging.DEBUG, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# SQLAlchemy setup
Base = declarative_base()

# Define ORM models for SQLAlchemy
class Motor(Base):
    __tablename__ = 'Motor_Dimension'

    motor_id = Column(Integer, primary_key=True)
    motor_name = Column(String(50), nullable=False)

class ParametersThreshold(Base):
    __tablename__ = 'Parameters_Threshold'

    threshold_id = Column(Integer, primary_key=True)
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    motor_speed = Column(String(50))
    attribute_name = Column(String(50))
    percentile_95 = Column(Float)
    z_score_upper = Column(Float)
    z_score_lower = Column(Float)

# Function to fetch motor_id from Motor_Dimension table
def get_motor_id(motor_name, session):
    motor = session.query(Motor).filter_by(motor_name=motor_name).first()
    if motor:
        return motor.motor_id
    else:
        # Insert the motor if it does not exist
        new_motor = Motor(motor_name=motor_name)
        session.add(new_motor)
        session.commit()
        return new_motor.motor_id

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

# Function to insert threshold data into the database
def insert_thresholds_to_db(thresholds_df, motor_id, motor_speed, session):
    try:
        for _, row in thresholds_df.iterrows():
            threshold_entry = ParametersThreshold(
                motor_id=motor_id,
                motor_speed=motor_speed,
                attribute_name=row['Feature'],
                percentile_95=row['Percentile_95'],
                z_score_upper=row['Z_Score_Upper'],
                z_score_lower=row['Z_Score_Lower']
            )
            session.add(threshold_entry)
        session.commit()
    except Exception as e:
        logging.error(f"Error inserting thresholds for motor {motor_id}: {e}")
        session.rollback()

# Function to insert threshold data into the database
# def insert_thresholds_to_db(thresholds_df, motor_id, motor_speed, session):
#     try:
#         for _, row in thresholds_df.iterrows():
#             # Check if the threshold already exists
#             existing_threshold = session.query(ParametersThreshold).filter(
#                 ParametersThreshold.motor_id == motor_id,
#                 ParametersThreshold.motor_speed == motor_speed,
#                 ParametersThreshold.attribute_name == row['Feature']
#             ).first()

#             if not existing_threshold:
#                 threshold_entry = ParametersThreshold(
#                     motor_id=motor_id,
#                     motor_speed=motor_speed,
#                     attribute_name=row['Feature'],
#                     percentile_95=row['Percentile_95'],
#                     z_score_upper=row['Z_Score_Upper'],
#                     z_score_lower=row['Z_Score_Lower']
#                 )
#                 session.add(threshold_entry)
        
#         session.commit()
#     except Exception as e:
#         logging.error(f"Error inserting thresholds for motor {motor_id}: {e}")
#         session.rollback()




# Function to process each motor's data
def process_motor_data(motor, df_filtered, features):
    engine = create_engine(f"mysql+mysqlconnector://{db_user}:{db_password}@{db_host}:3306/{db_name}")
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        logging.debug(f"Processing motor: {motor}")
        # Fetch motor ID from the database
        motor_id = get_motor_id(motor, session)
        logging.debug(f"Motor ID for {motor}: {motor_id}")

        # Filter data for the current motor type
        df_motor = df_filtered[df_filtered['motor_number'] == motor].copy()
        logging.debug(f"Data filtered for motor: {motor}, rows: {len(df_motor)}")

        if df_motor.empty:
            logging.warning(f"No data available for motor: {motor}")
            return

        logging.debug(f"Motor {motor} data shape after filtering: {df_motor.shape}")

        # Basic Transformations
        scaler = MinMaxScaler()
        df_motor[features] = scaler.fit_transform(df_motor[features])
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
            mean_values = group[features].mean()
            std_dev_values = group[features].std()
            z_score_upper = mean_values + 2 * std_dev_values
            z_score_lower = mean_values - 2 * std_dev_values

            thresholds_df = pd.DataFrame({
                'Motor_Number': motor_num,
                'Motor_Speed': speed,
                'Feature': features,
                'Percentile_95': percentile_95.values,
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
                    'Z_Score_Upper': row['Z_Score_Upper'],
                    'Z_Score_Lower': row['Z_Score_Lower']
                }
                for _, row in group.iterrows()
            }

        logging.debug(f"Thresholds calculated for motor: {motor}")

        # Define features
        X = df_motor[features]
        logging.debug(f"Motor {motor} feature matrix shape: {X.shape}")

        # Apply One-Class SVM
        one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
        df_motor['one_class_svm_score'] = one_class_svm.fit_predict(X)
        anomalies_one_class_svm = df_motor[df_motor['one_class_svm_score'] == -1]

        logging.debug(f"Anomalies identified for motor: {motor}")

        # Map anomaly types
        anomalies_one_class_svm['anomaly_type'] = anomalies_one_class_svm.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict, features=features)

        logging.debug(f"Anomalies mapped for motor: {motor}")

        # Add datetime column to anomalies DataFrame
        anomalies_one_class_svm = anomalies_one_class_svm[['datetime', 'anomaly_type'] + features]

        # Save the anomalies to separate files in SVM folder
        svm_output_dir = 'D:/Anomaly_data/anomalies_svm'
        if not os.path.exists(svm_output_dir):
            os.makedirs(svm_output_dir)

        anomalies_one_class_svm.to_csv(os.path.join(svm_output_dir, f'anomalies_one_class_svm_{motor}.csv'), index=False)

        logging.info(f"Anomalies saved for motor: {motor}")

        # Insert thresholds into the database
        for _, row in all_thresholds_df.iterrows():
            insert_thresholds_to_db(all_thresholds_df, motor_id=motor_id, motor_speed=row['Motor_Speed'], session=session)

        logging.info(f"Thresholds inserted for motor: {motor}")

    except Exception as e:
        logging.error(f"Error processing motor {motor}: {e}")

    finally:
        session.close()

# Main processing function
def main():
    start_time = time.time()

    try:
        # Load your data
        df = pd.read_csv('D:/Anomaly_data/sample_data.csv', parse_dates=['datetime'])
        
        # Define features
        features = [
            'Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward',
            'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature'
        ]

        # Process each motor type concurrently
        motors = df['motor_number'].unique()
        
        with ProcessPoolExecutor() as executor:
            futures = [executor.submit(process_motor_data, motor, df, features) for motor in motors]
            for future in futures:
                future.result()

    except Exception as e:
        logging.error(f"Error in main process: {e}")

    finally:
        logging.info(f"Total processing time: {time.time() - start_time} seconds")

if __name__ == '__main__':
    main()
