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
import logging
from concurrent.futures import ProcessPoolExecutor
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, TIMESTAMP,text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.exc import IntegrityError, OperationalError

# Database connection details
db_config = {
    'dbname': 'abb_rodi_factory',
    'user': 'akib',
    'password': 'saiyad',
    'host': 'localhost',
    'port': '3306'
}

# Set up logging
logging.basicConfig(filename='processing_log.txt', level=logging.DEBUG, 
                    format='%(asctime)s - %(levelname)s - %(message)s')

# SQLAlchemy setup
Base = declarative_base()

engine = create_engine(f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['dbname']}")
Session = sessionmaker(bind=engine)

class ModelResults(Base):
    __tablename__ = 'Model_Results'

    result_id = Column(Integer, primary_key=True)
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    accuracy = Column(Float)
    classification_report = Column(String(255))  # You might want to adjust the length or use TEXT

# Function to calculate accuracy and classification report
def calculate_accuracy_and_classification(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    return accuracy, report

# Function to insert model results into the database
def insert_model_results_to_db(motor_id, accuracy, classification_report, session):
    try:
        model_result_entry = ModelResults(
            motor_id=motor_id,
            accuracy=accuracy,
            classification_report=classification_report
        )
        session.add(model_result_entry)
        session.commit()
    except Exception as e:
        logging.error(f"Error inserting model results to DB: {e}")
        session.rollback()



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

class TimeDimension(Base):
    __tablename__ = 'Time_Dimension'

    datetime = Column(TIMESTAMP, primary_key=True)
    hour = Column(Integer)
    day_of_week = Column(Integer)
    day_of_month = Column(Integer)

class FactPositionvsSpeed(Base):
    __tablename__ = 'Fact_PositionvsSpeed'

    entry_id = Column(Integer, primary_key=True)
    datetime = Column(TIMESTAMP, nullable=False, server_default=text('CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP'))
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    Position = Column(Float)
    Speed = Column(Float)


class FactPositionvsCurrent(Base):
    __tablename__ = 'Fact_PositionvsCurrent'

    entry_id = Column(Integer, primary_key=True)
    datetime = Column(TIMESTAMP, nullable=False, server_default=text('CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP'))
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    Position = Column(Float)
    Drive_Current_A = Column(Float)
    Drive_Current_B = Column(Float)


def insert_position_vs_speed_data(df_motor, motor_id, session):
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(df_motor, session)

        # Select relevant columns for Fact_PositionvsSpeed table
        position_speed_columns = ['datetime', 'Position', 'Speed']
        position_speed_data = df_motor[position_speed_columns].copy()
        position_speed_data.loc[:, 'motor_id'] = motor_id

        # Insert data into Fact_PositionvsSpeed table
        position_speed_data.to_sql('Fact_PositionvsSpeed', engine, if_exists='append', index=False)

        session.commit()
    except IntegrityError as e:
        logging.error(f"IntegrityError inserting data into Fact_PositionvsSpeed: {e}")
        session.rollback()
    except OperationalError as e:
        logging.error(f"OperationalError inserting data into Fact_PositionvsSpeed: {e}")
        session.rollback()
    except Exception as e:
        logging.error(f"Unexpected error inserting data into Fact_PositionvsSpeed: {e}")
        session.rollback()
    finally:
        session.close()


def insert_position_vs_current_data(df_motor, motor_id, session):
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(df_motor, session)

        # Select relevant columns for Fact_PositionvsCurrent table
        position_current_columns = ['datetime', 'Position', 'Drive_Current_A', 'Drive_Current_B']
        position_current_data = df_motor[position_current_columns].copy()
        position_current_data.loc[:, 'motor_id'] = motor_id

        # Insert data into Fact_PositionvsCurrent table
        position_current_data.to_sql('Fact_PositionvsCurrent', engine, if_exists='append', index=False)

        session.commit()
    except IntegrityError as e:
        logging.error(f"IntegrityError inserting data into Fact_PositionvsCurrent: {e}")
        session.rollback()
    except OperationalError as e:
        logging.error(f"OperationalError inserting data into Fact_PositionvsCurrent: {e}")
        session.rollback()
    except Exception as e:
        logging.error(f"Unexpected error inserting data into Fact_PositionvsCurrent: {e}")
        session.rollback()
    finally:
        session.close()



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

# Function to populate Time_Dimension table
def populate_time_dimension(df, session):
    unique_datetimes = df[['datetime']].drop_duplicates()
    for index, row in unique_datetimes.iterrows():
        dt = row['datetime']
        time_dim = TimeDimension(
            datetime=dt,
            hour=dt.hour,
            day_of_week=dt.dayofweek,
            day_of_month=dt.day
        )
        try:
            session.add(time_dim)
            session.commit()
        except IntegrityError:
            session.rollback()

# Function to insert thresholds into the database
def insert_thresholds_to_db(all_thresholds_df, motor_id, session):
    try:
        for _, row in all_thresholds_df.iterrows():
            threshold_entry = ParametersThreshold(
                motor_id=motor_id,
                motor_speed=row['Motor_Speed'],
                attribute_name=row['Feature'],
                percentile_95=row['Percentile_95'],
                z_score_upper=row['Z_Score_Upper'],
                z_score_lower=row['Z_Score_Lower']
            )
            session.add(threshold_entry)
        
        session.commit()
    except Exception as e:
        logging.error(f"Error inserting thresholds to DB: {e}")
        session.rollback()

# Function to insert anomalies into the database
# def insert_anomalies_to_db(anomalies_df, session):
#     print(anomalies_df)
#     try:
#         # Ensure the datetime values exist in the Time_Dimension table
#         populate_time_dimension(anomalies_df, session)
#         # print(anomalies_df)
#         # Insert anomalies into Fact_Anomalies table
#         anomalies_df.to_sql('Fact_Anomalies', engine, if_exists='append', index=False)
#     except Exception as e:
#         logging.error(f"Error inserting anomalies to DB: {e}")
#         session.rollback()
def insert_anomalies_to_db(anomalies_df, session, batch_size=10):
    print(anomalies_df)
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(anomalies_df, session)
        
        # Insert anomalies into Fact_Anomalies table in batches
        for start in range(0, len(anomalies_df), batch_size):
            end = start + batch_size
            batch = anomalies_df.iloc[start:end]
            print('batch',     batch)
            batch.to_sql('Fact_Anomalies', engine, if_exists='append', index=False)
    except Exception as e:
        logging.error(f"Error inserting anomalies to DB: {e}")
        session.rollback()



# Function to calculate thresholds
def calculate_thresholds(df_motor, features):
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

    return all_thresholds_df, thresholds_dict

# Function to process each motor's data
def process_motor_data(df_motor, motor_id, session, features):
    try:
        logging.debug(f"Processing motor: {df_motor['motor_number'].iloc[0]}")
        
        # Basic Transformations
        scaler = MinMaxScaler()
        df_motor.loc[:, features] = scaler.fit_transform(df_motor[features])
        print(df_motor)
        # Time-Based Features
        df_motor.loc[:, 'hour'] = df_motor['datetime'].dt.hour
        df_motor.loc[:, 'day_of_week'] = df_motor['datetime'].dt.dayofweek
        df_motor.loc[:, 'day_of_month'] = df_motor['datetime'].dt.day
        df_motor.loc[:, 'Torque_Feedback_lag1'] = df_motor['Torque_Feedback'].shift(1)
        df_motor.loc[:, 'Torque_Feedback_lag2'] = df_motor['Torque_Feedback'].shift(2)

        # Interaction Features
        df_motor.loc[:, 'torque_ratio'] = df_motor['Torque_Feedback'] / (df_motor['Torque_Feedforward'] + 1e-5)
        df_motor.loc[:, 'current_diff'] = df_motor['Drive_Current_A'] - df_motor['Drive_Current_B']

        # Statistical Features
        df_motor.loc[:, 'Torque_Feedback_rolling_mean'] = df_motor['Torque_Feedback'].rolling(window=3).mean()
        df_motor.loc[:, 'Torque_Feedback_rolling_std'] = df_motor['Torque_Feedback'].rolling(window=3).std()

        # Domain-Specific Features
        df_motor.loc[:, 'current_ratio'] = df_motor['Drive_Current_A'] / (df_motor['Drive_Current_B'] + 1e-5)
        df_motor.loc[:, 'temperature_diff'] = df_motor['IGBT_Temperature'].diff()

        # Drop NaNs created by lag and rolling window features
        df_motor.dropna(inplace=True)

        # Calculate thresholds for each motor and speed combination
        all_thresholds_df, thresholds_dict = calculate_thresholds(df_motor, features)
        print(all_thresholds_df)
        # print(df_motor)
        # Define features
        X = df_motor[features]

        # Apply One-Class SVM
        one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
        df_motor.loc[:, 'one_class_svm_score'] = one_class_svm.fit_predict(X)
        # data_without_anomaly = df_motor[df_motor['one_class_svm_score'] == 1]
        # print('without anomally data is here',data_without_anomaly)
        anomalies_one_class_svm = df_motor[df_motor['one_class_svm_score'] == -1]

        y_true = np.ones(len(X))  # Assuming all data is normal
        y_pred = one_class_svm.predict(X)
        accuracy, report = calculate_accuracy_and_classification(y_true, y_pred)
        
        # Store the accuracy and classification report
        insert_model_results_to_db(motor_id, accuracy, report, session)



        # Map anomaly types
        anomalies_one_class_svm.loc[:, 'anomaly_type'] = anomalies_one_class_svm.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict, features=features)
        # print(anomalies_one_class_svm)
        # Add datetime column to anomalies DataFrame
        fact_anomalies_columns = [
                'datetime', 'anomaly_type', 'Position', 'Speed',
                'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B',
                'Drive_DC_Volts', 'IGBT_Temperature', 'torque_ratio', 'current_diff',
                'Torque_Feedback_lag1', 'Torque_Feedback_lag2', 'Torque_Feedback_rolling_mean',
                'Torque_Feedback_rolling_std', 'current_ratio', 'temperature_diff',
                'hour', 'day_of_week', 'day_of_month'
            ]
        anomalies_one_class_svm = anomalies_one_class_svm[fact_anomalies_columns]
        anomalies_one_class_svm.loc[:, 'motor_id'] = motor_id
        # if 'Time' and 'motor_number' in anomalies_one_class_svm.columns:
        #     anomalies_one_class_svm.drop(columns=['Time', 'motor_number'], inplace=True)
        # Insert anomalies into Fact_Anomalies table
        
        insert_anomalies_to_db(anomalies_one_class_svm, session, batch_size=10)

        # Insert thresholds into Parameters_Threshold table
        insert_thresholds_to_db(all_thresholds_df, motor_id, session)

        logging.debug(f"Completed processing motor: {df_motor['motor_number'].iloc[0]}")
    except Exception as e:
        logging.error(f"Error processing motor {df_motor['motor_number'].iloc[0]}: {e}")

def calculate_correlation_matrix(df_motor, motor_id, features):
    correlations = df_motor[features].corr()
    print('hiiii',df_motor.columns)

    correlation_data = []
    for i, col in enumerate(correlations.columns):
        for j, index in enumerate(correlations.index):
            if i < j:  # Only store upper triangular matrix to avoid duplicate entries
                correlation_data.append({
                    'motor_id': motor_id,
                    'attribute1': col,
                    'attribute2': index,
                    'correlation_coefficient': correlations.iloc[j, i]
                })

    return pd.DataFrame(correlation_data)
def insert_correlations_to_db(correlation_df, session):
    try:
        correlation_df.to_sql('Fact_CorrelationMatrix', engine, if_exists='append', index=False)
    except Exception as e:
        logging.error(f"Error inserting correlations to DB: {e}")
        session.rollback()

def process_motor_data_parallel(motor_name, df_motor, features):
    engine = create_engine(f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['dbname']}")
    Session = sessionmaker(bind=engine)
    with Session() as session:
        motor_id = get_motor_id(motor_name, session)
        process_motor_data(df_motor, motor_id, session, features)
        correlation_df = calculate_correlation_matrix(df_motor, motor_id, features)
        insert_correlations_to_db(correlation_df, session)
        insert_position_vs_speed_data(df_motor, motor_id, session)
        insert_position_vs_current_data(df_motor, motor_id, session)



def main():
    starttime = time.time()
    df = pd.read_csv('D:/Anomaly_data/sample_data.csv', parse_dates=['datetime'])

    # Define the features to be used
    features = [
            'Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward',
            'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature'
        ]
    # with Session() as session:
    #     # Process each motor's data
    #     motor_ids = df['motor_number'].unique()
    #     for motor_id in motor_ids:
    #         df_motor = df[df['motor_number'] == motor_id].copy()
    #         motor_name = df_motor['motor_number'].iloc[0]
    #         motor_id = get_motor_id(motor_name, session)
    #         process_motor_data(df_motor, motor_id, session, features)
    #         print(df_motor)
    #         correlation_df = calculate_correlation_matrix(df_motor,motor_id ,features)
            
    #         # Insert correlations into database
    #         insert_correlations_to_db(correlation_df, session)
    #         insert_position_vs_speed_data(df_motor, motor_id, session)
    #         insert_position_vs_current_data(df_motor, motor_id, session)


    motor_names = df['motor_number'].unique()
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(process_motor_data_parallel, motor_name, df[df['motor_number'] == motor_name].copy(), features)
            for motor_name in motor_names
        ]
        for future in futures:
            future.result()  # To catch any exceptions

    logging.info(f"Processing time: {time.time() - starttime}")
    # time.sleep(5)
    # end = time.time()- starttime
    # logging.info(end)
if __name__ == '__main__':
    main()
