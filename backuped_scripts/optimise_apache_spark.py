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
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, TIMESTAMP, text
from sqlalchemy.orm import sessionmaker, scoped_session
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.exc import IntegrityError, OperationalError

# Database connection details
# db_config = {
#     'dbname': 'abb_rodi_factory',
#     'user': 'root',
#     'password': '',
#     'host': 'localhost',
#     'port': '3306'
# }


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

engine = create_engine(f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['dbname']}", pool_size=20, max_overflow=0)
Session = scoped_session(sessionmaker(bind=engine))

class ModelResults(Base):
    __tablename__ = 'Model_Results'

    result_id = Column(Integer, primary_key=True)
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    accuracy = Column(Float)
    classification_report = Column(String(255))  # You might want to adjust the length or use TEXT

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

# Function to insert position vs speed data
def insert_position_vs_speed_data(df_motor, motor_id, session):
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(df_motor, session)

        # Select relevant columns for Fact_PositionvsSpeed table
        position_speed_columns = ['datetime', 'Position', 'Speed']
        position_speed_data = df_motor[position_speed_columns].copy()
        position_speed_data.loc[:, 'motor_id'] = motor_id

        # Insert data into Fact_PositionvsSpeed table
        position_speed_data.to_sql('Fact_PositionvsSpeed', engine, if_exists='append', index=False, chunksize=1000)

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

# Function to insert position vs current data
def insert_position_vs_current_data(df_motor, motor_id, session):
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(df_motor, session)

        # Select relevant columns for Fact_PositionvsCurrent table
        position_current_columns = ['datetime', 'Position', 'Drive_Current_A', 'Drive_Current_B']
        position_current_data = df_motor[position_current_columns].copy()
        position_current_data.loc[:, 'motor_id'] = motor_id

        # Insert data into Fact_PositionvsCurrent table
        position_current_data.to_sql('Fact_PositionvsCurrent', engine, if_exists='append', index=False, chunksize=1000)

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
def insert_anomalies_to_db(anomalies_df, session, batch_size=1000):
    try:
        # Ensure the datetime values exist in the Time_Dimension table
        populate_time_dimension(anomalies_df, session)
        
        # Insert anomalies into Fact_Anomalies table in batches
        for start in range(0, len(anomalies_df), batch_size):
            end = start + batch_size
            batch = anomalies_df.iloc[start:end]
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
        mean = group[features].mean()
        std = group[features].std()
        z_score_upper = mean + 3 * std
        z_score_lower = mean - 3 * std

        thresholds = {
            'Motor_Number': motor_num,
            'Motor_Speed': speed,
            'Percentile_95': percentile_95,
            'Z_Score_Upper': z_score_upper,
            'Z_Score_Lower': z_score_lower
        }
        thresholds_list.append(thresholds)

    return pd.DataFrame(thresholds_list)

# Function to detect anomalies using thresholds
def detect_anomalies(df, thresholds_df, features):
    anomalies = pd.DataFrame()
    for feature in features:
        condition = (df[feature] > thresholds_df['Z_Score_Upper']) | (df[feature] < thresholds_df['Z_Score_Lower'])
        feature_anomalies = df[condition]
        anomalies = pd.concat([anomalies, feature_anomalies])

    return anomalies.drop_duplicates()

# Function to process data for each motor
def process_motor_data(motor_name, df):
    session = Session()

    try:
        motor_id = get_motor_id(motor_name, session)
        df_motor = df[df['motor_number'] == motor_name]

        # Create features for thresholds
        features = ['Speed', 'Drive_Current_A', 'Drive_Current_B', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_DC_Volts', 'IGBT_Temperature']
        thresholds_df = calculate_thresholds(df_motor, features)

        # Insert thresholds into the database
        insert_thresholds_to_db(thresholds_df, motor_id, session)

        # Detect anomalies
        anomalies_df = detect_anomalies(df_motor, thresholds_df, features)

        # Insert anomalies into the database
        insert_anomalies_to_db(anomalies_df, session)

        # Insert position vs speed data
        insert_position_vs_speed_data(df_motor, motor_id, session)

        # Insert position vs current data
        insert_position_vs_current_data(df_motor, motor_id, session)

        # SVM anomaly detection model
        features = ['Speed', 'Drive_Current_A', 'Drive_Current_B']
        X = df_motor[features]
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)

        svm = OneClassSVM(nu=0.01, kernel="rbf", gamma=0.1)
        svm.fit(X_scaled)
        df_motor['one_class_svm_score'] = svm.decision_function(X_scaled)
        df_motor['anomaly'] = svm.predict(X_scaled)
        df_motor['anomaly'] = df_motor['anomaly'].apply(lambda x: 1 if x == -1 else 0)

        accuracy, classification_report = calculate_accuracy_and_classification(df_motor['anomaly'], df_motor['one_class_svm_score'])
        insert_model_results_to_db(motor_id, accuracy, classification_report, session)

        logging.info(f"Processing completed for motor: {motor_name}")

    except Exception as e:
        logging.error(f"Error processing motor {motor_name}: {e}")
    finally:
        session.close()

# Function to handle parallel processing
def parallel_processing(motor_names, df):
    with ProcessPoolExecutor() as executor:
        executor.map(process_motor_data, motor_names, [df] * len(motor_names))

# Main execution block
if __name__ == "__main__":
    start_time = time.time()
    df = pd.read_csv('D:/Anomaly_data/sample_data.csv')
    df['datetime'] = pd.to_datetime(df['datetime'])

    motor_names = df['motor_number'].unique()
    parallel_processing(motor_names, df)

    end_time = time.time()
    logging.info(f"Total processing time: {end_time - start_time} seconds")
