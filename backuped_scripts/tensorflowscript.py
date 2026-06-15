import os
import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')  # Use the Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
import seaborn as sns
import time
import logging
from concurrent.futures import ProcessPoolExecutor
from sqlalchemy import create_engine, Column, Integer, String, Float, ForeignKey, TIMESTAMP, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy import QueuePool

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

engine = create_engine(f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['dbname']}", poolclass=QueuePool, pool_size=10, max_overflow=20)

def create_new_session():
    Session = sessionmaker(bind=engine)
    return Session()

class ModelResults(Base):
    __tablename__ = 'Model_Results'

    result_id = Column(Integer, primary_key=True)
    motor_id = Column(Integer, ForeignKey('Motor_Dimension.motor_id'))
    accuracy = Column(Float)
    classification_report = Column(String(255))  # You might want to adjust the length or use TEXT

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

def calculate_accuracy_and_classification(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    return accuracy, report

def insert_model_results_to_db(motor_id, accuracy, classification_report):
    session = create_new_session()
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
    finally:
        session.close()

def insert_position_vs_speed_data(df_motor, motor_id):
    session = create_new_session()
    try:
        populate_time_dimension(df_motor)

        position_speed_columns = ['datetime', 'Position', 'Speed']
        position_speed_data = df_motor[position_speed_columns].copy()
        position_speed_data.loc[:, 'motor_id'] = motor_id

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

def insert_position_vs_current_data(df_motor, motor_id):
    session = create_new_session()
    try:
        populate_time_dimension(df_motor)

        position_current_columns = ['datetime', 'Position', 'Drive_Current_A', 'Drive_Current_B']
        position_current_data = df_motor[position_current_columns].copy()
        position_current_data.loc[:, 'motor_id'] = motor_id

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

def get_motor_id(motor_name):
    session = create_new_session()
    motor = session.query(Motor).filter_by(motor_name=motor_name).first()
    if motor:
        return motor.motor_id
    else:
        new_motor = Motor(motor_name=motor_name)
        session.add(new_motor)
        session.commit()
        return new_motor.motor_id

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

def populate_time_dimension(df):
    session = create_new_session()
    unique_datetimes = df[['datetime']].drop_duplicates()

    for index, row in unique_datetimes.iterrows():
        dt = row['datetime']

        existing_entry = session.query(TimeDimension).filter_by(datetime=dt).first()
        if existing_entry:
            continue

        time_dim = TimeDimension(
            datetime=dt,
            hour=dt.hour,
            day_of_week=dt.dayofweek,
            day_of_month=dt.day
        )

        try:
            session.add(time_dim)
        except IntegrityError as e:
            logging.error(f"IntegrityError in populate_time_dimension: {e}")
            session.rollback()
            break
        except OperationalError as e:
            logging.error(f"OperationalError in populate_time_dimension: {e}")
            session.rollback()
            break
        except Exception as e:
            logging.error(f"Unexpected error in populate_time_dimension: {e}")
            session.rollback()
    session.commit()
    session.close()

def insert_thresholds_to_db(all_thresholds_df, motor_id):
    session = create_new_session()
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
    finally:
        session.close()

def insert_anomalies_to_db(anomalies_df, batch_size=10000):
    try:
        populate_time_dimension(anomalies_df)
        
        for start in range(0, len(anomalies_df), batch_size):
            end = start + batch_size
            batch = anomalies_df.iloc[start:end]
            batch.to_sql('Fact_Anomalies', engine, if_exists='append', index=False)
    except Exception as e:
        logging.error(f"Error inserting anomalies to DB: {e}")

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
            'Motor': motor_num,
            'Motor_Speed': speed,
            'Feature': features,
            'Percentile_95': percentile_95.values,
            'Z_Score_Upper': z_score_upper.values,
            'Z_Score_Lower': z_score_lower.values
        })

        thresholds_list.append(thresholds_df)

    return pd.concat(thresholds_list).reset_index(drop=True)

def plot_anomalies(anomalies_df, motor_name):
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    file_name = f'{motor_name}_anomalies_{timestamp}.png'

    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=anomalies_df, x='datetime', y='anomaly', hue='anomaly', palette='Set1', alpha=0.6)
    plt.title(f'Anomalies for {motor_name}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(file_name)

    logging.info(f"Anomalies plot saved as {file_name}")

def clean_data(df_motor):
    df_motor['datetime'] = pd.to_datetime(df_motor['datetime'], errors='coerce')
    df_motor['hour'] = df_motor['datetime'].dt.hour
    df_motor['day_of_week'] = df_motor['datetime'].dt.dayofweek
    df_motor['day_of_month'] = df_motor['datetime'].dt.day
    df_motor = df_motor.dropna()
    return df_motor

def process_motor_data(motor_name, features):
    print('hi')
    try:
        df = pd.read_csv('D:/Anomaly_data/sample_data.csv')
        print(df)
        df_motor = df[df['motor_number'] == motor_name]
        df_motor = clean_data(df_motor)

        thresholds_df = calculate_thresholds(df_motor, features)
        motor_id = get_motor_id(motor_name)
        insert_thresholds_to_db(thresholds_df, motor_id)

        populate_time_dimension(df_motor)
        
        df_motor['anomaly'] = df_motor.apply(lambda row: map_anomaly_enhanced(row, thresholds_df.set_index(['Motor', 'Motor_Speed']).to_dict('index'), features), axis=1)
        
        insert_position_vs_speed_data(df_motor, motor_id)
        insert_position_vs_current_data(df_motor, motor_id)
        plot_anomalies(df_motor[df_motor['anomaly'] != 'Unknown'], motor_name)

    except Exception as e:
        logging.error(f"Error processing data for {motor_name}: {e}")

def process_motor_data_parallel(motor_names, features):
    print('akb')
    with ProcessPoolExecutor() as executor:
        executor.map(lambda motor_name: process_motor_data(motor_name, features), motor_names)

def main():
    features = ['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 
                'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 
                'IGBT_Temperature', 'torque_ratio', 'current_diff', 
                'Torque_Feedback_rolling_mean', 'Torque_Feedback_rolling_std', 
                'current_ratio', 'temperature_diff']

    motor_names = ['M1', 'M2', 'M3', 'M4']
    print(motor_names)
    start_time = time.time()
    process_motor_data_parallel(motor_names, features)
    end_time = time.time()

    logging.info(f"Total processing time: {end_time - start_time} seconds")

if __name__ == "__main__":
    main()
