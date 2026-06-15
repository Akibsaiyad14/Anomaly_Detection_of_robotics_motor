import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.svm import OneClassSVM
import matplotlib
matplotlib.use('Agg')  # Use the Agg backend for non-interactive plotting
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
file_path = 'D:/Anomaly_data/sample_data.csv'
df = pd.read_csv(file_path)
print(df.head())
# Convert the 'datetime' column to datetime type
df['datetime'] = pd.to_datetime(df['datetime'])

# Define the date range and filter the data
#start_date = '2024-03-19 07:00:00'
start_date = '2023-03-19 07:00:00'

end_date = '2024-03-22 07:05:00'
df_filtered = df[(df['datetime'] >= start_date) & (df['datetime'] <= end_date)].copy()

# Create a new column for combined motor number and speed
df_filtered['motor_combination'] = df_filtered['motor_number'] + ' - ' + df_filtered['motor_speed']

# Basic Transformations
scaler = MinMaxScaler()
df_filtered[['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature']] = scaler.fit_transform(
    df_filtered[['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature']])

# Time-Based Features
df_filtered['hour'] = df_filtered['datetime'].dt.hour
df_filtered['day_of_week'] = df_filtered['datetime'].dt.dayofweek
df_filtered['day_of_month'] = df_filtered['datetime'].dt.day
df_filtered['Torque_Feedback_lag1'] = df_filtered['Torque_Feedback'].shift(1)
df_filtered['Torque_Feedback_lag2'] = df_filtered['Torque_Feedback'].shift(2)

# Interaction Features
df_filtered['torque_ratio'] = df_filtered['Torque_Feedback'] / (df_filtered['Torque_Feedforward'] + 1e-5)
df_filtered['current_diff'] = df_filtered['Drive_Current_A'] - df_filtered['Drive_Current_B']

# Statistical Features
df_filtered['Torque_Feedback_rolling_mean'] = df_filtered['Torque_Feedback'].rolling(window=3).mean()
df_filtered['Torque_Feedback_rolling_std'] = df_filtered['Torque_Feedback'].rolling(window=3).std()

# Domain-Specific Features
df_filtered['current_ratio'] = df_filtered['Drive_Current_A'] / (df_filtered['Drive_Current_B'] + 1e-5)
df_filtered['temperature_diff'] = df_filtered['IGBT_Temperature'].diff()

# Drop NaNs created by lag and rolling window features
df_filtered.dropna(inplace=True)

# Define features and target
features = ['Position', 'Speed', 'Torque_Feedback', 'Torque_Feedforward', 'Drive_Current_A', 'Drive_Current_B', 'Drive_DC_Volts', 'IGBT_Temperature', 
            'torque_ratio', 'current_diff', 'Torque_Feedback_lag1', 'Torque_Feedback_lag2', 'Torque_Feedback_rolling_mean', 'Torque_Feedback_rolling_std', 
            'current_ratio', 'temperature_diff', 'hour', 'day_of_week', 'day_of_month']
X = df_filtered[features]

# Create a dummy anomaly column (replace with real anomaly labels if available)
np.random.seed(42)
df_filtered['anomaly'] = np.random.choice([0, 1], size=len(df_filtered), p=[0.95, 0.05])
y = df_filtered['anomaly']

# Split the data into training and testing sets
train_size = int(0.8 * len(df_filtered))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Train a Random Forest model
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predict anomalies
y_pred = rf.predict(X_test)

# Evaluate the model
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# Identify feature importances
feature_importances = pd.DataFrame(rf.feature_importances_, index=features, columns=['importance']).sort_values('importance', ascending=False)
print(feature_importances)

# Plot feature importances
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances.index, y=feature_importances['importance'])
plt.title('Feature Importances')
plt.xlabel('Features')
plt.ylabel('Importance')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('feature_importances.png')
plt.close()

# Calculate thresholds for each motor and speed combination
grouped = df_filtered.groupby(['motor_number', 'motor_speed'])
thresholds_list = []

for (motor, speed), group in grouped:
    percentile_95 = group[features].quantile(0.95)
    percentile_5 = group[features].quantile(0.05)
    mean_values = group[features].mean()
    std_dev_values = group[features].std()
    z_score_upper = mean_values + 2 * std_dev_values
    z_score_lower = mean_values - 2 * std_dev_values
    
    thresholds_df = pd.DataFrame({
        'Motor_Number': motor,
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

# Save the threshold values to a CSV file
output_file_path = 'threshold_values_by_motor_speed.csv'
# all_thresholds_df.to_csv(output_file_path, index=False)

print(f"Threshold values saved to {output_file_path}")

# Display the thresholds
print(all_thresholds_df)

# Extract anomalies
anomalies = df_filtered.iloc[train_size:].copy()
anomalies['predicted_anomaly'] = y_pred
anomalies = anomalies[anomalies['predicted_anomaly'] == 1]

# Enhanced mapping function based on calculated thresholds
def map_anomaly_enhanced(row, thresholds_dict):
    motor_speed = (row['motor_number'], row['motor_speed'])
    if motor_speed in thresholds_dict:
        thresholds = thresholds_dict[motor_speed]
        for feature in features:
            if row[feature] > thresholds[feature]['Z_Score_Upper']:
                return f'High {feature}'
            elif row[feature] < thresholds[feature]['Z_Score_Lower']:
                return f'Low {feature}'
    return 'Unknown'
print('thresholds_dict',  thresholds_dict)
# Apply the enhanced mapping function
anomalies['anomaly_type'] = anomalies.apply(map_anomaly_enhanced, axis=1, thresholds_dict=thresholds_dict)
print('anomalies', anomalies)
# Add the datetime column to the anomalies DataFrame
anomalies_with_datetime = anomalies[['datetime', 'motor_combination', 'anomaly_type']]



# Save the anomalies with their mapped types and datetime
# anomalies_with_datetime.to_csv('mapped_anomalies_with_datetime.csv', index=False)

# Clustering to identify unknown anomaly types
# Apply PCA for dimensionality reduction
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(anomalies[features])

# Apply KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=42)
anomalies['cluster'] = kmeans.fit_predict(reduced_data)

# Plot the clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(x=reduced_data[:, 0], y=reduced_data[:, 1], hue=anomalies['cluster'], palette='viridis')
plt.title('Anomaly Clusters')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.legend(title='Cluster')
plt.tight_layout()
plt.savefig('anomaly_clusters.png')
plt.close()

# Semi-Supervised and Unsupervised Techniques
# Isolation Forest
iso_forest = IsolationForest(contamination=0.05, random_state=42)
anomalies['iso_forest_score'] = iso_forest.fit_predict(anomalies[features])

# One-Class SVM
one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
# One-Class SVM
one_class_svm = OneClassSVM(nu=0.05, kernel='rbf', gamma=0.1)
anomalies['one_class_svm_score'] = one_class_svm.fit_predict(anomalies[features])

# Analyze the scores
print(anomalies[['datetime', 'motor_combination', 'iso_forest_score', 'one_class_svm_score']])

# Advanced Feature Importance Analysis
# Permutation Importance
from sklearn.inspection import permutation_importance

perm_importance = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)
sorted_idx = perm_importance.importances_mean.argsort()

plt.figure(figsize=(10, 6))
plt.barh(X_test.columns[sorted_idx], perm_importance.importances_mean[sorted_idx])
plt.xlabel('Permutation Importance')
plt.title('Permutation Feature Importance')
plt.tight_layout()
plt.savefig('permutation_feature_importance.png')
plt.close()

# Function to plot anomalies over time
def plot_anomalies(anomalies, parameter, save_path):
    plt.figure(figsize=(14, 7))
    sns.lineplot(data=anomalies, x='datetime', y=parameter, hue='anomaly_type', style='motor_combination')
    plt.title(f'{parameter} Anomalies')
    plt.xlabel('Datetime')
    plt.ylabel(parameter)
    plt.legend(title='Anomaly Type and Motor Combination')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# Plot and save anomalies for each parameter
output_dir = 'D:/Anomaly_data/anomaly_plots'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for parameter in features:
    plot_anomalies(anomalies, parameter, os.path.join(output_dir, f'{parameter}_anomalies.png'))

