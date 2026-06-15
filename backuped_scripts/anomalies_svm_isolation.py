import pandas as pd
import tensorflow as tf
from keras.layers import Input, Dense
from keras.models import Model
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt

# Load the data
data = pd.read_csv('D:/Anomaly_data/backuped_scripts/merged_output.csv')

# Identify non-numeric columns
non_numeric_columns = data.select_dtypes(include=['object']).columns
print(f"Non-numeric columns identified: {non_numeric_columns}")

# Drop non-numeric columns except 'datetime' and 'motor_number'
data_values = data.drop(['datetime', 'motor_number'] + list(non_numeric_columns), axis=1)

# Convert data to float type
data_values = data_values.astype('float32')

# Create a new DataFrame with converted values
data_converted = pd.DataFrame(data_values, columns=data.columns.drop(['datetime', 'motor_number'] + list(non_numeric_columns)))

# Add back the 'datetime' and 'motor_number' columns
data_converted.insert(0, 'datetime', data['datetime'])
data_converted.insert(1, 'motor_number', data['motor_number'])

# Drop any rows with missing values
data_converted = data_converted.dropna()

# Exclude 'datetime' and 'motor_number' columns again for model input
data_tensor = tf.convert_to_tensor(data_converted.drop(['datetime', 'motor_number'], axis=1).values, dtype=tf.float32)

# Define the autoencoder model
input_dim = data_converted.shape[1] - 2  # Subtract 2 for 'datetime' and 'motor_number'
encoding_dim = 10

input_layer = Input(shape=(input_dim,))
encoder = Dense(encoding_dim, activation='relu')(input_layer)
decoder = Dense(input_dim, activation='relu')(encoder)
autoencoder = Model(inputs=input_layer, outputs=decoder)

# Compile and fit the model
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(data_tensor, data_tensor, epochs=50, batch_size=32, shuffle=True)

# Calculate the reconstruction error for each data point
reconstructions = autoencoder.predict(data_tensor)
mse = tf.reduce_mean(tf.square(data_tensor - reconstructions), axis=1)
anomaly_scores = pd.Series(mse.numpy(), name='anomaly_scores')
anomaly_scores.index = data_converted.index

# Determine the threshold for anomaly detection
threshold = anomaly_scores.quantile(0.99)
anomalous = anomaly_scores > threshold
binary_labels = anomalous.astype(int)

# Calculate precision, recall, and F1 score
precision, recall, f1_score, _ = precision_recall_fscore_support(binary_labels, anomalous, average='binary')

print("Precision: ", precision)
print("Recall: ", recall)
print("F1 Score: ", f1_score)

# Plot the data with anomalies marked in red for a specific motor (e.g., M1)
motor_id = 'M1'
motor_data = data_converted[data_converted['motor_number'] == motor_id]

plt.figure(figsize=(16, 8))
plt.plot(motor_data['datetime'], motor_data['Speed'], label='Speed')  # Example column 'Speed'
plt.plot(motor_data['datetime'][anomalous & (data_converted['motor_number'] == motor_id)],
         motor_data['Speed'][anomalous & (data_converted['motor_number'] == motor_id)], 'ro', label='Anomalies')
plt.title(f'Anomaly Detection for {motor_id}')
plt.xlabel('Time')
plt.ylabel('Speed')
plt.legend()
plt.show()
