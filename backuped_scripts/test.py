import pandas as pd

# Load the merged CSV file
merged_df = pd.read_csv('D:/Anomaly_data/backuped_scripts/merged_output.csv')

# Check for null values
null_summary = merged_df.isnull().sum()

# Print the summary of null values
print("Null values in each column:")
print(null_summary)

# Print rows with any null values
if merged_df.isnull().values.any():
    print("\nRows with null values:")
    print(merged_df[merged_df.isnull().any(axis=1)])
else:
    print("\nNo null values found.")
