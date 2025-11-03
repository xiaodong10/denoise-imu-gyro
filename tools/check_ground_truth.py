import os
import pandas as pd

# Define the directories to check
data_dir = "../data/TUM"
rooms = ["dataset-room1", "dataset-room2", "dataset-room3", "dataset-room4", "dataset-room5", "dataset-room6"]

# Function to check ground truth consistency
def check_ground_truth():
    for room in rooms:
        gt_path = os.path.join(data_dir, room, "mav0", "mocap0", "data.csv")
        print(f"Checking ground truth for {room}...")

        if not os.path.exists(gt_path):
            print(f"  File not found: {gt_path}")
            continue

        try:
            # Read the CSV file with robust handling
            df = pd.read_csv(gt_path, skipinitialspace=True, encoding='utf-8')

            # Log column names for debugging
            print(f"  Columns in file: {list(df.columns)}")

            # Normalize column names
            df.columns = df.columns.str.strip().str.lower()

            # Handle variations in the timestamp column name
            timestamp_col = next((col for col in df.columns if 'timestamp' in col), None)

            if not timestamp_col:
                print(f"  Missing 'timestamp' column in {gt_path}")
                continue

            timestamps = df[timestamp_col]

            # Check for missing timestamps, large gaps, and duplicates
            if timestamps.isnull().any():
                print(f"  Missing timestamps in {gt_path}")

            gaps = timestamps.diff().dropna()
            large_gaps = gaps[gaps > 1e9]  # Example threshold: 1 second in nanoseconds
            if not large_gaps.empty:
                print(f"  Large gaps in timestamps in {gt_path}")

            if timestamps.duplicated().any():
                print(f"  Duplicate timestamps in {gt_path}")

        except Exception as e:
            print(f"  Error processing {gt_path}: {e}")

if __name__ == "__main__":
    check_ground_truth()