# Ruida Guo; edsml-rg623

import  os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split, Subset
from torch_geometric.data import InMemoryDataset

def aggregate_bike_data(df, start_time, end_time, interval, station_name=None):
    """
    Aggregate bike usage record data by given time interval to generate time series data.

    Parameters:
    df (pd.DataFrame): Original bike usage record data.
    start_time (str): Start timestamp for the aggregation. format='%d/%m/%Y %H:%M'
    end_time (str): End timestamp for the aggregation. format='%d/%m/%Y %H:%M'
    interval (str): Time interval for resampling (e.g., '60min', '30min').
    station_name (str, optional): Station name to filter the data for a specific station.

    Returns:
    pd.DataFrame: Aggregated dataframe with 'Time', 'CheckOut', and 'CheckIn' columns.
    """
    
    df_copy = df.copy()
    df_copy['Start Date'] = pd.to_datetime(df['Start Date'], format='%d/%m/%Y %H:%M')
    df_copy['End Date'] = pd.to_datetime(df['End Date'], format='%d/%m/%Y %H:%M')

    # Generate time range
    time_range = pd.date_range(start=start_time, end=end_time, freq=interval)

    if station_name:
        station_checkout_df = df_copy[df_copy['StartStation Name'] == station_name]
        station_checkin_df = df_copy[df_copy['EndStation Name'] == station_name]
    else:
        station_checkout_df = df_copy
        station_checkin_df = df_copy

    # Set 'Start Date' as index and resample to count the number of rentals (CheckOut)
    checkout_counts = station_checkout_df.set_index('Start Date')['Rental Id'].resample(interval).count().reindex(time_range, fill_value=0).reset_index()
    checkout_counts.columns = ['Time', 'CheckOut']

    # Set 'End Date' as index and resample to count the number of returns (CheckIn)
    checkin_counts = station_checkin_df.set_index('End Date')['Rental Id'].resample(interval).count().reindex(time_range, fill_value=0).reset_index()
    checkin_counts.columns = ['Time', 'CheckIn']

    agg_df = pd.merge(checkout_counts, checkin_counts, on='Time')
    del df_copy, station_checkin_df, station_checkout_df

    return agg_df

def save_aggregated_data(df, start_time, end_time, interval, station_name=None, folder_path='./'):
    """
    Save the aggregated bike rental data to a CSV file.

    Parameters:
    df (pd.DataFrame): Aggregated dataframe containing 'Time', 'CheckOut', and 'CheckIn' columns.
    start_time (str): Start timestamp for the aggregation.
    end_time (str): End timestamp for the aggregation.
    interval (str): Time interval for resampling (e.g., '60min', '30min').
    station_name (str, optional): Station name for the filename.
    folder_path (str): Path to the folder where the CSV file will be saved.

    Returns:
    None
    """
    # Extract start and end dates from the Time column
    start_date = pd.to_datetime(start_time).date()
    end_date = pd.to_datetime(end_time).date()

    # Save the dataframe to a CSV file
    filename = f"{station_name + '-' if station_name else ''}{start_date}-{end_date}-{interval}-agg.csv"
    file_path = os.path.join(folder_path, filename)
    df.to_csv(file_path, index=False)
    # print(f"Data saved to {file_path}")

def calculate_robust_statistics(data, ratio):
    """
    Calculate robust statistics (median and interquartile range) for the given data.

    Parameters:
    -----------
    data : numpy.ndarray
        The input data array for which the statistics are to be calculated.
        This array is expected to be 2D, where rows represent samples.
    
    ratio : float
        The proportion of the data to be considered for the calculation.
        This is typically the ratio of training and validation data combined.
        It should be a value between 0 and 1.

    Returns:
    --------
    median : float
        The median of the flattened selected data.
    
    iqr : float
        The interquartile range (IQR) of the flattened selected data,
        calculated as the difference between the 75th percentile (Q3) and the 25th percentile (Q1).
    """
    num_samples = data.shape[0]
    split_idx = int(ratio * num_samples)
    selected_data = data[:split_idx]
    flattened_data = selected_data.flatten()

    median = np.median(flattened_data)
    q1 = np.percentile(flattened_data, 25)
    q3 = np.percentile(flattened_data, 75)
    iqr = q3 - q1

    return median, iqr

def robust_transform(data, median, iqr):
    """
    Apply robust scaling to the given data using the provided median and interquartile range (IQR).

    Parameters:
    -----------
    data : numpy.ndarray
        The input data array to be transformed.
    
    median : float
        The median value used for centering the data.
    
    iqr : float
        The interquartile range used for scaling the data.

    Returns:
    --------
    transformed_data : numpy.ndarray
        The transformed data array after robust scaling.
    """
    transformed_data = (data - median) / iqr
    return transformed_data

def robust_inverse_transform(transformed_data, median, iqr):
    """
    Revert the robust scaling transformation to obtain the original data.

    Parameters:
    -----------
    transformed_data : numpy.ndarray
        The data array that was previously transformed using robust scaling.
    
    median : float
        The median value that was used for the original transformation.
    
    iqr : float
        The interquartile range that was used for the original transformation.

    Returns:
    --------
    original_data : numpy.ndarray
        The data array after reverting the robust scaling, restoring it to its original scale.
    """
    original_data = transformed_data * iqr + median
    return original_data

def create_time_windows(checkout_data, checkin_data, num_timesteps_input, num_timesteps_output=1, feature_last=True, transform=None):
    """
    Creates a time window dataset for deep learning tasks in bike demand prediction.

    Args:
    checkout_data (numpy.ndarray): Bike checkout data.
    checkin_data (numpy.ndarray): Bike check-in data.
    num_timesteps_input (int): Number of input timesteps.
    num_timesteps_output (int): Number of output timesteps, default is 1.
    feature_last (bool): If True, the shape of the returned tensors will be (num_samples, num_locations, num_timesteps, num_features), for GCN-LSTM
                         If False, the shape will be (num_samples, num_locations, num_features, num_timesteps), for STGCN
    transform (function): A function to transform the data before creating the dataset. 

    Returns:
    tuple: A tuple containing two torch.Tensor objects:
           - xs: Input features tensor.
           - ys: Output features tensor.
    """
    # Combine checkout and checkin data into one array
    combined_data = np.stack((checkout_data, checkin_data), axis=-1)

    # Apply transformation if provided
    if transform is not None:
        combined_data = transform(combined_data)
    
    xs, ys = [], []

    for i in range(len(combined_data) - num_timesteps_input - num_timesteps_output + 1):
        x = combined_data[i:i + num_timesteps_input]
        y = combined_data[i + num_timesteps_input:i + num_timesteps_input + num_timesteps_output]
        xs.append(x)
        ys.append(y)
    
    xs = np.stack(xs)
    ys = np.stack(ys)

    # If feature_last is True, rearrange the axes of xs and ys.
    # For ys, if num_timesteps_output is 1, remove the timestep dimension by squeezing it.
    if feature_last:
        xs = np.transpose(xs, (0, 2, 1, 3))
        ys = np.transpose(ys, (0, 2, 1, 3)) if num_timesteps_output != 1 else np.transpose(ys, (0, 2, 3, 1)).squeeze(-1)
    else:
        xs = np.transpose(xs, (0, 2, 3, 1))
        ys = np.transpose(ys, (0, 2, 3, 1)) if num_timesteps_output != 1 else np.transpose(ys, (0, 2, 3, 1)).squeeze(-1)
    
    return torch.tensor(xs, dtype=torch.float), torch.tensor(ys, dtype=torch.float)

def split_dataset(dataset, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_split_mode=False, seed=42):
    """
    Splits the dataset into training, validation, and test sets.

    Parameters:
    - dataset: The dataset to be split.
    - train_ratio: The ratio of the training set.
    - val_ratio: The ratio of the validation set.
    - test_ratio: The ratio of the test set.
    - random_split: Whether to split the dataset randomly or in order.
    - seed: Random seed for reproducibility (used only if random_split is True).

    Returns:
    - train_dataset: The training dataset.
    - val_dataset: The validation dataset.
    - test_dataset: The test dataset.
    """
    # Compute lengths for each split
    num_samples = len(dataset)
    num_train = int(num_samples * train_ratio)
    num_val = int(num_samples * val_ratio)
    num_test = num_samples - num_train - num_val

    if random_split_mode:
        # Set random seed
        generator = torch.Generator().manual_seed(seed)
        
        # Randomly split the dataset
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [num_train, num_val, num_test], generator=generator
        )
    else:
        # Split the dataset by indices
        train_dataset = Subset(dataset, range(0, num_train))
        val_dataset = Subset(dataset, range(num_train, num_train + num_val))
        test_dataset = Subset(dataset, range(num_train + num_val, num_samples))

    return train_dataset, val_dataset, test_dataset

class GraphDataset(InMemoryDataset):
    """
    A dataset class for handling graph data, inheriting from InMemoryDataset.

    This class is used to store a list of graph data objects in memory, 
    providing efficient access and handling through PyTorch Geometric's 
    InMemoryDataset structure.

    Parameters:
    -----------
    data_list : list
        A list of graph data objects that need to be collated and stored 
        within the dataset. Each item in the list should be a data object 
        representing a graph.
    """
    def __init__(self, data_list):
        super(GraphDataset, self).__init__()
        self.data, self.slices = self.collate(data_list)
