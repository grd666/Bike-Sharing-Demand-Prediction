# Ruida Guo; edsml-rg623

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.metrics import mean_squared_error
import torch

from .bike_dataset import robust_inverse_transform


def bike_demand_predict(model, device, predict_loader, station_names, time_indexes, median, iqr, model_type):
    """
    Predict bike checkouts and checkins for each station using a trained model, and organize the results 
    into DataFrames with timestamps as row indices and station names as columns.

    Parameters:
    -----------
    model : torch.nn.Module
        The trained model used for making predictions.
    
    device : torch.device
        The device (CPU or GPU) on which the model and data will be processed.
    
    predict_loader : torch.utils.data.DataLoader
        DataLoader for the prediction dataset, which includes both input data and labels.
    
    station_names : list of str
        A list of station names corresponding to the columns of the prediction and label DataFrames.
    
    time_indexes : pandas.Index or list of datetime-like
        The time indexes corresponding to the input data, used to align the prediction results with timestamps.
    
    median : float
        The median used for robust scaling, to be inverted during prediction.
    
    iqr : float
        The interquartile range used for robust scaling, to be inverted during prediction.
    
    model_type : str
        The type of model being used, either 'gcn_lstm' or 'stgcn'.

    Returns:
    --------
    checkout_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkouts for each station, with timestamps as row indices.
    
    checkin_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkins for each station, with timestamps as row indices.
    
    checkout_label_df : pandas.DataFrame
        DataFrame containing the true labels for bike checkouts, with timestamps as row indices.
    
    checkin_label_df : pandas.DataFrame
        DataFrame containing the true labels for bike checkins, with timestamps as row indices.
    """
    # Initialize lists to store checkout and checkin predictions and labels
    checkout_predictions = []
    checkin_predictions = []
    checkout_labels = []
    checkin_labels = []

    # Iterate over the DataLoader and collect predictions and labels
    with torch.no_grad():
        for predict_batch in predict_loader:
            # Assuming predict_batch is the input to the model and contains labels
            input_data = predict_batch.to(device)
            labels = predict_batch.y.to(device)  # Get the true labels

            if model_type == 'gcn_lstm':
                # Get the model output (predictions)
                output = model(input_data)

                # Split the output into checkout and checkin predictions
                checkout_pred = output[:, :, 0].squeeze(0)  # Shape: [200]
                checkin_pred = output[:, :, 1].squeeze(0)   # Shape: [200]

            elif model_type == 'stgcn':
                # Get the model output (predictions)
                output = model(input_data).y

                # Split the output into checkout and checkin predictions
                checkout_pred = output[:, 0]  # Shape: [200]
                checkin_pred = output[:, 1]  # Shape: [200] 

            else:
                print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                return None

            # Split the labels into checkout and checkin labels
            checkout_label = labels[:, 0]  # Shape: [200]
            checkin_label = labels[:, 1]   # Shape: [200]

            # Apply the inverse transform and round the results
            checkout_pred = robust_inverse_transform(checkout_pred, median, iqr)
            checkin_pred = robust_inverse_transform(checkin_pred, median, iqr)
            checkout_label = robust_inverse_transform(checkout_label, median, iqr)
            checkin_label = robust_inverse_transform(checkin_label, median, iqr)

            # Append the results to respective lists
            checkout_predictions.append(checkout_pred.cpu().numpy())
            checkin_predictions.append(checkin_pred.cpu().numpy())
            checkout_labels.append(checkout_label.cpu().numpy())
            checkin_labels.append(checkin_label.cpu().numpy())

    # Convert the lists to DataFrames
    checkout_pred_df = pd.DataFrame(checkout_predictions, columns=station_names)
    checkin_pred_df = pd.DataFrame(checkin_predictions, columns=station_names)
    checkout_label_df = pd.DataFrame(checkout_labels, columns=station_names)
    checkin_label_df = pd.DataFrame(checkin_labels, columns=station_names)

    # Add timestamp
    num_rows = len(checkout_label_df)

    timestamp_index = time_indexes[-num_rows:]

    checkout_pred_df.index = timestamp_index
    checkin_pred_df.index = timestamp_index
    checkout_label_df.index = timestamp_index
    checkin_label_df.index = timestamp_index

    # checkout_pred_df.to_csv('checkout_predictions.csv', index=False)
    # checkin_pred_df.to_csv('checkin_predictions.csv', index=False)
    
    return checkout_pred_df, checkin_pred_df, checkout_label_df, checkin_label_df


def calculate_errors(checkout_pred_df, checkin_pred_df, checkout_label_df, checkin_label_df):
    """
    Calculate Mean Squared Error (MSE) for bike checkout and checkin predictions, both overall and station-wise.

    This function computes the overall MSE for checkouts and checkins by flattening the entire DataFrame.
    It also calculates the MSE for each station individually and returns the results in a DataFrame.

    Parameters:
    -----------
    checkout_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkouts for each station.
    
    checkin_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkins for each station.
    
    checkout_label_df : pandas.DataFrame
        DataFrame containing the true bike checkouts for each station.
    
    checkin_label_df : pandas.DataFrame
        DataFrame containing the true bike checkins for each station.

    Returns:
    --------
    results_by_station_df : pandas.DataFrame
        DataFrame containing the MSE for bike checkouts and checkins for each station,
        along with the average MSE (Total MSE) for each station.

    Prints:
    -------
    The function prints the overall MSE for checkouts, checkins, and the total average MSE.
    """
    # Calculate overall MSE and MAE before station-wise calculations
    overall_checkout_mse = mean_squared_error(checkout_label_df.values.flatten(), checkout_pred_df.values.flatten())
    overall_checkin_mse = mean_squared_error(checkin_label_df.values.flatten(), checkin_pred_df.values.flatten())
    
    # Print overall results with three decimal places using format strings
    print(f"Overall Checkout MSE: {overall_checkout_mse:.3f}")
    print(f"Overall Checkin MSE: {overall_checkin_mse:.3f}")
    print(f"Overall Total MSE: {(overall_checkout_mse + overall_checkin_mse) / 2:.3f}")

    # Define the station names to evaluate
    station_names = checkout_pred_df.columns
    
    # Initialize dictionaries to store the MSE and MAE results for checkout and checkin
    checkout_mse = {}
    checkin_mse = {}
    
    # Iterate through each station and calculate the MSE and MAE for checkout and checkin
    for station in station_names:
        # Calculate MSE for checkout data
        checkout_mse[station] = mean_squared_error(checkout_label_df[station], checkout_pred_df[station])
        checkin_mse[station] = mean_squared_error(checkin_label_df[station], checkin_pred_df[station])

    # Create a DataFrame from the MSE and MAE results
    results_by_station_df = pd.DataFrame({
        'Checkout MSE': pd.Series(checkout_mse),
        'Checkin MSE': pd.Series(checkin_mse),
        'Total MSE': (pd.Series(checkout_mse) + pd.Series(checkin_mse))/2
    })
    print(f'========================')
    
    return results_by_station_df


def calculate_selected_stations_errors(results_by_station_df, start_idx, end_idx):
    """
    Calculate and print the mean Mean Squared Error (MSE) for a selected range of stations.

    This function selects a range of stations from a pre-sorted DataFrame (sorted by station busyness),
    computes the average MSE for bike checkouts, checkins, and the total MSE across the selected stations,
    and then prints the results.

    Parameters:
    -----------
    results_by_station_df : pandas.DataFrame
        A DataFrame containing MSE values for each station, including columns 
        'Checkout MSE', 'Checkin MSE', and 'Total MSE'. The stations are assumed to be 
        pre-sorted by busyness (e.g., most busy to least busy).
    
    start_idx : int
        The starting index of the range of stations to be selected (inclusive).
    
    end_idx : int
        The ending index of the range of stations to be selected (exclusive).

    Returns:
    --------
    None
        The function prints the average MSE for the selected range of stations.
    """
    # Select the specified range of stations
    selected_stations_df = results_by_station_df.iloc[start_idx:end_idx]
    
    # Calculate the mean MSE and MAE for checkout, checkin, and total
    top_stations_checkout_mse = selected_stations_df['Checkout MSE'].mean()
    top_stations_checkin_mse = selected_stations_df['Checkin MSE'].mean()
    top_stations_total_mse = selected_stations_df['Total MSE'].mean()
    
    # Print the results with three decimal places
    print(f"Stations from {start_idx} to {end_idx} Checkout MSE: {top_stations_checkout_mse:.3f}")
    print(f"Stations from {start_idx} to {end_idx} Checkin MSE: {top_stations_checkin_mse:.3f}")
    print(f"Stations from {start_idx} to {end_idx} Total MSE: {top_stations_total_mse:.3f}")
    print(f'========================')


def calculate_weekday_weekend_errors(checkout_pred_df, checkin_pred_df, checkout_label_df, checkin_label_df):
    """
    Calculate and print the Mean Squared Error (MSE) for bike checkout and checkin predictions, 
    separated by weekdays and weekends.

    This function splits the prediction and label DataFrames into weekdays and weekends based on the 
    timestamp index. It then computes the MSE for bike checkouts and checkins for both weekdays 
    and weekends, and prints the results.

    Parameters:
    -----------
    checkout_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkouts for each station.
    
    checkin_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkins for each station.
    
    checkout_label_df : pandas.DataFrame
        DataFrame containing the true bike checkouts for each station.
    
    checkin_label_df : pandas.DataFrame
        DataFrame containing the true bike checkins for each station.

    Returns:
    --------
    None
        The function prints the MSE for bike checkouts and checkins for weekdays and weekends,
        along with the total average MSE for both.
    """
    # Function to determine if a date is a weekend
    def is_weekend(date):
        return date.weekday() >= 5

    # Apply the is_weekend function to the index to create a mask
    weekend_mask = checkout_pred_df.index.to_series().apply(is_weekend)

    # Separate the data into weekdays and weekends
    checkout_pred_weekday = checkout_pred_df[~weekend_mask]
    checkout_pred_weekend = checkout_pred_df[weekend_mask]

    checkout_label_weekday = checkout_label_df[~weekend_mask]
    checkout_label_weekend = checkout_label_df[weekend_mask]

    checkin_pred_weekday = checkin_pred_df[~weekend_mask]
    checkin_pred_weekend = checkin_pred_df[weekend_mask]

    checkin_label_weekday = checkin_label_df[~weekend_mask]
    checkin_label_weekend = checkin_label_df[weekend_mask]

    # Calculate the MSE for weekdays and weekends
    checkout_mse_weekday = mean_squared_error(checkout_label_weekday.values.flatten(), checkout_pred_weekday.values.flatten())
    checkout_mse_weekend = mean_squared_error(checkout_label_weekend.values.flatten(), checkout_pred_weekend.values.flatten())

    checkin_mse_weekday = mean_squared_error(checkin_label_weekday.values.flatten(), checkin_pred_weekday.values.flatten())
    checkin_mse_weekend = mean_squared_error(checkin_label_weekend.values.flatten(), checkin_pred_weekend.values.flatten())

    total_mse_weekday = (checkout_mse_weekday + checkin_mse_weekday) / 2 
    total_mse_weekend = (checkout_mse_weekend + checkin_mse_weekend) / 2

    # Print the results with three decimal places
    print(f"Weekday Checkout MSE: {checkout_mse_weekday:.3f}")
    print(f"Weekday Checkin MSE: {checkin_mse_weekday:.3f}")
    print(f"Weekday Total MSE: {total_mse_weekday:.3f}")
    print('---------')
    print(f"Weekend Checkout MSE: {checkout_mse_weekend:.3f}")
    print(f"Weekend Checkin MSE: {checkin_mse_weekend:.3f}")
    print(f"Weekend Total MSE: {total_mse_weekend:.3f}")
    print(f'========================')


def calculate_time_range_errors(checkout_pred_df, checkin_pred_df, checkout_label_df, checkin_label_df, start_hour, end_hour):
    """
    Calculate and print the Mean Squared Error (MSE) for bike checkout and checkin predictions 
    during a specified time range on weekdays.

    This function filters the prediction and label DataFrames to include only data from weekdays 
    (excluding weekends) and within a specified hourly time range. It then computes the MSE for 
    bike checkouts and checkins within this time range and prints the results.

    Parameters:
    -----------
    checkout_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkouts for each station.
    
    checkin_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkins for each station.
    
    checkout_label_df : pandas.DataFrame
        DataFrame containing the true bike checkouts for each station.
    
    checkin_label_df : pandas.DataFrame
        DataFrame containing the true bike checkins for each station.
    
    start_hour : int
        The starting hour (in 24-hour format) of the time range for filtering data.
    
    end_hour : int
        The ending hour (in 24-hour format) of the time range for filtering data.

    Returns:
    --------
    None
        The function prints the MSE for bike checkouts and checkins within the specified time range on weekdays,
        along with the total average MSE for the time range.
    """

    # Function to determine if a date is a weekend
    def is_weekend(date):
        return date.weekday() >= 5

    # Apply the is_weekend function to the index to create a mask
    weekend_mask = checkout_pred_df.index.to_series().apply(is_weekend)

    # Filter out weekend data to keep only weekdays
    checkout_pred_weekday = checkout_pred_df[~weekend_mask]
    checkin_pred_weekday = checkin_pred_df[~weekend_mask]
    checkout_label_weekday = checkout_label_df[~weekend_mask]
    checkin_label_weekday = checkin_label_df[~weekend_mask]

    # Function to filter data by specific hours
    def filter_by_hour(df, start_hour, end_hour):
        return df.between_time(f'{start_hour}:00', f'{end_hour}:59')

    # Filter the data for the specified time range
    checkout_pred_time_range = filter_by_hour(checkout_pred_weekday, start_hour, end_hour)
    checkout_label_time_range = filter_by_hour(checkout_label_weekday, start_hour, end_hour)

    checkin_pred_time_range = filter_by_hour(checkin_pred_weekday, start_hour, end_hour)
    checkin_label_time_range = filter_by_hour(checkin_label_weekday, start_hour, end_hour)

    # Calculate the MSE for the specified time range
    checkout_mse_time_range = mean_squared_error(checkout_label_time_range.values.flatten(), checkout_pred_time_range.values.flatten())
    checkin_mse_time_range = mean_squared_error(checkin_label_time_range.values.flatten(), checkin_pred_time_range.values.flatten())
    
    total_mse_time_range = (checkout_mse_time_range + checkin_mse_time_range) / 2

    # Print the results with three decimal places
    print(f"Checkout MSE from {start_hour}:00 to {end_hour}:59: {checkout_mse_time_range:.3f}")
    print(f"Checkin MSE from {start_hour}:00 to {end_hour}:59: {checkin_mse_time_range:.3f}")
    print(f"Total MSE from {start_hour}:00 to {end_hour}:59: {total_mse_time_range:.3f}")
    print(f'========================')


def plot_result(checkout_pred_df, checkin_pred_df, checkout_label_df, checkin_label_df, station_name, start_time, end_time, model_name=''):
    """
    Plot the predicted vs. actual bike checkouts and checkins for a specific station over a given time range.

    This function generates a two-panel plot comparing the predicted and actual bike checkouts and checkins
    for a specified station within a given time period. The top panel shows checkout data, and the bottom 
    panel shows checkin data.

    Parameters:
    -----------
    checkout_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkouts for each station.
    
    checkin_pred_df : pandas.DataFrame
        DataFrame containing the predicted bike checkins for each station.
    
    checkout_label_df : pandas.DataFrame
        DataFrame containing the true bike checkouts for each station.
    
    checkin_label_df : pandas.DataFrame
        DataFrame containing the true bike checkins for each station.
    
    station_name : str
        The name of the station to be plotted.
    
    start_time : str or pandas.Timestamp
        The start time of the time range for plotting. Should be in a format recognizable by pandas.
    
    end_time : str or pandas.Timestamp
        The end time of the time range for plotting. Should be in a format recognizable by pandas.
    
    model_name : str, optional
        The name of the model, to be displayed in the plot titles. Default is an empty string.

    Returns:
    --------
    None
        The function displays a plot with two subplots: one for checkouts and one for checkins, 
        comparing predicted values against actual values over the specified time range.
    """
    # Convert the start and end times to pandas datetime objects
    start_time = pd.to_datetime(start_time)
    end_time = pd.to_datetime(end_time)

    # Filter the DataFrames based on the plot time range and station name
    filtered_checkout_pred_values = checkout_pred_df.loc[start_time:end_time, station_name]
    filtered_checkin_pred_values = checkin_pred_df.loc[start_time:end_time, station_name]
    filtered_checkout_label_values = checkout_label_df.loc[start_time:end_time, station_name]
    filtered_checkin_label_values = checkin_label_df.loc[start_time:end_time, station_name]

    plt.style.use('ggplot')
    fig, axs = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # Plot the checkout values in the first subplot
    axs[0].plot(filtered_checkout_label_values.index, filtered_checkout_label_values, label='Actual Checkout', color='steelblue', linestyle='--', alpha=0.7)
    axs[0].plot(filtered_checkout_pred_values.index, filtered_checkout_pred_values, label='Predicted Checkout', color='crimson')
    axs[0].set_title(f'{model_name} Checkout ---- {station_name}', fontsize=13)
    axs[0].set_ylabel('Count')
    axs[0].legend()

    # Plot the checkin values in the second subplot
    axs[1].plot(filtered_checkin_label_values.index, filtered_checkin_label_values, label='Actual Checkin', color='steelblue', linestyle='--', alpha=0.7)
    axs[1].plot(filtered_checkin_pred_values.index, filtered_checkin_pred_values, label='Predicted Checkin', color='crimson')
    axs[1].set_title(f'{model_name} Checkin ---- {station_name}', fontsize=13)
    axs[1].set_xlabel('Time', labelpad=10)
    axs[1].set_ylabel('Count')
    axs[1].legend()

    # Formatting the x-axis to show date and day of the week
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d (%a)'))
    plt.setp(axs[1].get_xticklabels(), ha='left', x=0.1)
    axs[1].set_xlim(start_time, end_time)

    # Adjust layout to prevent overlap
    plt.tight_layout()

    # Display the plot
    plt.show()