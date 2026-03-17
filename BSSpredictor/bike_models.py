# Ruida Guo; edsml-rg623

import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from xgboost import XGBRegressor

## Historical_Average
def historical_average_forecast(checkout_df, num_train, num_test):
    """
    Perform historical average forecasting based on day of the week and hour.

    This function calculates the historical average of bike checkouts(checkins) at each station,
    grouped by the day of the week and hour, using the training data. It then applies 
    these averages to the test data to generate predictions.

    Note:
    -----
    This function assumes that the dataset is split sequentially, with the training 
    set located at the beginning of the DataFrame and the test set at the end. 
    Ensure that `num_train` and `num_test` are specified accordingly to reflect this split.

    Parameters:
    -----------
    checkout_df : pandas.DataFrame
        A DataFrame containing the time series data of bike checkouts(checkins), where rows 
        represent time points (with a datetime index) and columns represent stations.
    
    num_train : int
        The number of rows to include in the training set, taken from the beginning 
        of the DataFrame.
    
    num_test : int
        The number of rows to include in the test set, taken from the end of the 
        DataFrame.

    Returns:
    --------
    predictions_df : pandas.DataFrame
        A DataFrame containing the predicted values for the test set, with the 
        same index and columns as `test_df`.
    
    test_df : pandas.DataFrame
        A DataFrame containing the actual values from the test set for comparison 
        with the predictions.
    """
    # Split the data into training and testing sets
    train_df = checkout_df.iloc[:num_train]
    test_df = checkout_df.iloc[-num_test:]
    predictions_df = pd.DataFrame(index=test_df.index, columns=test_df.columns)

    for station in train_df.columns:
        # Group by day of the week and hour, then calculate the mean for each group
        historical_avg = train_df.groupby([train_df.index.dayofweek, train_df.index.hour])[station].mean()

        # Apply the historical average to the test data
        for timestamp in test_df.index:
            day_of_week = timestamp.dayofweek  # Monday=0, Sunday=6
            hour = timestamp.hour
            predictions_df.at[timestamp, station] = historical_avg.loc[(day_of_week, hour)]

    return predictions_df, test_df


## XGBoost
def create_features_and_target(df, time_window):
    """
    Create feature and target arrays from the time series data.

    This function generates the features and targets used for training a model 
    from a time series DataFrame. The features consist of consecutive time windows 
    of data, and the target is the value immediately following each time window.

    Parameters:
    -----------
    df : pandas.DataFrame or pandas.Series
        The time series data from which features and targets are to be created. 
        This could be a DataFrame (for a single station) or a Series (for multiple stations).
    
    time_window : int
        The number of consecutive time steps to include in each feature vector.

    Returns:
    --------
    features : numpy.ndarray
        A 2D array where each row contains a sequence of `time_window` time steps 
        from the input data.
    
    targets : numpy.ndarray
        A 1D array containing the target values, each corresponding to the time step 
        immediately following the sequence in `features`.
    """
    features = []
    targets = []

    for i in range(time_window, len(df)):
        features.append(df.iloc[i-time_window:i])
        targets.append(df.iloc[i])

    return np.array(features), np.array(targets)

def xgboost_forecast(checkout_df, num_train, num_test, time_window=9):
    """
    Forecast future bike checkouts (checkins) using an XGBoost model based on historical data 
    and a sliding time window.

    This function trains an XGBoost model for each station's checkout (checkin) data, using 
    a specified time window of past observations as features. It then forecasts future values 
    and applies the model to the test set.

    Note:
    -----
    This function assumes that the dataset is split sequentially, with the training set located 
    at the beginning of the DataFrame and the test set at the end. Ensure that `num_train` and 
    `num_test` are specified accordingly to reflect this split.

    Parameters:
    -----------
    checkout_df : pandas.DataFrame
        A DataFrame containing the time series data of bike checkouts (checkins), where rows 
        represent time points (with a datetime index) and columns represent stations.
    
    num_train : int
        The number of rows to include in the training set, taken from the beginning 
        of the DataFrame.
    
    num_test : int
        The number of rows to include in the test set, taken from the end of the 
        DataFrame.

    time_window : int, optional
        The number of past time steps to use as features for forecasting. 
        Default is 9.

    Returns:
    --------
    predictions_df : pandas.DataFrame
        A DataFrame containing the predicted values for the test set, with the 
        same index and columns as `test_df`.
    
    test_df : pandas.DataFrame
        A DataFrame containing the actual values from the test set for comparison 
        with the predictions.
    """
    # Split the data into training and testing sets
    train_df = checkout_df.iloc[:num_train]
    test_df = checkout_df.iloc[-num_test:]

    # Initialize an empty DataFrame to store predictions
    predictions_df = pd.DataFrame(index=test_df.index, columns=checkout_df.columns)

    # Loop through each station (each column)
    for station in checkout_df.columns:
        # Extract the training data for the current station
        station_train_data = train_df[station]
        station_test_data = test_df[station]
        
        # Create features and targets for training
        X_train, y_train = create_features_and_target(station_train_data, time_window)

        # Initialize and fit XGBoost model
        model = XGBRegressor(objective='reg:squarederror')
        model.fit(X_train, y_train)

        # Get the initial time window data before the start of the testing set
        time_window_data = checkout_df[station].iloc[-time_window-num_test:-num_test]

        # Initialize list to store predictions for the current station
        station_predictions = []

        # Make predictions for each timestamp in the test set
        for timestamp in test_df.index:
            # Prepare the feature vector from the time window
            X_test = np.array([time_window_data])
            forecast = model.predict(X_test)[0]
            
            # Store the forecasted value in the predictions list
            station_predictions.append(forecast)
            
            # Update time window with the actual value from the test set
            actual_value = station_test_data.loc[timestamp]
            time_window_data = np.append(time_window_data[1:], actual_value)  # Update time window

        # Store predictions for the current station in the DataFrame
        predictions_df[station] = station_predictions

    # # Ensure all predicted values are non-negative
    # predictions_df = predictions_df.clip(lower=0)

    return predictions_df, test_df


## Graph Convolutional Networks with Long Short-Time Memory

class GCN_LSTM(nn.Module):
    """
    A PyTorch module that combines Graph Convolutional Networks (GCN) with Long Short-Term Memory (LSTM) 
    networks to model both spatial and temporal dependencies in graph-structured time series data.

    This model is designed to process input data that represents nodes in a graph, where each node has 
    time series data associated with it. The GCN is used to capture spatial dependencies between nodes 
    at each time step, while the LSTM models the temporal dependencies for each node across time steps.

    Parameters:
    -----------
    num_nodes : int
        The number of nodes in the graph.
    
    gcn_input_features : int, optional
        The number of input features for each node at each time step. Default is 2.
    
    gcn_out_features : int, optional
        The number of output features from the GCN layer. Default is 32.
    
    lstm_hidden_size : int, optional
        The number of hidden units in the LSTM layer. Default is 64.
    
    num_timesteps_output : int, optional
        The number of future time steps to predict. Default is 1.

    Methods:
    --------
    forward(batch):
        Defines the forward pass of the model. Takes a batch of graph-structured time series data 
        as input and returns the predicted values for each node.

    Returns:
    --------
    lstm_out : torch.Tensor
        The predicted values for each node in the graph, with shape 
        (batch_size, num_nodes, gcn_input_features).
    """
    def __init__(self, num_nodes, gcn_input_features=2, gcn_out_features=32, lstm_hidden_size=64, num_timesteps_output=1):
        super(GCN_LSTM, self).__init__()
        
        self.num_nodes = num_nodes
        self.num_timesteps_output = num_timesteps_output
        
        # Graph Convolution Layer
        self.gcn = GCNConv(gcn_input_features, gcn_out_features)  # Input feature is 1, output is gcn_out_features
        
        # LSTM Layer
        self.lstm = nn.LSTM(input_size=gcn_out_features, hidden_size=lstm_hidden_size, num_layers=1, batch_first=True)
        
        # Fully connected layer for the output
        self.fc = nn.Linear(lstm_hidden_size, gcn_input_features)
    
    def forward(self, batch):
        x = batch.x
        edge_index = batch.edge_index
        edge_weight = batch.edge_attr
        batch_size = batch.batch.max().item() + 1
        num_nodes = self.num_nodes
        num_timesteps = x.size(1)
        # num_features = x.size(-1)

        # Modelling spatial dependencies
        gcn_out = []

        for t in range(num_timesteps):
            # Apply GCN on each time step's data
            x_t = x[:, t, :]
            gcn_out_t = self.gcn(x_t, edge_index, edge_weight)
            gcn_out_t = gcn_out_t.view(batch_size, num_nodes, -1)  # Shape: (batch_size, num_nodes, gcn_out_features)
            gcn_out.append(gcn_out_t)

        gcn_out = torch.stack(gcn_out, dim=1)  # Shape: (batch_size, num_timesteps, num_nodes, gcn_out_features)

        # Modelling temporal dependencies
        lstm_out = []

        for node in range(num_nodes):
            node_gcn_out = gcn_out[:, :, node, :]  # Shape: (batch_size, num_timesteps, gcn_out_features)
            node_lstm_out, _ = self.lstm(node_gcn_out)  # Shape: (batch_size, num_timesteps, lstm_hidden_size)
            node_lstm_out = node_lstm_out[:, -1, :]  # Take the output of the last time step
            node_output = self.fc(node_lstm_out)  # Shape: (batch_size, gcn_input_features)
            lstm_out.append(node_output)

        lstm_out = torch.stack(lstm_out, dim=1)  # Shape: (batch_size, num_nodes, gcn_input_features)

        return lstm_out 


## Spatio-Temporal Graph Convolutional Networks

# Set a convention on input data tensor axes semantics
IDX_SPATIAL = 0
IDX_CHANNEL = 1
IDX_TEMPORAL = 2

class SpatioTemporal(torch.nn.Module):
    """
    A base class for spatio-temporal neural network layers.

    This class initializes the common attributes used by both temporal and 
    graph convolutional layers in spatio-temporal models.

    Parameters:
    -----------
    n_spatial : int
        The number of spatial dimensions (nodes) in the graph.
    
    n_temporal : int
        The number of temporal dimensions (time steps) in the time series data.
    
    channel_inputs : int
        The number of input channels/features for each node at each time step.
    
    channel_outputs : int
        The number of output channels/features after the layer processes the input.
    """
    def __init__(self, n_spatial, n_temporal, channel_inputs, channel_outputs):

        super(SpatioTemporal, self).__init__()

        self.n_spatial = n_spatial
        self.n_temporal = n_temporal

        self.channel_inputs = channel_inputs
        self.channel_outputs = channel_outputs

class TemporalConvLayer(SpatioTemporal):
    """
    A temporal convolutional layer for processing time series data in a spatio-temporal model.

    This layer applies a 1D convolution across the temporal dimension of the input data 
    for each node in the graph, followed by a Gated Linear Unit (GLU) activation function.

    Parameters:
    -----------
    n_spatial : int
        The number of spatial dimensions (nodes) in the graph.
    
    n_temporal : int
        The number of temporal dimensions (time steps) in the time series data.
    
    channel_inputs : int
        The number of input channels/features for each node at each time step.
    
    channel_outputs : int
        The number of output channels/features after the temporal convolution.
    
    time_convolution_length : int
        The size of the convolution kernel along the temporal dimension.
    """
    def __init__(self, n_spatial, n_temporal, channel_inputs, channel_outputs, time_convolution_length):

        super(TemporalConvLayer, self).__init__(n_spatial, n_temporal, channel_inputs, channel_outputs)

        self.one_d_conv_1 = torch.nn.Conv1d(in_channels=self.channel_inputs,
                                            out_channels=2 * self.channel_outputs,
                                            kernel_size=time_convolution_length,
                                            groups=1)

    def forward(self, x):
        tcn_out = []
        # Loop through each node in the spatial dimension
        for n, tensor_node in enumerate(x.split(1, dim=IDX_SPATIAL)):
            # Apply 1D convolution to the current node's data across the temporal dimension
            tcn_out_n = self.one_d_conv_1(tensor_node)
            # Apply the Gated Linear Unit (GLU) activation function to the convolved output
            tcn_out_n = F.glu(tcn_out_n, dim=1)
            tcn_out.append(tcn_out_n)

        return torch.cat(tcn_out, dim=IDX_SPATIAL)

class GraphConvLayer(SpatioTemporal):
    """
    A graph convolutional layer for processing spatial dependencies in a spatio-temporal model.

    This layer applies a Graph Convolutional Network (GCN) on the input features for each time step, 
    followed by a ReLU activation function.

    Parameters:
    -----------
    n_spatial : int
        The number of spatial dimensions (nodes) in the graph.
    
    n_temporal : int
        The number of temporal dimensions (time steps) in the time series data.
    
    channel_inputs : int
        The number of input channels/features for each node at each time step.
    
    channel_outputs : int
        The number of output channels/features after the graph convolution.
    """
    def __init__(self, n_spatial, n_temporal, channel_inputs, channel_outputs):

        super(GraphConvLayer, self).__init__(n_spatial, n_temporal, channel_inputs, channel_outputs)

        self.gcn = GCNConv(self.channel_inputs, self.channel_outputs)

    def forward(self, graph):
        x = graph.x
        gcn_out = []
        # Loop through each time step in the temporal dimension
        for t in range(x.shape[IDX_TEMPORAL]):
            # Extract the features for all nodes at the current time step
            x_t = x[:,:,t]
            gcn_out_t = self.gcn(x_t, graph.edge_index, graph.edge_attr)
            gcn_out_t = F.relu(gcn_out_t)
            gcn_out.append(gcn_out_t)

        return  torch.stack(gcn_out, dim=IDX_TEMPORAL)

class STGCN(torch.nn.Module):
    """
    A Spatio-Temporal Graph Convolutional Network (STGCN) for forecasting on graph-structured time series data.

    This model combines temporal convolutional layers with graph convolutional layers 
    to capture both spatial and temporal dependencies in the input data.

    Parameters:
    -----------
    n_spatial_dim : int
        The number of spatial dimensions (nodes) in the graph.
    
    n_temporal_dim : int
        The number of temporal dimensions (time steps) in the time series data.
    
    n_input_channels : int
        The number of input channels/features for each node at each time step.
    
    co_temporal : int, optional
        The number of output channels/features after the temporal convolution layers. Default is 64.
    
    co_spatial : int, optional
        The number of output channels/features after the graph convolution layers. Default is 16.
    
    time_conv_length : int, optional
        The size of the convolution kernel along the temporal dimension. Default is 3.

    Methods:
    --------
    forward(batch):
        Defines the forward pass of the model, processing the input graph-structured time series 
        data through a series of temporal and graph convolutional layers.

    _infer_batch_size(data_x):
        Infers the batch size from the input data based on the spatial dimension.
    
    _compute_layer_norm(data_x, norm_func):
        Applies layer normalization to the input data.
    """
    def __init__(self, n_spatial_dim, n_temporal_dim, n_input_channels, co_temporal=64, co_spatial=16, time_conv_length=3):

        super(STGCN, self).__init__()

        self.n_spatial = n_spatial_dim
        self.n_temporal = n_temporal_dim
        self.n_input_channels = n_input_channels
        self.co_temporal = co_temporal
        self.co_spatial = co_spatial

        self.permute_norm = (IDX_CHANNEL, IDX_SPATIAL, IDX_TEMPORAL)
        assert n_temporal_dim - 4 * time_conv_length + 4 == 1

        # First Spatio-Temporal Graph Convolutional Unit
        self.model_t_1a = TemporalConvLayer(n_spatial_dim, n_temporal_dim,
                                        channel_inputs=n_input_channels,
                                        channel_outputs=co_temporal,
                                        time_convolution_length=time_conv_length)
        
        self.model_s_1 = GraphConvLayer(n_spatial_dim, n_temporal_dim - time_conv_length + 1,
                                          channel_inputs=co_temporal,
                                          channel_outputs=co_spatial)
        
        self.model_t_1b = TemporalConvLayer(n_spatial_dim, n_temporal_dim - time_conv_length + 1,
                                        channel_inputs=co_spatial,
                                        channel_outputs=co_temporal,
                                        time_convolution_length=time_conv_length)
        
        self.layer_norm_1 = torch.nn.LayerNorm([n_spatial_dim, n_temporal_dim - 2 * time_conv_length + 2])

        # Second Spatio-Temporal Graph Convolutional Unit
        self.model_t_2a = TemporalConvLayer(n_spatial_dim, n_temporal_dim - 2 * time_conv_length + 2,
                                        channel_inputs=co_temporal,
                                        channel_outputs=co_temporal,
                                        time_convolution_length=time_conv_length)
        
        self.model_s_2 = GraphConvLayer(n_spatial_dim, n_temporal_dim - 3 * time_conv_length + 3,
                                          channel_inputs=co_temporal,
                                          channel_outputs=co_spatial)
        
        self.model_t_2b = TemporalConvLayer(n_spatial_dim, n_temporal_dim - 3 * time_conv_length + 3,
                                        channel_inputs=co_spatial,
                                        channel_outputs=co_temporal,
                                        time_convolution_length=time_conv_length)
        
        self.layer_norm_2 = torch.nn.LayerNorm([n_spatial_dim, n_temporal_dim - 4 * time_conv_length + 4])


        # Output Layer
        self.model_output = torch.nn.Sequential(torch.nn.Linear(in_features=n_spatial_dim * co_temporal,
                                                                out_features=n_spatial_dim * n_input_channels),
                                                torch.nn.ReLU(),
                                                torch.nn.Linear(in_features=n_spatial_dim * n_input_channels,
                                                                out_features=n_spatial_dim * n_input_channels))

    def forward(self, batch):

        data_step_0 = batch
        edge_index = batch.edge_index
        edge_weight = batch.edge_attr
        self.n_graphs_in_batch = self._infer_batch_size(data_step_0.x)

        # First Spatio-Temporal Graph Convolutional Unit
        data_step_0_x = data_step_0.x
        data_step_1_x = self.model_t_1a(data_step_0_x)
        data_step_1 = Data(data_step_1_x, edge_index, edge_weight)
        data_step_2_x = self.model_s_1(data_step_1)
        data_step_3_x = self.model_t_1b(data_step_2_x)
        data_step_3_x = self._compute_layer_norm(data_step_3_x, self.layer_norm_1)

        # Second Spatio-Temporal Graph Convolutional Unit
        data_step_4_x = self.model_t_2a(data_step_3_x)
        data_step_4 = Data(data_step_4_x, edge_index, edge_weight)
        data_step_5_x = self.model_s_2(data_step_4)
        data_step_6_x = self.model_t_2b(data_step_5_x)
        data_step_6_x = self._compute_layer_norm(data_step_6_x, self.layer_norm_2)

        data_out_reshape = data_step_6_x.reshape(self.n_graphs_in_batch, self.n_spatial * self.co_temporal)
        data_output_x = self.model_output(data_out_reshape)
        data_output_x = data_output_x.reshape(self.n_graphs_in_batch * self.n_spatial, self.n_input_channels)

        return Data(y=data_output_x, edge_index=edge_index, edge_attr=edge_weight)

    def _infer_batch_size(self, data_x):
        if data_x.shape[IDX_SPATIAL] % self.n_spatial == 0:
            n_batches = data_x.shape[IDX_SPATIAL] // self.n_spatial
        else:
            raise RuntimeError('The value {} in spatial dimension not equals to (batch_size * num of nodes)'.format(self.n_spatial))

        return n_batches

    def _compute_layer_norm(self, data_x, norm_func):
        ret = []
        for k_batch in range(self.n_graphs_in_batch):
            # Narrow down the data to the current graph based on the spatial dimension
            data_x_pergraph = data_x.narrow(IDX_SPATIAL, k_batch * self.n_spatial, self.n_spatial)
            data_x_pergraph_norm = norm_func(data_x_pergraph.permute(self.permute_norm)).permute(self.permute_norm)
            ret.append(data_x_pergraph_norm)

        return torch.cat(ret)
    
