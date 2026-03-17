# Ruida Guo; edsml-rg623

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import dense_to_sparse

from math import radians
from sklearn.metrics.pairwise import haversine_distances

def generate_dummy_graph(matrix_shape):
    """
    Generate a dummy graph with a self-loop at each node.

    This function creates an adjacency matrix of the specified size, where
    each node is connected to itself (a self-loop). It then converts this 
    adjacency matrix to the edge index and edge weight format used by 
    PyTorch Geometric and returns these along with the original adjacency matrix.

    Parameters:
    -----------
    matrix_shape : int
        The size of the square adjacency matrix to be created. This represents
        the number of nodes in the graph.

    Returns:
    --------
    adj_matrix : torch.Tensor
        A square adjacency matrix of shape `(matrix_shape, matrix_shape)` with 
        ones on the diagonal representing self-loops.
    
    edge_index : torch.Tensor
        The edge index tensor in PyTorch Geometric format, representing the 
        edges of the graph in COO format (coordinate list).
    
    edge_weight : torch.Tensor
        A tensor containing the edge weights, which correspond to the edges 
        in the edge index.
    """
    adj_matrix = np.eye(matrix_shape)

    # Convert adjacency matrix to edge index and Create PyTorch Geometric Data object
    adj_matrix = torch.tensor(adj_matrix, dtype=torch.float)
    edge_index, edge_weight = dense_to_sparse(adj_matrix)

    return adj_matrix, edge_index, edge_weight

def generate_distance_graph(stations_df, distance_threshold=3, normalised=True):
    """
    Generate a distance-based graph from a DataFrame of station coordinates.

    This function creates an adjacency matrix based on the inverse of the distances 
    between stations, with an optional distance threshold to control sparsity. 
    The adjacency matrix can be normalized, and it includes self-loops.

    Parameters:
    -----------
    stations_df : pandas.DataFrame
        A DataFrame containing station information, with at least 'lat' and 'lon' 
        columns representing the latitude and longitude of each station.
    
    distance_threshold : float, optional
        The maximum distance (in kilometers) for which edges are retained. 
        Stations farther apart than this threshold will not be connected. 
        Default is 3 kilometers.
    
    normalised : bool, optional
        Whether to normalize the adjacency matrix so that the sum of the weights 
        of the edges connected to each node is 1. Default is True.

    Returns:
    --------
    adj_matrix : torch.Tensor
        A tensor representing the adjacency matrix of the graph, including self-loops.
    
    edge_index : torch.Tensor
        The edge index tensor in PyTorch Geometric format, representing the 
        edges of the graph in COO format (coordinate list).
    
    edge_weight : torch.Tensor
        A tensor containing the edge weights, corresponding to the edges 
        in the edge index.
    """
    # Calculate inverse distance weights
    stations_df['lat_rad'] = stations_df['lat'].apply(radians)
    stations_df['lon_rad'] = stations_df['lon'].apply(radians)
    coords = stations_df[['lat_rad', 'lon_rad']].values
    dist_matrix = haversine_distances(coords) * 6371000 / 1000  # Convert to kilometers
    epsilon = 1e-5  # To avoid division by zero
    inv_dist_matrix = 1 / (dist_matrix + epsilon)

    # Apply the distance threshold to make the matrix sparse
    inv_dist_matrix[dist_matrix > distance_threshold] = 0

    # Normalisation(notice self-loops)
    np.fill_diagonal(inv_dist_matrix, 0)
    
    if normalised:
        row_sums = inv_dist_matrix.sum(axis=1, keepdims=True)  # remember keepdims=True!
        row_sums[row_sums == 0] = 1
        proportion_matrix = inv_dist_matrix / row_sums
        adj_matrix = proportion_matrix + np.eye(inv_dist_matrix.shape[0])
    else:
        adj_matrix = inv_dist_matrix + np.eye(inv_dist_matrix.shape[0])

    # Convert adjacency matrix to edge index and create PyTorch Geometric Data object
    adj_matrix = torch.tensor(adj_matrix, dtype=torch.float)
    edge_index, edge_weight = dense_to_sparse(adj_matrix)

    return adj_matrix, edge_index, edge_weight

def generate_correlation_graph(checkout_df, correlation_threshold=0.5, normalised=True):
    """
    Generate a correlation-based graph from a DataFrame of features.

    This function creates an adjacency matrix based on the correlation between 
    features in the DataFrame. Correlations below a specified threshold are set 
    to zero to sparsify the matrix. The adjacency matrix can be normalized and 
    includes self-loops.

    Parameters:
    -----------
    checkout_df : pandas.DataFrame
        A DataFrame containing features for which the correlation matrix will 
        be calculated.
    
    correlation_threshold : float, optional
        The minimum correlation value required for an edge to exist between 
        two nodes. Correlations below this threshold are set to zero. 
        Default is 0.5.
    
    normalised : bool, optional
        Whether to normalize the adjacency matrix so that the sum of the weights 
        of the edges connected to each node is 1. Default is True.

    Returns:
    --------
    adj_matrix : torch.Tensor
        A tensor representing the adjacency matrix of the graph, including self-loops.
    
    edge_index : torch.Tensor
        The edge index tensor in PyTorch Geometric format, representing the 
        edges of the graph in COO format (coordinate list).
    
    edge_weight : torch.Tensor
        A tensor containing the edge weights, corresponding to the edges 
        in the edge index.
    """
    correlation_matrix = checkout_df.corr().values

    # Apply the correlation threshold to make the matrix sparse
    correlation_matrix[correlation_matrix < correlation_threshold] = 0

    # Normalisation(notice self-loops)
    np.fill_diagonal(correlation_matrix, 0)

    if normalised:
        row_sums = correlation_matrix.sum(axis=1, keepdims=True) # remember keepdims=True!
        row_sums[row_sums == 0] = 1
        proportion_matrix = correlation_matrix / row_sums
        adj_matrix = proportion_matrix + np.eye(correlation_matrix.shape[0])
    else:
        adj_matrix = correlation_matrix + np.eye(correlation_matrix.shape[0])

    # Convert adjacency matrix to edge index and Create PyTorch Geometric Data object
    adj_matrix = torch.tensor(adj_matrix, dtype=torch.float)
    edge_index, edge_weight = dense_to_sparse(adj_matrix)

    return adj_matrix, edge_index, edge_weight

def generate_interaction_graph(records_df, stations_df, interaction_threshold=100, normalised=True):
    """
    Generate an interaction-based graph from cycling records data.

    This function creates an adjacency matrix based on the number of interactions 
    (rides) between different stations. Interactions below a specified threshold 
    are set to zero to sparsify the matrix. The adjacency matrix can be normalized 
    and includes self-loops.

    Parameters:
    -----------
    records_df : pandas.DataFrame
        A DataFrame containing the original cycling records, with at least 
        'StartStation Name' and 'EndStation Name' columns.
    
    stations_df : pandas.DataFrame
        A DataFrame containing station information, with a 'name2019' column 
        representing the station names.
    
    interaction_threshold : int, optional
        The minimum number of interactions (rides) required for an edge to exist 
        between two stations. Interactions below this threshold are set to zero. 
        Default is 100.
    
    normalised : bool, optional
        Whether to normalize the adjacency matrix so that the sum of the weights 
        of the edges connected to each node is 1. Default is True.

    Returns:
    --------
    adj_matrix : torch.Tensor
        A tensor representing the adjacency matrix of the graph, including self-loops.
    
    edge_index : torch.Tensor
        The edge index tensor in PyTorch Geometric format, representing the 
        edges of the graph in COO format (coordinate list).
    
    edge_weight : torch.Tensor
        A tensor containing the edge weights, corresponding to the edges 
        in the edge index.
    """
    filtered_df = records_df[
        (records_df['StartStation Name'].isin(stations_df['name2019'])) & 
        (records_df['EndStation Name'].isin(stations_df['name2019']))
    ]

    stations = stations_df['name2019'].tolist()
    station_matrix = pd.DataFrame(0, index=stations, columns=stations)

    filtered_df['station_pair'] = filtered_df.apply(
        lambda row: tuple(sorted([row['StartStation Name'], row['EndStation Name']])), axis=1
    )

    station_pair_counts = filtered_df['station_pair'].value_counts().reset_index()
    station_pair_counts.columns = ['station_pair', 'count']

    for _, row in station_pair_counts.iterrows():
        station1, station2 = row['station_pair']
        station_matrix.loc[station1, station2] = row['count']
        station_matrix.loc[station2, station1] = row['count'] 

    # Apply the distance threshold to make the matrix sparse
    station_matrix[station_matrix < interaction_threshold] = 0
    station_matrix = station_matrix.values

    # Normalisation
    np.fill_diagonal(station_matrix, 0)

    if normalised:
        row_sums = station_matrix.sum(axis=1, keepdims=True) # remember keepdims=True!
        row_sums[row_sums == 0] = 1
        proportion_matrix = station_matrix / row_sums
        adj_matrix = proportion_matrix + np.eye(station_matrix.shape[0])
    else:
        adj_matrix = station_matrix + np.eye(station_matrix.shape[0])

    # Convert adjacency matrix to edge index and create PyTorch Geometric Data object
    adj_matrix = torch.tensor(adj_matrix, dtype=torch.float)
    edge_index, edge_weight = dense_to_sparse(adj_matrix)

    return adj_matrix, edge_index, edge_weight
