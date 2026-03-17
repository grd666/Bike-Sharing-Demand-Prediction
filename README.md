
# Demand Prediction for the Santander Bike-Sharing System Using STGCN

Urban transportation faces ongoing challenges, with a growing emphasis on sustainable travel options leading to the rise of bike-sharing systems (BSS) as a popular solution. However, BSS operations often encounter issues related to bike imbalances across stations, necessitating effective rebalancing strategies. Accurate demand prediction is essential for optimising these systems, ensuring bike availability, and enhancing user satisfaction.

In our study, we utilised Spatio-Temporal Graph Convolutional Networks (STGCN) alongside several baseline models to predict station-level bike demand within the London Santander BSS. By constructing a dataset from the 200 busiest stations in 2019, we demonstrated that the STGCN model effectively captures spatiotemporal dependencies, outperforming other models, particularly in predicting check-ins and morning rush hour demand.

As part of this study, we developed the `BSSpredictor` package, a comprehensive tool designed to facilitate bike-sharing demand prediction. This package integrates the models and methodologies explored in our study, providing a basic framework for further research and practical application in BSS demand prediction.


## Getting started

To set up the environment and install the package, follow these steps:

### Step 1: Create Conda Environment

1. Open the terminal (or Anaconda Prompt for Windows).

2. Run the following command to create a new Conda environment named `bikedemand` (whatever you like) with Python version 3.10 or higher:
   ```sh
   conda create -n bikedemand python=3.10
   ```

3. Activate the newly created environment:
   ```sh
   conda activate bikedemand
   ```

### Step 2: Install the Package

1. Make sure you are in the directory containing the `setup.py` file.

2. Run the following command to install the package:
   ```sh
   pip install .
   ```

### Step 3: Verify Installation

1. Enter the Python interpreter by typing `python` in the terminal.

2. Try importing your package to ensure it was installed successfully:
   ```python
   import BSSpredictor
   ```

3. If the import completes without errors, your package has been successfully installed and is ready to use.


## Modules Overview

### 1. `bike_dataset`

The `bike_dataset` module is responsible for handling and processing the bike-sharing data. The module includes functions to transform raw cycling record data into time series datasets that are directly usable by machine learning models.

### 2. `graph_generation`

The `graph_generation` module focuses on constructing graph-based representations of the bike-sharing system. This module creates adjacency matrices that model the spatial relationships between stations. 

### 3. `bike_models`

The `bike_models` module contains the core predictive models used in the study.

### 4. `bike_training`

The `bike_training` module provides the training routines and utilities for model optimization. It includes functions for training models, evaluating their performance, and saving the trained models for future use.

### 5. `result_analysis`

The `result_analysis` module offers tools for analysing and visualising the results of the demand predictions. 

For more detailed usage instructions and specific examples, please refer to the handbook.



## Data and Trained Models

### Data

- **`checkin_data_selected_stations_t200.csv` & `checkout_data_selected_stations_t200.csv`**: These are the core datasets used in our experiments, containing time series data for the 200 busiest stations in 2019. The data is recorded at hourly intervals, with the index representing timestamps and columns representing different stations. The complete data preparation process can be found in the `data_preparation.ipynb` notebook in the `notebooks` folder.

- **`checkin_data_all_stations.csv` & `checkout_data_all_stations.csv`**: These datasets include time series data for all stations, allowing for further research and analysis beyond the top 200 stations.

- **`combined_2019TripData.csv`**: This file contains the complete raw cycling record data for 2019. Due to its large size, it is provided via a Google Drive link（https://drive.google.com/file/d/1KI2xokDJ3zJSFLwBiYMbkzRqBH-MRM8G/view?usp=sharing）. This data is essential for conducting exploratory data analysis (EDA) and generating the interaction graph. Additionally, a version with calculated ride distances, `combined_2019TripData_distance.csv`, is used specifically in `EDA_2.ipynb`.

- **`selected_stations_t200.csv`**: This file contains location data for the 200 stations used in our experiments, which is necessary for generating distance-based graphs.

- **`StationLoc2019.csv`**: This file contains location data for all stations, providing a broader dataset for distance graph generation and other spatial analyses.

### Trained Models

We also provide three pre-trained models that have shown the best performance across various network types. These models can be loaded directly, saving time and resources by bypassing the need for retraining. Detailed instructions on how to use these models are provided in the handbook.
