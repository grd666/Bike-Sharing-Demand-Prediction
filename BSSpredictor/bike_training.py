# Ruida Guo; edsml-rg623

from tqdm import tqdm
from livelossplot import PlotLosses
import torch

from .bike_dataset import robust_inverse_transform


def train_inverse(model, criterion, optimizer, device, train_loader, val_loader, median, iqr, epochs, model_type):
    """
    Train the model with inverse scaling applied after each training and validation step.

    Parameters:
    -----------
    model : torch.nn.Module
        The neural network model to be trained.
    
    criterion : torch.nn.Module
        The loss function used for training.
    
    optimizer : torch.optim.Optimizer
        The optimizer used to update model parameters.
    
    device : torch.device
        The device (CPU or GPU) on which the model and data will be processed.
    
    train_loader : torch.utils.data.DataLoader
        DataLoader for the training dataset.
    
    val_loader : torch.utils.data.DataLoader
        DataLoader for the validation dataset.
    
    median : float
        The median used for robust scaling, to be inverted during training.
    
    iqr : float
        The interquartile range used for robust scaling, to be inverted during training.
    
    epochs : int
        The number of epochs to train the model.
    
    model_type : str
        The type of model being trained, either 'gcn_lstm' or 'stgcn'.

    Returns:
    --------
    None
    """
    # Initialize live plot with a single figure
    liveloss = PlotLosses(groups={'loss': ['train_loss', 'val_loss']})

    for epoch in range(epochs):
        logs = {}
        
        # Training phase
        model.train()
        train_loss_original = 0
        for batch in tqdm(train_loader, desc=f'Training Epoch {epoch + 1}/{epochs}'):
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)

            if model_type == 'gcn_lstm':
                # Reshape batch.y to match the shape of output
                batch_size = batch.batch.max().item() + 1
                y = batch.y.view(batch_size, model.num_nodes, -1)
            elif model_type == 'stgcn':
                output = output.y
                y = batch.y
            else:
                print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                return None
            
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            # Apply inverse transform to output and y
            output = robust_inverse_transform(output.detach().cpu().numpy(), median, iqr)
            output = torch.tensor(output, dtype=torch.float, device=device)
            y = robust_inverse_transform(y.cpu().numpy(), median, iqr)
            y = torch.tensor(y, dtype=torch.float, device=device)

            # Calculate loss
            loss_original = criterion(output, y)
            train_loss_original += loss_original.item()

        train_loss_original /= len(train_loader)
        logs['train_loss'] = train_loss_original


        # Validation phase
        model.eval()
        val_loss_original = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Validation Epoch {epoch + 1}/{epochs}'):
                batch = batch.to(device)
                output = model(batch)

                if model_type == 'gcn_lstm':
                    # Reshape batch.y to match the shape of output
                    batch_size = batch.batch.max().item() + 1
                    y = batch.y.view(batch_size, model.num_nodes, -1)
                elif model_type == 'stgcn':
                    output = output.y
                    y = batch.y
                else:
                    print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                    return None

                # Apply inverse transform to output and y
                output = robust_inverse_transform(output.cpu().numpy(), median, iqr)
                output = torch.tensor(output, dtype=torch.float, device=device)
                y = robust_inverse_transform(y.cpu().numpy(), median, iqr)
                y = torch.tensor(y, dtype=torch.float, device=device)

                loss_original = criterion(output, y)
                val_loss_original += loss_original.item()

        val_loss_original /= len(val_loader)
        logs['val_loss'] = val_loss_original

        # Update live plot
        liveloss.update(logs)
        liveloss.send()
        
        print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss_original:.4f}, Val Loss: {val_loss_original:.4f}')
        
def test_inverse(model, criterion, device, test_loader, median, iqr, model_type):
    """
    Evaluate the model on the test dataset with inverse scaling applied.

    Parameters:
    -----------
    model : torch.nn.Module
        The trained neural network model to be evaluated.
    
    criterion : torch.nn.Module
        The loss function used for evaluation.
    
    device : torch.device
        The device (CPU or GPU) on which the model and data will be processed.
    
    test_loader : torch.utils.data.DataLoader
        DataLoader for the test dataset.
    
    median : float
        The median used for robust scaling, to be inverted during evaluation.
    
    iqr : float
        The interquartile range used for robust scaling, to be inverted during evaluation.
    
    model_type : str
        The type of model being evaluated, either 'gcn_lstm' or 'stgcn'.

    Returns:
    --------
    None
    """
    model.eval()
    test_loss_original = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            output = model(batch)

            if model_type == 'gcn_lstm':
                # Reshape batch.y to match the shape of output
                batch_size = batch.batch.max().item() + 1
                y = batch.y.view(batch_size, model.num_nodes, -1)
            elif model_type == 'stgcn':
                output = output.y
                y = batch.y
            else:
                print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                return None

            # Apply inverse transform to output and y
            output = robust_inverse_transform(output.cpu().numpy(), median, iqr)
            output = torch.tensor(output, dtype=torch.float, device=device)
            y = robust_inverse_transform(y.cpu().numpy(), median, iqr)
            y = torch.tensor(y, dtype=torch.float, device=device)

            # Calculate loss
            loss_original = criterion(output, y)
            test_loss_original += loss_original.item()
    
    test_loss_original /= len(test_loader)
    print(f'Test Loss: {test_loss_original:.4f}')

def train(model, criterion, optimizer, device, train_loader, val_loader, epochs, model_type):
    """
    Train the model without applying inverse scaling to the outputs and targets.
    """
    # Initialize live plot with a single figure
    liveloss = PlotLosses(groups={'loss': ['train_loss', 'val_loss']})

    for epoch in range(epochs):
        logs = {}
        
        # Training phase
        model.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f'Training Epoch {epoch + 1}/{epochs}'):
            batch = batch.to(device)
            optimizer.zero_grad()
            output = model(batch)

            if model_type == 'gcn_lstm':
                # Reshape batch.y to match the shape of output
                batch_size = batch.batch.max().item() + 1
                y = batch.y.view(batch_size, model.num_nodes, -1)
            elif model_type == 'stgcn':
                output = output.y
                y = batch.y
            else:
                print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                return None

            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        logs['train_loss'] = train_loss

        # Validation phase
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Validation Epoch {epoch + 1}/{epochs}'):
                batch = batch.to(device)
                output = model(batch)

                if model_type == 'gcn_lstm':
                    # Reshape batch.y to match the shape of output
                    batch_size = batch.batch.max().item() + 1
                    y = batch.y.view(batch_size, model.num_nodes, -1)
                elif model_type == 'stgcn':
                    output = output.y
                    y = batch.y
                else:
                    print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                    return None

                loss = criterion(output, y)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        logs['val_loss'] = val_loss

        # Update live plot
        liveloss.update(logs)
        liveloss.send()
        
        print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
def test(model, criterion, device, test_loader, model_type):
    """
    Evaluate the model on the test dataset without applying inverse scaling.
    """
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            output = model(batch)

            if model_type == 'gcn_lstm':
                # Reshape batch.y to match the shape of output
                batch_size = batch.batch.max().item() + 1
                y = batch.y.view(batch_size, model.num_nodes, -1)
            elif model_type == 'stgcn':
                output = output.y
                y = batch.y
            else:
                print("Check the model type, only 'gcn_lstm' and 'stgcn' is allowed now.")    
                return None

            loss = criterion(output, y)
            test_loss += loss.item()
    
    test_loss /= len(test_loader)
    print(f'Test Loss: {test_loss:.4f}')

def save_model(model, path='model.pth'):
    """
    Save the model's state dictionary to a file.

    Parameters:
    -----------
    model : torch.nn.Module
        The PyTorch model to be saved.
    
    path : str, optional
        The file path where the model's state dictionary will be saved.
        Default is 'model.pth'.

    Returns:
    --------
    None
    """
    torch.save(model.state_dict(), path)
    print(f'Model saved to {path}')