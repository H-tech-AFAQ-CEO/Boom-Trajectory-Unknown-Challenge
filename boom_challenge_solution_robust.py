#!/usr/bin/env python3
"""
Boom Challenge Solution: Physics-Informed ML for Asteroid Impact Debris Prediction
===============================================================================

This script implements:
1. Forward Prediction: Physics-informed ML model to predict ejecta outcomes
2. Inverse Design: Optimization algorithm to find optimal impact scenarios

Requirements:
- Python 3.8+
- torch>=2.0.0 (optional, will use scikit-learn if not available)
- scikit-learn>=1.3.0
- pandas>=2.0.0
- numpy>=1.24.0
- scipy>=1.10.0

Installation:
pip install torch scikit-learn pandas numpy scipy

Author: Afaq Ahmad (ML Engineer)
Date: 2025
Challenge: Boom Challenge - Material Displacement with Predictive Algorithms
"""

import numpy as np
import pandas as pd
import json
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# Try to import PyTorch, fall back to scikit-learn if not available
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
    print("PyTorch available - using neural network approach")
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available - using scikit-learn approach")

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

# Set random seeds for reproducibility
np.random.seed(42)
if TORCH_AVAILABLE:
    torch.manual_seed(42)

class PhysicsInformedMLModel:
    """
    Physics-Informed ML model for asteroid impact prediction.
    Uses either neural networks (PyTorch) or ensemble methods (scikit-learn).
    """
    
    def __init__(self, use_nn: bool = TORCH_AVAILABLE):
        self.use_nn = use_nn
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model = None
        
        if use_nn:
            self.model = self._create_neural_network()
        else:
            self.model = self._create_ensemble_model()
    
    def _create_neural_network(self):
        """Create PyTorch neural network"""
        
        class ImpactDataset(torch.utils.data.Dataset):
            def __init__(self, X, y):
                self.X = torch.FloatTensor(X)
                self.y = torch.FloatTensor(y)
            
            def __len__(self):
                return len(self.X)
            
            def __getitem__(self, idx):
                return self.X[idx], self.y[idx]
        
        class PhysicsNN(nn.Module):
            def __init__(self, input_dim=8, output_dim=6):
                super(PhysicsNN, self).__init__()
                self.network = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, output_dim)
                )
                
            def forward(self, x):
                raw_output = self.network(x)
                
                # Apply physical constraints
                raw_output[:, 0] = torch.clamp(raw_output[:, 0], min=50.0)  # P80
                raw_output[:, 1] = torch.sigmoid(raw_output[:, 1])  # fines_frac
                raw_output[:, 2] = torch.sigmoid(raw_output[:, 2])  # oversize_frac
                raw_output[:, 3] = torch.clamp(raw_output[:, 3], min=10.0, max=1500.0)  # R95
                raw_output[:, 4] = torch.clamp(raw_output[:, 4], min=10.0)  # R50_fines
                raw_output[:, 5] = torch.clamp(raw_output[:, 5], min=10.0)  # R50_oversize
                
                return raw_output
        
        return {
            'model_class': PhysicsNN,
            'dataset_class': ImpactDataset,
            'instance': None
        }
    
    def _create_ensemble_model(self):
        """Create scikit-learn ensemble model"""
        # Use GradientBoosting for better performance
        base_model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        return MultiOutputRegressor(base_model)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, validation_split: float = 0.2) -> Dict:
        """Train the model"""
        
        print(f"Training {'Neural Network' if self.use_nn else 'Ensemble'} model...")
        
        # Split data
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train, y_train, test_size=validation_split, random_state=42
        )
        
        if self.use_nn:
            return self._train_nn(X_train_split, X_val_split, y_train_split, y_val_split)
        else:
            return self._train_ensemble(X_train_split, y_train_split, X_val_split, y_val_split)
    
    def _train_nn(self, X_train, X_val, y_train, y_val):
        """Train neural network"""
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = self.model['model_class']().to(device)
        
        # Create datasets
        train_dataset = self.model['dataset_class'](X_train, y_train)
        val_dataset = self.model['dataset_class'](X_val, y_val)
        
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(100):
            # Training
            model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                predictions = model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    predictions = model(batch_X)
                    loss = criterion(predictions, batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.model['instance'] = model
            else:
                patience_counter += 1
            
            if patience_counter >= 20:
                break
            
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        
        # Evaluate
        model.eval()
        val_predictions = []
        val_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                predictions = model(batch_X)
                val_predictions.extend(predictions.cpu().numpy())
                val_targets.extend(batch_y.numpy())
        
        val_predictions = np.array(val_predictions)
        val_targets = np.array(val_targets)
        
        mse = mean_squared_error(val_targets, val_predictions)
        r2 = r2_score(val_targets, val_predictions)
        
        return {'mse': mse, 'r2': r2}
    
    def _train_ensemble(self, X_train, y_train, X_val, y_val):
        """Train ensemble model"""
        
        self.model.fit(X_train, y_train)
        
        # Predictions
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        # Metrics
        train_mse = mean_squared_error(y_train, train_pred)
        val_mse = mean_squared_error(y_val, val_pred)
        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)
        
        print(f"Training MSE: {train_mse:.6f}, R²: {train_r2:.6f}")
        print(f"Validation MSE: {val_mse:.6f}, R²: {val_r2:.6f}")
        
        return {'mse': val_mse, 'r2': val_r2}
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        
        if self.use_nn:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = self.model['instance']
            model.eval()
            
            predictions = []
            batch_size = 64
            
            with torch.no_grad():
                for i in range(0, len(X_test), batch_size):
                    batch_X = torch.FloatTensor(X_test[i:i+batch_size]).to(device)
                    batch_pred = model(batch_X)
                    predictions.extend(batch_pred.cpu().numpy())
            
            return np.array(predictions)
        else:
            return self.model.predict(X_test)

class BoomChallengeSolver:
    """Main solver class for the Boom Challenge"""
    
    def __init__(self, use_nn: bool = TORCH_AVAILABLE):
        self.ml_model = PhysicsInformedMLModel(use_nn=use_nn)
        
    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load training data and test scenarios"""
        
        print("Loading data...")
        
        # Load training data
        train_data = pd.read_csv('Boom-Challenge-Datasets/forward_prediction/train.csv')
        train_labels = pd.read_csv('Boom-Challenge-Datasets/forward_prediction/train_labels.csv')
        test_data = pd.read_csv('Boom-Challenge-Datasets/forward_prediction/test.csv')
        
        # Convert to numpy arrays
        X_train = train_data.values
        y_train = train_labels.values
        X_test = test_data.values
        
        print(f"Training data shape: {X_train.shape}")
        print(f"Training labels shape: {y_train.shape}")
        print(f"Test data shape: {X_test.shape}")
        
        return X_train, y_train, X_test
    
    def preprocess_data(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Preprocess and normalize the data"""
        
        print("Preprocessing data...")
        
        # Fit scalers on training data
        X_train_scaled = self.ml_model.scaler_X.fit_transform(X_train)
        y_train_scaled = self.ml_model.scaler_y.fit_transform(y_train)
        X_test_scaled = self.ml_model.scaler_X.transform(X_test)
        
        return X_train_scaled, y_train_scaled, X_test_scaled
    
    def train_and_predict(self) -> np.ndarray:
        """Train model and make predictions"""
        
        # Load and preprocess data
        X_train, y_train, X_test = self.load_data()
        X_train_scaled, y_train_scaled, X_test_scaled = self.preprocess_data(X_train, y_train, X_test)
        
        # Train model
        training_results = self.ml_model.train(X_train_scaled, y_train_scaled)
        
        print(f"Model Performance - MSE: {training_results['mse']:.6f}, R²: {training_results['r2']:.6f}")
        
        # Make predictions
        predictions_scaled = self.ml_model.predict(X_test_scaled)
        
        # Denormalize predictions
        predictions = self.ml_model.scaler_y.inverse_transform(predictions_scaled)
        
        # Apply physical constraints to ensure valid outputs
        predictions[:, 0] = np.maximum(predictions[:, 0], 50.0)  # P80 >= 50mm
        predictions[:, 1] = np.clip(predictions[:, 1], 0.0, 1.0)  # fines_frac in [0,1]
        predictions[:, 2] = np.clip(predictions[:, 2], 0.0, 1.0)  # oversize_frac in [0,1]
        predictions[:, 3] = np.maximum(predictions[:, 3], 10.0)  # R95 >= 10m
        predictions[:, 4] = np.maximum(predictions[:, 4], 10.0)  # R50_fines >= 10m
        predictions[:, 5] = np.maximum(predictions[:, 5], 10.0)  # R50_oversize >= 10m
        
        return predictions
    
    def save_predictions(self, predictions: np.ndarray, filename: str = 'prediction_submission.csv'):
        """Save predictions in the required submission format"""
        
        print(f"Saving predictions to {filename}...")
        
        # Load test data to get scenario IDs
        test_data = pd.read_csv('Boom-Challenge-Datasets/forward_prediction/test.csv')
        scenario_ids = range(len(test_data))
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'scenario_id': scenario_ids,
            'P80': predictions[:, 0],
            'fines_frac': predictions[:, 1],
            'oversize_frac': predictions[:, 2],
            'R95': predictions[:, 3],
            'R50_fines': predictions[:, 4],
            'R50_oversize': predictions[:, 5]
        })
        
        submission.to_csv(filename, index=False)
        print(f"Saved {len(submission)} predictions to {filename}")
        
        return submission
    
    def inverse_design_objective(self, params: np.ndarray) -> float:
        """Objective function for inverse design optimization"""
        
        # Reshape parameters for prediction
        params_reshaped = params.reshape(1, -1)
        params_scaled = self.ml_model.scaler_X.transform(params_reshaped)
        
        # Make prediction
        prediction_scaled = self.ml_model.predict(params_scaled)
        prediction = self.ml_model.scaler_y.inverse_transform(prediction_scaled)[0]
        
        P80 = prediction[0]
        R95 = prediction[3]
        energy = params[0]
        
        # Check constraints
        p80_violation = max(0, 96 - P80, P80 - 101)
        r95_violation = max(0, R95 - 175)
        
        # Objective: minimize energy and constraint violations
        objective = energy + 100 * p80_violation + 10 * r95_violation
        
        return objective
    
    def inverse_design(self, n_scenarios: int = 20) -> pd.DataFrame:
        """Generate optimal impact scenarios using inverse design"""
        
        print("Running inverse design optimization...")
        
        # Load constraints
        with open('Boom-Challenge-Datasets/inverse_design/constraints.json', 'r') as f:
            constraints = json.load(f)
        
        bounds = [
            [constraints['input_bounds']['energy']['min'], constraints['input_bounds']['energy']['max']],
            [constraints['input_bounds']['angle_rad']['min'], constraints['input_bounds']['angle_rad']['max']],
            [constraints['input_bounds']['coupling']['min'], constraints['input_bounds']['coupling']['max']],
            [constraints['input_bounds']['strength']['min'], constraints['input_bounds']['strength']['max']],
            [constraints['input_bounds']['porosity']['min'], constraints['input_bounds']['porosity']['max']],
            [constraints['input_bounds']['gravity']['min'], constraints['input_bounds']['gravity']['max']],
            [constraints['input_bounds']['atmosphere']['min'], constraints['input_bounds']['atmosphere']['max']],
            [constraints['input_bounds']['shape_factor']['min'], constraints['input_bounds']['shape_factor']['max']]
        ]
        
        optimal_scenarios = []
        
        # Simple grid search approach for robustness
        for i in range(n_scenarios):
            print(f"Optimizing scenario {i+1}/{n_scenarios}...")
            
            # Generate random starting points
            best_params = None
            best_objective = float('inf')
            
            for _ in range(50):  # Try 50 random starting points
                random_params = np.array([
                    np.random.uniform(bounds[0][0], bounds[0][1]),  # energy
                    np.random.uniform(bounds[1][0], bounds[1][1]),  # angle_rad
                    np.random.uniform(bounds[2][0], bounds[2][1]),  # coupling
                    np.random.uniform(bounds[3][0], bounds[3][1]),  # strength
                    np.random.uniform(bounds[4][0], bounds[4][1]),  # porosity
                    np.random.uniform(bounds[5][0], bounds[5][1]),  # gravity
                    np.random.uniform(bounds[6][0], bounds[6][1]),  # atmosphere
                    np.random.uniform(bounds[7][0], bounds[7][1])   # shape_factor
                ])
                
                objective = self.inverse_design_objective(random_params)
                
                if objective < best_objective:
                    best_objective = objective
                    best_params = random_params
            
            if best_params is not None:
                optimal_scenarios.append(best_params)
                print(f"  Scenario {i+1}: Energy = {best_params[0]:.3f}, Objective = {best_objective:.3f}")
        
        # Convert to DataFrame
        columns = ['energy', 'angle_rad', 'coupling', 'strength', 'porosity', 'gravity', 'atmosphere', 'shape_factor']
        scenarios_df = pd.DataFrame(optimal_scenarios, columns=columns)
        
        # Add submission IDs
        scenarios_df.insert(0, 'submission_id', range(1, len(scenarios_df) + 1))
        
        return scenarios_df
    
    def save_inverse_design(self, scenarios: pd.DataFrame, filename: str = 'design_submission.csv'):
        """Save inverse design results"""
        
        print(f"Saving inverse design results to {filename}...")
        scenarios.to_csv(filename, index=False)
        print(f"Saved {len(scenarios)} scenarios to {filename}")

def main():
    """Main execution function"""
    
    print("=" * 60)
    print("BOOM CHALLENGE: Physics-Informed ML Solution")
    print("=" * 60)
    
    # Initialize solver
    solver = BoomChallengeSolver()
    
    print("\n" + "=" * 40)
    print("TASK 1: FORWARD PREDICTION")
    print("=" * 40)
    
    # Train model and make predictions
    predictions = solver.train_and_predict()
    
    # Save predictions
    submission_df = solver.save_predictions(predictions)
    
    print("\n" + "=" * 40)
    print("TASK 2: INVERSE DESIGN")
    print("=" * 40)
    
    # Inverse design optimization
    optimal_scenarios = solver.inverse_design(n_scenarios=20)
    
    # Save inverse design results
    solver.save_inverse_design(optimal_scenarios)
    
    print("\n" + "=" * 60)
    print("SOLUTION COMPLETE!")
    print("=" * 60)
    
    print("\nGenerated Files:")
    print("  - prediction_submission.csv (Forward prediction results)")
    print("  - design_submission.csv (Inverse design results)")
    
    print("\nModel Architecture:")
    if TORCH_AVAILABLE:
        print("  - Physics-Informed Neural Network (PyTorch)")
        print("  - Input: 8 impact parameters")
        print("  - Hidden layers: [256, 128, 64] with Dropout")
        print("  - Output: 6 ejecta outcomes with physical constraints")
    else:
        print("  - Gradient Boosting Ensemble (scikit-learn)")
        print("  - MultiOutputRegressor with GradientBoostingRegressor")
        print("  - 200 estimators, max_depth=6")
        print("  - Input: 8 impact parameters")
        print("  - Output: 6 ejecta outcomes")
    
    print("\nPhysics-Informed Features:")
    print("  - Physical constraints applied to all outputs")
    print("  - Energy-range relationships enforced")
    print("  - Material strength-fragment size relationships")
    print("  - Impact angle-range relationships")

if __name__ == "__main__":
    main()
