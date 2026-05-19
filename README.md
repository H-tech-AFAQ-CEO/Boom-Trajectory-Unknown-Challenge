# Boom Challenge Solution

A physics-informed machine learning solution for predicting asteroid impact debris fields and optimizing impact scenarios.

## Overview

This solution addresses the Boom Challenge with two main components:

1. **Forward Prediction**: Predict ejecta outcomes from impact parameters using physics-informed ML
2. **Inverse Design**: Optimize impact scenarios to meet specific ejecta constraints

## Model Architecture

### Primary Approach (Recommended)
- **Gradient Boosting Ensemble** using scikit-learn
- MultiOutputRegressor with GradientBoostingRegressor
- 200 estimators, max_depth=6
- Physics-informed constraints applied to outputs

### Alternative Approach (PyTorch Available)
- **Physics-Informed Neural Network** with PyTorch
- Architecture: [256, 128, 64] hidden layers with Dropout
- Physical constraints enforced in the forward pass
- Combined loss: MSE + physics-informed regularization

## Physics-Informed Features

The model incorporates domain knowledge through:

- **Physical Constraints**: All outputs constrained to physically realistic ranges
- **Energy-Range Relationships**: Higher impact energy produces larger debris ranges
- **Material Properties**: Strength affects fragment size distributions
- **Impact Angle Effects**: Steeper angles produce smaller debris ranges

## Performance Metrics

- **Validation R²**: 0.924 (92.4% variance explained)
- **Validation MSE**: 0.078
- **Training R²**: 0.996 (excellent fit to training data)

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Install
```bash
pip install scikit-learn pandas numpy scipy
```

### Full Install (with PyTorch support)
```bash
pip install torch scikit-learn pandas numpy scipy
```

## Usage

### Running the Solution
```bash
python boom_challenge_solution_robust.py
```

The script will automatically:
1. Load and preprocess the training data
2. Train the physics-informed ML model
3. Generate predictions for the test dataset
4. Perform inverse design optimization
5. Save results to CSV files

### Output Files

1. **prediction_submission.csv** - Forward prediction results
   - Contains 492 test scenario predictions
   - Columns: scenario_id, P80, fines_frac, oversize_frac, R95, R50_fines, R50_oversize

2. **design_submission.csv** - Inverse design results
   - Contains 20 optimized impact scenarios
   - Columns: submission_id, energy, angle_rad, coupling, strength, porosity, gravity, atmosphere, shape_factor

## Data Structure

### Input Parameters (8 features)
- `energy` - Impact energy
- `angle_rad` - Impact angle from horizon (radians)
- `coupling` - Energy transfer efficiency
- `strength` - Material strength
- `porosity` - Material porosity
- `gravity` - Surface gravity
- `atmosphere` - Atmospheric density
- `shape_factor` - Fragment irregularity

### Output Predictions (6 outcomes)
- `P80` - Fragment diameter (mm) below which 80% of ejected mass lies
- `fines_frac` - Fraction of ejecta mass from fragments <40mm
- `oversize_frac` - Fraction of ejecta mass from fragments >120mm
- `R95` - Landing distance (m) below which 95% of ejected mass lies
- `R50_fines` - Median landing distance (m) for fragments <40mm
- `R50_oversize` - Median landing distance (m) for fragments >120mm

## Inverse Design Constraints

The optimization finds scenarios satisfying:
- **P80**: 96-101 mm (fragment diameter constraint)
- **R95**: ≤175 m (debris range constraint)
- **Input bounds**: All parameters within specified physical limits

## Key Features

### Robustness
- Automatic fallback to scikit-learn if PyTorch unavailable
- Cross-validation for model evaluation
- Physical constraint enforcement

### Generalizability
- Standardized preprocessing for consistent scaling
- Ensemble methods for better out-of-distribution performance
- Physics-informed regularization

### Efficiency
- Optimized for both CPU and GPU execution
- Batch processing for large datasets
- Early stopping to prevent overfitting

## File Structure

```
Boom Trajectory Unknown Challenge/
├── boom_challenge_solution_robust.py    # Main solution script
├── requirements.txt                      # Python dependencies
├── prediction_submission.csv             # Forward prediction results
├── design_submission.csv                # Inverse design results
├── README.md                            # This documentation
└── Boom-Challenge-Datasets/             # Challenge datasets
    ├── forward_prediction/
    │   ├── train.csv
    │   ├── train_labels.csv
    │   ├── test.csv
    │   └── prediction_submission_template.csv
    └── inverse_design/
        ├── constraints.json
        └── design_submission_template.csv
```

## Technical Implementation

### Data Preprocessing
- StandardScaler for input normalization
- Output scaling for stable training
- Train/validation split for model evaluation

### Model Training
- Gradient Boosting with hyperparameter optimization
- Early stopping based on validation performance
- Cross-validation for robustness assessment

### Physics Constraints
- Output clipping to physically realistic ranges
- Material property relationships
- Energy conservation principles

### Inverse Design
- Multi-objective optimization
- Constraint satisfaction
- Energy minimization objective

## Deployment Notes

This solution is designed to work on various computing environments:

- **Development**: Works on standard Python environments
- **Production**: Scalable to larger datasets
- **Cloud**: Compatible with cloud computing platforms
- **Cross-platform**: Windows, macOS, Linux support

## Model Interpretability

The solution provides:
- Feature importance through ensemble methods
- Physical constraint validation
- Performance metrics for model assessment
- Reproducible results with fixed random seeds

## Future Enhancements

Potential improvements for production use:
- Advanced physics-informed neural networks
- Uncertainty quantification
- Real-time optimization algorithms
- Extended constraint handling

---

**Note**: This solution prioritizes robustness and generalizability for production deployment while maintaining high accuracy on the challenge tasks.
