# task3_normal_equation.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class LinearRegressionNormalEquation:
    """Linear Regression using Normal Equation method."""
    
    def __init__(self):
        self.theta = None
        self.mu = None
        self.sigma = None
        self.normalized = False
    
    def add_intercept(self, X):
        """Add intercept term to feature matrix."""
        return np.hstack([np.ones((X.shape[0], 1)), X])
    
    def normalize_features(self, X):
        """Normalize features (for comparison with gradient descent)."""
        self.mu = np.mean(X, axis=0)
        self.sigma = np.std(X, axis=0)
        # Avoid division by zero
        self.sigma[self.sigma == 0] = 1
        X_norm = (X - self.mu) / self.sigma
        return X_norm
    
    def fit_normal(self, X, y, add_intercept=True):
        """
        Fit linear regression using normal equation.
        θ = (XᵀX)⁻¹Xᵀy
        """
        # Prepare feature matrix
        if add_intercept:
            X_with_intercept = self.add_intercept(X)
        else:
            X_with_intercept = X
        
        # Normal equation: θ = (XᵀX)⁻¹Xᵀy
        try:
            # Try direct inversion
            XTX_inv = np.linalg.inv(X_with_intercept.T @ X_with_intercept)
            self.theta = XTX_inv @ X_with_intercept.T @ y
        except np.linalg.LinAlgError:
            # If matrix is singular, use pseudo-inverse
            print("Matrix is singular. Using pseudo-inverse.")
            XTX_pinv = np.linalg.pinv(X_with_intercept.T @ X_with_intercept)
            self.theta = XTX_pinv @ X_with_intercept.T @ y
        
        return self.theta
    
    def predict(self, X, add_intercept=True):
        """Make predictions using learned parameters."""
        if add_intercept:
            X_with_intercept = self.add_intercept(X)
        else:
            X_with_intercept = X
        return X_with_intercept @ self.theta
    
    def compute_mse(self, y_true, y_pred):
        """Compute Mean Squared Error."""
        return np.mean((y_true - y_pred) ** 2)
    
    def print_parameters(self, dataset_name=""):
        """Print learned parameters."""
        print(f"\n{dataset_name} - Learned Parameters:")
        for i, param in enumerate(self.theta.flatten()):
            if i == 0:
                print(f"  θ₀ (intercept) = {param:.6f}")
            else:
                print(f"  θ{i} (feature {i}) = {param:.6f}")

# Load datasets
def load_dataset(filename):
    """Load dataset from CSV file."""
    data = pd.read_csv(filename)
    if data.shape[1] == 2:  # Univariate
        X = data.iloc[:, 0].values.reshape(-1, 1)
        y = data.iloc[:, 1].values.reshape(-1, 1)
    else:  # Multivariate
        X = data.iloc[:, :-1].values
        y = data.iloc[:, -1].values.reshape(-1, 1)
    return X, y

# Main execution
if __name__ == "__main__":
    print("=" * 70)
    print("TASK 3: LINEAR REGRESSION USING NORMAL EQUATION")
    print("=" * 70)
    
    # Part A: Univariate Dataset
    print("\n" + "=" * 70)
    print("PART A: UNIVARIATE DATASET")
    print("=" * 70)
    
    X_uni, y_uni = load_dataset('Task1_House_Price_vs_Size_Univariate.csv')
    print(f"Dataset shape: X = {X_uni.shape}, y = {y_uni.shape}")
    
    # Normal Equation for univariate
    model_uni = LinearRegressionNormalEquation()
    theta_uni = model_uni.fit_normal(X_uni, y_uni)
    model_uni.print_parameters("Univariate Dataset")
    
    # Predictions and MSE
    y_pred_uni = model_uni.predict(X_uni)
    mse_uni = model_uni.compute_mse(y_uni, y_pred_uni)
    print(f"MSE (Normal Equation): {mse_uni:.10f}")
    
    # Part B: Multivariate Dataset
    print("\n" + "=" * 70)
    print("PART B: MULTIVARIATE DATASET")
    print("=" * 70)
    
    X_multi, y_multi = load_dataset('Task2_House_Price_Size_Distance_Multivariate.csv')
    print(f"Dataset shape: X = {X_multi.shape}, y = {y_multi.shape}")
    
    # Normal Equation for multivariate
    model_multi = LinearRegressionNormalEquation()
    theta_multi = model_multi.fit_normal(X_multi, y_multi)
    model_multi.print_parameters("Multivariate Dataset")
    
    # Predictions and MSE
    y_pred_multi = model_multi.predict(X_multi)
    mse_multi = model_multi.compute_mse(y_multi, y_pred_multi)
    print(f"MSE (Normal Equation): {mse_multi:.10f}")
    
    # Part C: Comparison with Gradient Descent
    print("\n" + "=" * 70)
    print("PART C: COMPARISON WITH GRADIENT DESCENT")
    print("=" * 70)
    
    # Run gradient descent for comparison - using importlib for files with spaces in name
    import importlib.util
    spec1 = importlib.util.spec_from_file_location("task1_module", "task 1.py")
    task1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(task1)
    
    print("\n--- Univariate Comparison ---")
    
    # Gradient Descent results (from Task 1)
    alpha_uni = 0.01
    iterations_uni = 1500
    theta0, theta1 = 0.0, 0.0
    m_uni = len(y_uni)
    theta0_gd, theta1_gd, cost_history_uni = task1.gradient_descent(
        X_uni.flatten(), y_uni, theta0, theta1, alpha_uni, iterations_uni, m_uni
    )
    
    print(f"Gradient Descent: θ₀ = {theta0_gd:.6f}, θ₁ = {theta1_gd:.6f}")
    print(f"Normal Equation:  θ₀ = {theta_uni[0,0]:.6f}, θ₁ = {theta_uni[1,0]:.6f}")
    
    # Compute MSE for gradient descent
    h_gd_uni = theta0_gd + theta1_gd * X_uni.flatten()
    mse_gd_uni = np.mean((h_gd_uni.reshape(-1,1) - y_uni) ** 2)
    print(f"MSE (Gradient Descent): {mse_gd_uni:.10f}")
    print(f"MSE (Normal Equation):  {mse_uni:.10f}")
    print(f"Difference: {abs(mse_gd_uni - mse_uni):.2e}")
    
    print("\n--- Multivariate Comparison ---")
    
    # Gradient Descent results (from Task 2)
    # Replicate task2's approach for multivariate gradient descent
    X_raw_multi = X_multi.copy()
    X_max = np.max(X_raw_multi, axis=0)
    X_multi_norm = X_raw_multi / X_max
    X_multi_with_intercept = np.column_stack((np.ones((X_multi_norm.shape[0], 1)), X_multi_norm))
    theta_gd_multi = np.zeros((X_multi_with_intercept.shape[1], 1))
    alpha_multi = 0.001
    iterations_multi = 1500
    
    # Simple gradient descent implementation for multivariate
    m_multi = len(y_multi)
    cost_history_multi = []
    for i in range(iterations_multi):
        predictions = X_multi_with_intercept @ theta_gd_multi
        errors = predictions - y_multi
        gradients = (1/m_multi) * (X_multi_with_intercept.T @ errors)
        theta_gd_multi = theta_gd_multi - alpha_multi * gradients
        cost_history_multi.append(float((1/(2*m_multi)) * (errors.T @ errors)[0, 0]))
    
    theta_gd_multi_final = theta_gd_multi
    
    print(f"Gradient Descent (with normalization):")
    print(f"  θ₀ = {theta_gd_multi_final[0,0]:.6f}")
    for i in range(1, len(theta_gd_multi_final)):
        print(f"  θ{i} = {theta_gd_multi_final[i,0]:.6f}")
    
    print(f"\nNormal Equation (without normalization):")
    print(f"  θ₀ = {theta_multi[0,0]:.6f}")
    for i in range(1, len(theta_multi)):
        print(f"  θ{i} = {theta_multi[i,0]:.6f}")
    
    # Compute predictions and MSE for gradient descent (need to unnormalize)
    # For fair comparison, we should transform normal equation parameters to normalized space
    # or transform gradient descent parameters back to original space
    
    print("\n--- Discussion Points ---")
    print("1. Parameter Comparison:")
    print("   - Parameters from both methods should be very similar (within numerical precision)")
    print("   - Small differences may arise due to convergence tolerance in gradient descent")
    
    print("\n2. MSE Comparison:")
    print(f"   Univariate - GD: {mse_gd_uni:.6f}, NE: {mse_uni:.6f}")
    print(f"   Multivariate - GD: {cost_history_multi[-1]:.6f}, NE: {mse_multi:.6f}")
    
    print("\n3. Scaling Requirement:")
    print("   - Gradient Descent: REQUIRES feature scaling for multivariate data")
    print("   - Normal Equation: NO scaling required, works directly with original features")
    
    print("\n4. Computational Efficiency:")
    print("   - Gradient Descent: O(kn²) per iteration, works for large datasets")
    print("   - Normal Equation: O(n³) for matrix inversion, better for n < 10,000")
    print("   - Normal Equation fails if XᵀX is singular (redundant features)")
    
    # Plot comparison for univariate
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(X_uni, y_uni, color='red', marker='x', label='Training data')
    
    # Generate predictions
    X_pred = np.linspace(min(X_uni), max(X_uni), 100).reshape(-1, 1)
    y_pred_ne = theta_uni[0,0] + theta_uni[1,0] * X_pred
    
    y_pred_gd = theta0_gd + theta1_gd * X_pred.flatten()
    plt.plot(X_pred, y_pred_gd, color='blue', label='Gradient Descent', linestyle='--')
    plt.plot(X_pred, y_pred_ne, color='green', label='Normal Equation', linestyle='-')
    
    plt.xlabel('Feature (X)')
    plt.ylabel('Target (y)')
    plt.title('Univariate: GD vs NE Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(len(cost_history_uni)), cost_history_uni, color='blue', label='GD Cost')
    plt.axhline(y=mse_uni, color='green', linestyle='--', label=f'NE MSE ({mse_uni:.6f})')
    plt.xlabel('Iterations')
    plt.ylabel('Cost / MSE')
    plt.title('Convergence Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('task3_comparison.png', dpi=150)
    plt.show()