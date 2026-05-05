"""
Linear Regression using Gradient Descent - Pure Python Implementation
No external libraries (numpy, pandas, etc.) used
"""

import csv
import math
import matplotlib.pyplot as plt


def load_data(filename):
    """
    Load data from CSV file without using pandas
    Returns x (features) and y (target) as lists
    """
    x_data = []
    y_data = []
    
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header row
        
        for row in reader:
            x_data.append(float(row[0]))
            y_data.append(float(row[1]))
    
    return x_data, y_data


def hypothesis(x, theta0, theta1):
    """
    Linear hypothesis function: h(x) = theta0 + theta1 * x
    """
    return theta0 + theta1 * x


def compute_cost(x, y, theta0, theta1, m):
    """
    Compute the Mean Squared Error cost function
    J(theta) = (1/2m) * sum((h(x) - y)^2)
    """
    total_error = 0
    for i in range(m):
        h = hypothesis(x[i], theta0, theta1)
        total_error += (h - y[i]) ** 2
    
    return total_error / (2 * m)


def gradient_descent(x, y, theta0, theta1, alpha, iterations, m):
    """
    Perform gradient descent to optimize theta0 and theta1
    
    Updates:
    - theta0 = theta0 - alpha * (1/m) * sum(h(x) - y)
    - theta1 = theta1 - alpha * (1/m) * sum((h(x) - y) * x)
    """
    cost_history = []
    
    for iteration in range(iterations):
        # Calculate predictions
        h_values = [hypothesis(x[i], theta0, theta1) for i in range(m)]
        
        # Compute gradients
        d_theta0 = 0
        d_theta1 = 0
        
        for i in range(m):
            error = h_values[i] - y[i]
            d_theta0 += error
            d_theta1 += error * x[i]
        
        d_theta0 /= m
        d_theta1 /= m
        
        # Update parameters
        theta0 = theta0 - alpha * d_theta0
        theta1 = theta1 - alpha * d_theta1
        
        # Store cost for plotting
        cost = compute_cost(x, y, theta0, theta1, m)
        cost_history.append(cost)
        
        # Print progress every 100 iterations
        if (iteration + 1) % 100 == 0:
            print(f"Iteration {iteration + 1}: Cost = {cost:.4f}, theta0 = {theta0:.4f}, theta1 = {theta1:.4f}")
    
    return theta0, theta1, cost_history


def predict(x, theta0, theta1):
    """
    Make predictions using learned parameters
    """
    return hypothesis(x, theta0, theta1)


def plot_results(x, y, theta0, theta1, cost_history, iterations):
    """
    Plot the data points, regression line, and cost function
    """
    # Generate points for regression line
    x_line = [min(x) + (max(x) - min(x)) * i / 100 for i in range(101)]
    y_line = [hypothesis(xi, theta0, theta1) for xi in x_line]
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Data and Regression Line
    plt.subplot(1, 2, 1)
    plt.scatter(x, y, color='blue', alpha=0.6, label='Data Points')
    plt.plot(x_line, y_line, color='red', linewidth=2, label='Regression Line')
    plt.xlabel('House Size (sq ft)')
    plt.ylabel('House Price ($1000s)')
    plt.title('Linear Regression: House Price vs Size')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Cost vs Iterations
    plt.subplot(1, 2, 2)
    plt.plot(range(1, iterations + 1), cost_history, color='green', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Cost (MSE/2)')
    plt.title('Cost Function vs Iterations')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def main():
    """
    Main function to run linear regression
    """
    print("=" * 60)
    print("Linear Regression using Gradient Descent (Pure Python)")
    print("=" * 60)
    
    # Load data
    print("\nLoading data...")
    x, y = load_data("Task1_House_Price_vs_Size_Univariate.csv")
    m = len(y)
    
    print(f"Number of samples: {m}")
    print(f"X range: [{min(x):.2f}, {max(x):.2f}]")
    print(f"Y range: [{min(y):.2f}, {max(y):.2f}]")
    
    # Initialize parameters (weights)
    theta0 = 0.0  # intercept
    theta1 = 0.0  # slope
    
    # Hyperparameters
    alpha = 0.01    # learning rate
    iterations = 1000
    
    print(f"\nHyperparameters:")
    print(f"  Learning rate (alpha): {alpha}")
    print(f"  Iterations: {iterations}")
    
    # Initial cost
    initial_cost = compute_cost(x, y, theta0, theta1, m)
    print(f"\nInitial Cost: {initial_cost:.4f}")
    print("\nTraining...")
    print("-" * 60)
    
    # Perform gradient descent
    theta0, theta1, cost_history = gradient_descent(
        x, y, theta0, theta1, alpha, iterations, m
    )
    
    print("-" * 60)
    print("\nTraining Complete!")
    print(f"\nFinal Parameters:")
    print(f"  theta0 (intercept): {theta0:.4f}")
    print(f"  theta1 (slope): {theta1:.4f}")
    
    # Final cost
    final_cost = compute_cost(x, y, theta0, theta1, m)
    print(f"\nFinal Cost: {final_cost:.4f}")
    print(f"Cost Reduction: {((initial_cost - final_cost) / initial_cost * 100):.2f}%")
    
    # Make predictions
    test_sizes = [5.0, 10.0, 15.0, 20.0]
    print("\nPredictions:")
    print("-" * 30)
    for size in test_sizes:
        price = predict(size, theta0, theta1)
        print(f"  Size: {size:.2f} sq ft -> Price: ${price * 1000:.2f}")
    
    # Plot results
    print("\nGenerating plots...")
    plot_results(x, y, theta0, theta1, cost_history, iterations)
    
    print("\n" + "=" * 60)
    print("Linear Regression Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

