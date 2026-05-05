import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_data(filename):
    
    data = pd.read_csv(filename)
    return data["x"].values, data["y"].values


def hypothesis(x, theta0, theta1):
    
    return theta0 + theta1 * x


def compute_cost(X, y, theta0, theta1, m):
    
    return (1 / (2 * m)) * np.sum((hypothesis(X, theta0, theta1) - y) ** 2)


def gradient_descent(X, y, theta0, theta1, alpha, iterations, m):
    
    cost_history = []
    
    for _ in range(iterations):
        h = hypothesis(X, theta0, theta1)
        d_theta0 = (1 / m) * np.sum(h - y)
        d_theta1 = (1 / m) * np.sum((h - y) * X)
        
        theta0 -= alpha * d_theta0
        theta1 -= alpha * d_theta1
        
        cost_history.append(compute_cost(X, y, theta0, theta1, m))
    
    return theta0, theta1, cost_history


def plot_results(X, y, theta0, theta1, cost_history, iterations):


    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(X, y, color="blue", label="Data")
    plt.plot(X, hypothesis(X, theta0, theta1), color="red", label="Regression line")
    plt.title("Univariate Linear Regression")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    
    # Cost vs Iterations plot
    plt.subplot(1, 2, 2)
    plt.plot(range(iterations), cost_history, color="green")
    plt.title("Cost vs Iterations")
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    
    plt.tight_layout()
    plt.show()


def main():
    # Load data
    X, y = load_data("Task1_House_Price_vs_Size_Univariate.csv")
    m = len(y)
    
    # Initialize parameters
    theta0, theta1 = 0.0, 0.0
    alpha = 0.01
    iterations = 1000
    
    # Perform gradient descent
    theta0, theta1, cost_history = gradient_descent(X, y, theta0, theta1, alpha, iterations, m)
    
    print("Final Parameters:", theta0, theta1)
    
    # Plot results
    plot_results(X, y, theta0, theta1, cost_history, iterations)


if __name__ == "__main__":
    main()
