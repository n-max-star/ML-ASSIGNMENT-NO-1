import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


data = pd.read_csv("Task2_House_Price_Size_Distance_Multivariate.csv")


X_raw = data.iloc[:, :-1].values   
y = data.iloc[:, -1].values        
m = len(y)


X_max = np.max(X_raw, axis=0)
X_norm = X_raw / X_max

X = np.column_stack((np.ones((m, 1)), X_norm)) 
y = y.reshape(m, 1)


def hypothesis(X, theta):
    return X @ theta
def compute_cost(X, y, theta):
    m = len(y)
    predictions = hypothesis(X, theta)
    errors = predictions - y
    return float((1/(2*m)) * (errors.T @ errors)[0, 0])  

def gradient_descent(X, y, theta, alpha, num_iterations):
    m = len(y)
    cost_history = []

    for i in range(num_iterations):
        predictions = hypothesis(X, theta)
        errors = predictions - y
        gradients = (1/m) * (X.T @ errors)  
        theta = theta - alpha * gradients
        cost_history.append(compute_cost(X, y, theta))

    return theta, cost_history


theta = np.zeros((X.shape[1], 1))  
alpha = 0.001                       
iterations = 1000                   


theta_final, cost_history = gradient_descent(X, y, theta, alpha, iterations)

plt.plot(range(iterations), cost_history, 'b-')
plt.xlabel("Iterations")
plt.ylabel("Cost (MSE)")
plt.title("Cost vs Iterations")
plt.show()

# Display results
print("Learned Parameters:")
print(theta_final)
