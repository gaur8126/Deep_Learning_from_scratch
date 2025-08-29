import numpy as np

class Cost:
    def __init__(self, cost_type = 'mse'):
        """
        Parameters 
        
        cost_type: type of the cost function
        available options are 'mse', and 'cross-entropy
        """

        self.cost_type = cost_type

    def mse(self, a,y):
        """
        a: Predicted output array of shape (m,d)
        y: Actual output array of shape (m,d)   
        """

        return (1/2)*np.sum((np.linalg.norm(a-y, axis=1))**2)
    
    def d_mse(self, a,y):  # derivative of mse 

        return a-y
    
    def cross_entropy(self, a, y, epsilon = 1e-12):

        a = np.clip(a, epsilon, 1. - epsilon)

        return -np.sum(y*np.log(a)) 
    
    def d_cross_entropy(self, a, y, epsilon = 1e-12):

        a = np.clip(a, epsilon, 1. - epsilon)
        return -y/a
    
    def get_cost(self, a,y):

        if self.cost_type == "mse":
            return self.mse(a,y)
        
        elif self.cost_type == 'cross_entropy':
            return self.cross_entropy(a,y)
        
        else:
            raise ValueError("valid cost function are only 'mse' and 'cross_entropy")
        
    
    def get_d_cost(self, a,y):

        if self.cost_type == "mse":
            return self.d_mse(a,y)
        
        elif self.cost_type == 'cross_entropy':
            return self.d_cross_entropy(a,y)
        
        else:
            raise ValueError("valid cost function are only 'mse' and 'cross_entropy")
        
    


if __name__ == "__main__":

    cost = Cost('mse')
    print("mse: ",cost.mse(np.array([[60]]), np.array([[61]])))
    cost = Cost('cross_entropy')
    print("cross entropy: ",cost.mse(np.array([[60,30]]), np.array([[61,33]])))