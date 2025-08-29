import numpy as np 

class Activation:

    def __init__(self, activation_type = None):
        '''
        Parameters 

        activation_type: type of activation
        available options are 'sigmoid', 'linear', 'tanh', 'softmax', 'prelu', and 'relu','leaky_relu','selu', 'elu'

        '''
        if activation_type is None:
            self.activation_type = 'linear'
        else: 
            self.activation_type = activation_type

    def linear(self,x):
        '''
        Parameters

        x: input matrics of shape (m,d)
        where 'm' is the number of samples (in case of batch gradient descent of size m)
        and 'd' is the number of features
        '''

        return x
    
    def d_linear(self,x):

        return np.ones(x.shape)
    

    def sigmoid(self, x):

        return 1/(1+np.exp(-x))
    
    def d_sigmoid(self, x):

        return self.sigmoid(x) * (1- self.sigmoid(x))
    
    def tanh(self,x):

        return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))
    
    def d_tanh(self, x):

        return 1 -(self.tanh(x))**2
    
    def ReLU(self,x):

        return x * (x > 0)
    
    def Leaky_ReLU(self,x):
        return np.where(x>0, x, 0.01*x)
    
    def d_Leaky_ReLU(sefl,x):

        return np.where(x>0, 1, 0.01)
    
    def ELU(self, alpha = 1e-12):

        return np.where(x>0,x,alpha*(np.exp(x)-1))
    
    def d_ELU(self, x, alpha):

        return np.where(x>0, 1, (self.ELU(X)+alpha))
    
    
    def d_ReLU(self, x):

        return (x>0) * np.ones(x.shape)

    def PReLU(self, x, alpha = 0.2):

        return np.where(x > 0, x , alpha*x)
    
    def d_PReLU(self, x, alpha = 0.2):

        return np.where(x > 0, 1 , alpha)
    

    def softmax(self, x):

        z = x - np.max(x, axis =1, keepdims = True)
        numerator = np.exp(z)
        demoninator= np.sum(numerator, axis=1, keepdims =True)

        softmax = numerator/demoninator

        return softmax
    
    def d_softmax(self, x):

        if len(x.shape) == 1:
            x = np.array(x).reshape(1,-1)
        else: 
            x = np.array(x)

        m, d = x.shape
        a = self.softmax(x)

        tensor1 = np.einsum('ij,ik -> ijk',a,a)
        tensor2 = np.einsum('ij,jk -> ijk',a, np.eye(d,d))

        return tensor2 - tensor1
    
    def get_activation(self,x):

        if self.activation_type == 'sigmoid':
            return self.sigmoid(x)
        
        elif self.activation_type == 'tanh':
            return self.tanh(x)
        
        elif self.activation_type == 'relu':
            return self.ReLU(x)
        
        elif self.activation_type == 'linear':
            return self.linear(x)
        
        elif self.activation_type == 'prelu':
            return self.PReLU(x)
        
        elif self.activation_type == 'leaky_relu':
            return self.Leaky_ReLU(x)
        
        elif self.activation_type == 'elu':
            return self.ELU(x)
        
        elif self.activation_type == 'softmax':
            return self.softmax(x)
        
        else: 
            raise ValueError("Valid Activations are only 'sigmoid', 'linear', 'tanh' 'softmax', 'prelu' and 'relu'")
        
    def get_d_activation(self,x):

        if self.activation_type == 'sigmoid':
            return self.d_sigmoid(x)
        
        elif self.activation_type == 'tanh':
            return self.d_tanh(x)
        
        elif self.activation_type == 'relu':
            return self.d_ReLU(x)
        
        elif self.activation_type == 'linear':
            return self.d_linear(x)
        
        elif self.activation_type == 'prelu':
            return self.d_PReLU(x)
        
        elif self.activation_type == 'softmax':
            return self.d_softmax(x)
        
        elif self.activation_type == 'leaky_relu':
            return self.d_Leaky_ReLU(x)
        
        elif self.activation_type == 'elu':
            return self.d_ELU(x)
        
        else: 
            raise ValueError("Valid Activations are only 'sigmoid', 'linear', 'tanh' 'softmax', 'prelu' and 'relu'")
        

if __name__ == "__main__":

    activation  = Activation('sigmoid')
    print("sigmoid: ",activation.sigmoid(0.24))
    activation  = Activation('softmax')
    print("softmax: ",activation.softmax(np.array([[0.24]])))
    activation  = Activation('tanh')
    print("tanh: ",activation.tanh(0.24))
    activation  = Activation('relu')
    print("relu: ",activation.ReLU(0.24))