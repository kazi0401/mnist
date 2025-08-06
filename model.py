import numpy as np
import pandas as pd


class Layer:
    def ReLU(Z):
        # For each component: 
            # Components > 0 are unchanged
            # Components < 0 become 0
        return np.maximum(Z, 0)
    def ReLU_deriv(Z):
        return Z > 0

    def softmax(Z):
        # turns each component of Z into a probability (between 0 and 1)
        # Larger components -> closer to 1
        shiftZ = Z - np.max(Z, axis=0, keepdims=True)
        expZ = np.exp(shiftZ)
        return expZ / np.sum(expZ, axis=0, keepdims=True)

    def __init__(self, size: tuple[int], activation) -> None: 
        self.W, self.b = self._init_params(size)
        self.activation = activation
        self.size = size

        self.Z = self.A = self.dW = self.dB = None
    
    def _init_params(self, size: tuple[int]):
        input_size, output_size = size 
        W = np.random.randn(output_size, input_size) * np.sqrt(2. / input_size)
        b = np.zeros((output_size, 1))
        return W, b

    
    def forward(self, A_prev):
        self.Z = self.W.dot(A_prev) + self.b
        self.A = self.activation(self.Z) 
    
    def backward(self, m: int, dZ, A_prev):
        self.dW = (1 / m) * dZ.dot(A_prev.T)
        self.db = (1 / m) * np.sum(dZ, axis=1, keepdims=True)

    def update(self, learning_rate):
        self.W = self.W - learning_rate * self.dW
        self.b = self.b - learning_rate * self.db

    


    




class Model:
    def __init__(self, X, Y, m, learning_rate):
        self.layers: list[Layer]
        self.X, self.Y = X, Y
        self.learning_rate = learning_rate
        self.m = m


    def one_hot(self, Y):
        one_hot_Y = np.zeros((Y.size, Y.max() + 1))
        one_hot_Y[np.arange(Y.size), Y] = 1
        one_hot_Y = one_hot_Y.T
        return one_hot_Y


    def forward_prop(self):
        A = self.X
        for layer in self.layers:
            layer.forward(A)
            A = layer.A
        
        return A # output layer


    def backward_prop(self):
        one_hot_Y = self.one_hot(self.Y)
        dZ = self.layers[-1].A - one_hot_Y  # dZ for output layer

        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            A_prev = self.X if i == 0 else self.layers[i-1].A

            layer.backward(self.m, dZ, A_prev)

            if i > 0:
                dA_prev = layer.W.T.dot(dZ)
                dZ = dA_prev * Layer.ReLU_deriv(self.layers[i-1].Z)
        
    def update_all(self):
        for layer in self.layers:
            layer.update(self.learning_rate)
    

    def get_predictions(self, A2):
        return np.argmax(A2, 0)

    def get_accuracy(self, predictions, Y):
        return np.sum(predictions == Y) / Y.size
    
    def gradient_descent(self, iterations: int):
        for i in range(iterations):
            output = self.forward_prop()
            loss = -np.mean(np.sum(self.Y * np.log(output + 1e-8), axis=0))
            self.backward_prop()
            self.update_all()

            if i % 10 == 0:
                accuracy = self.get_accuracy(self.get_predictions(output), self.Y) * 100
                print(f'Epoch: {i}\tLoss: {loss:.3f}\tAccuracy: {accuracy:.2f}%')


if __name__ == '__main__':
    data = np.array(pd.read_csv('train.csv'))
    m, n = data.shape
    np.random.shuffle(data)

    data = data.T
    Y_train = data[0]  # contains all the labels
    X_train = data[1: n] # contains all the pixel values.

    X_train = X_train / 255

    
    model = Model(X_train, Y_train, m,  0.10)

    model.layers = [Layer((784, 128), Layer.ReLU),
                    Layer((128, 64), Layer.ReLU),
                    Layer((64, 10), Layer.softmax)]
    
    model.gradient_descent(501)



    













