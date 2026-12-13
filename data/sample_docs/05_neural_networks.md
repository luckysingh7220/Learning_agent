# Introduction to Neural Networks

## The Perceptron and Neurons
An artificial neuron computes a weighted sum of its inputs plus a bias and applies an **activation function**: a = f(w.x + b). The perceptron, the earliest neuron model, used a step function and can only learn linearly separable problems; it famously cannot learn XOR.

## Multi-layer Networks
A feed-forward neural network (multi-layer perceptron) stacks layers of neurons: an input layer, one or more hidden layers, and an output layer. Hidden layers with non-linear activations let the network learn non-linear decision boundaries. Without non-linear activations, any number of layers collapses into a single linear model.

## Activation Functions
- **Sigmoid** maps to (0, 1); used for binary outputs but suffers from vanishing gradients in deep networks.
- **Tanh** maps to (-1, 1) and is zero-centred.
- **ReLU** f(z) = max(0, z) is the default for hidden layers: cheap and it reduces vanishing gradients, though neurons can "die" if they always output zero.
- **Softmax** turns the output layer scores into class probabilities.

## Forward Propagation and Loss
During forward propagation, inputs flow layer by layer to produce a prediction. The loss compares the prediction to the true label: mean squared error for regression, cross-entropy for classification.

## Backpropagation
Backpropagation computes the gradient of the loss with respect to every weight by applying the chain rule backwards from the output layer to the input layer. These gradients are then used by gradient descent (usually mini-batch SGD or the Adam optimiser) to update the weights. One full pass over the training data is called an **epoch**.

## Training Challenges
- **Vanishing and exploding gradients**: gradients become tiny or huge as they pass through many layers. Mitigations include ReLU activations, careful weight initialisation (He / Xavier), batch normalisation and residual connections.
- **Overfitting**: networks have many parameters. Use dropout, weight decay (L2), data augmentation and early stopping.
- **Learning rate choice**: too high diverges, too low is slow; learning-rate schedules and Adam help.

## Specialised Architectures
**Convolutional neural networks (CNNs)** use shared filters that slide over images, capturing local patterns such as edges and textures; they power image classification. **Recurrent neural networks (RNNs)** and LSTMs process sequences step by step. **Transformers** use self-attention to relate every token in a sequence to every other token and are the foundation of modern large language models.

## Worked Example
A network classifies 28x28 handwritten digits. The input layer has 784 neurons (one per pixel), a hidden layer has 128 ReLU neurons, and the output layer has 10 softmax neurons, one per digit. The hidden layer has 784*128 weights plus 128 biases = 100,480 parameters, and the output layer has 128*10 + 10 = 1,290 parameters.
