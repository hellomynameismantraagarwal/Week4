# Traffic Sign Classifier using PyTorch

This is my Week 4 project, where I trained a CNN to recognise traffic signs from the GTSRB dataset.

Before starting it, I spent time going deeper into neural networks and deep learning. I began with small examples to understand tensors, weights and biases, loss functions, gradients, backpropagation, optimizers, and epochs. After that, I learnt about datasets, DataLoaders, and CNN layers. Going from a tiny `y = wx + b` example to a model that recognises images was really fun.

## What the project does

The program loads traffic sign images, resizes them to 32 × 32, and trains a CNN to choose between 43 traffic sign classes. I divided the training images into training and validation portions so I could check the model after every epoch.

It prints training loss, validation loss, and validation accuracy. At the end, it also checks accuracy on GTSRB's separate test set, saves the model weights, draws the loss curves, and displays a random training image with its actual and predicted class numbers.

## My first results

In my first three-epoch run, validation accuracy reached **94.33%**. Both the training and validation losses decreased across those epochs. This is the result from that first run, not a claim about the later ten-epoch run or the separate test set.

![Training and validation loss curves](loss_curves.png)

## How to run it

Install the required libraries:

```bash
pip install torch torchvision matplotlib
