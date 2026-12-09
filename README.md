# Micrograd from Scratch

**A lightweight, scalar-valued autograd engine and neural network library built entirely in Python.**

## 📖 Overview

Deep learning frameworks like PyTorch and TensorFlow can often feel like black boxes. **Micrograd from Scratch** strips away the complexity of high-performance tensor operations to reveal the fundamental calculus at the heart of modern AI.

Built step-by-step within a Jupyter Notebook, this project implements a dynamic, scalar-valued automatic differentiation (autograd) engine. Its primary use case is educational: it solves the problem of understanding exactly how computational graphs are constructed during a forward pass and how gradients flow backward through deep learning models to update weights.

## Key Features

* **Dynamic Autograd Engine:** Automatically tracks mathematical operations on scalar values to construct a Directed Acyclic Graph (DAG) on the fly.
* **Topological Backpropagation:** Implements the chain rule via topological sorting, ensuring gradients are computed correctly across all nodes from output to input.
* **Neural Network API:** Includes barebones object-oriented abstractions (`Neuron`, `Layer`, and `MLP`) to easily construct multi-layer perceptrons.
* **Zero Tensor Dependencies:** Operates entirely on raw Python scalars, providing complete transparency into the underlying mathematics without relying on Numpy or PyTorch.
* **Visual Graph Rendering:** Generates visual representations of the neural network architecture (e.g., `MLP.jpeg`) and computational graphs.



## Tech Stack

* **Language:** Python 
* **Environment:** Jupyter Notebook (`micrograd_from_scratch.ipynb`)


* **Core Concepts:** Calculus (Chain Rule), Graph Theory (Topological Sort, DAGs), Object-Oriented Programming

## Architecture / How it Works

The system is built around a core `Value` object that wraps a standard float.

1. **The Forward Pass:** Every time a mathematical operation (addition, multiplication, exponentiation, etc.) is performed on a `Value` object, it calculates the result and stores pointers to its "children" (the operands) and the specific operation that created it. This creates a recursive computational graph.
2. **The Backward Pass:** When `.backward()` is called on the final output node (usually the loss function), the engine performs a topological sort to order all nodes in the graph. It then iterates backwards, applying the local derivative of each operation and multiplying it by the incoming gradient (the chain rule) to populate the `.grad` attribute of every node in the graph.
3. **The Neural Net Abstraction:** A `Neuron` is simply a collection of `Value` weights and a bias, passed through an activation function. A `Layer` is a list of `Neuron`s, and an `MLP` is a list of `Layer`s.

## Installation & Setup

To explore the computational graphs and run the engine locally, ensure you have Python and Jupyter installed.

1. **Clone the repository:**

```bash
git clone https://github.com/CODEFORBLIND/Micrograd.git
cd Micrograd

```

2. **Install Jupyter (if not already installed):**

```bash
pip install jupyter

```

3. **Launch the interactive notebook:**

```bash
jupyter notebook

```

*Open `micrograd_from_scratch.ipynb` in your browser to interact with the engine.*

## Usage

Once inside the notebook (or if using the engine in a standard Python script), you can build a graph and trigger backpropagation with just a few lines of code.

```python
# 1. Initialize scalar values wrapped in the engine's core object (e.g., `Value`)
a = Value(2.0, label='a')
b = Value(-3.0, label='b')
c = Value(10.0, label='c')

# 2. Perform operations (Forward Pass)
# The engine dynamically builds the computational graph in the background
e = a * b
e.label = 'e'
d = e + c
d.label = 'd'

# 3. Apply an activation function
f = d.tanh()
f.label = 'f'

# 4. Trigger Backpropagation
# Calculates the gradient of 'f' with respect to all internal nodes (a, b, c, e, d)
f.backward()

# 5. Inspect gradients
print(f"Gradient of a: {a.grad}")
print(f"Gradient of b: {b.grad}")

```
