# Machine Learning with PyTorch Notebooks
Machine learning, Deep Learning, Convolutional Neural Network (CNN) using PyTorch.

### Please feel free to [connect with me here on LinkedIn](https://www.linkedin.com/in/tirthajyoti-sarkar-2127aa7/) if you are interested in data science and would like to connect.

---

## Notebooks

### [Tensor basics - creation and conversion](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Tensor%20basics%20-%20creation%20and%20conversion.ipynb)
### [Tensor basics - indexing and slicing](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Tensor%20basics%20-%20indexing%20and%20slicing.ipynb)
### [Tensor basics - vector (1-D) operations](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Tensor%20basics%20-%20vector%20(1-D)%20operations.ipynb)
### [Tensor basics - matrix (2-D) operations](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Tensor%20basics%20-%20Matrix%20(2-D)%20operations.ipynb)
### [Derivatives with PyTorch](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Derivatives%20with%20PyTorch.ipynb)
### [Example of building layers of a simple neural net from scratch](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/Building%20a%20simple%20NN.ipynb)
### [Building the class definition of a neural net and associated methods](https://github.com/tirthajyoti/PyTorch_Machine_Learning/blob/master/NN%20class%20building.ipynb)

## Article

Here is my Medium article on building a neural network using PyTorch step-by-step,

***[How PyTorch lets you build and experiment with a neural net](https://towardsdatascience.com/how-pytorch-lets-you-build-and-experiment-with-a-neural-net-de079b25a3e0)***

![five-step](https://raw.githubusercontent.com/tirthajyoti/PyTorch_Machine_Learning/master/images/five-step-process.png)


## Run the notebooks

Use Python 3.12 or 3.13 in a virtual environment. On Linux, install the
CPU-only PyTorch wheel first to avoid large GPU runtime dependencies:

```bash
python -m pip install "torch==2.16.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m notebook
```

For GPU or other platforms, install the appropriate compatible PyTorch
build using the [official instructions](https://pytorch.org/get-started/locally/).

### Regression testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/run_notebooks.py
```

GitHub Actions runs all notebooks in fresh kernels on Python 3.12 and 3.13,
checks numerical and model-training invariants, and uploads executed notebooks.
No GPU or external dataset is required. See MODERNIZATION_REPORT.md.
