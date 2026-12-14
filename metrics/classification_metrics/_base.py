import numpy as np
from numpy.typing import ArrayLike , NDArray

def accuracy_score(y_true:ArrayLike=None , y_pred:ArrayLike=None):
    y_true = np.asarray(y_true)
    y_pred= np.asarray(y_pred)

    if y_true.shape != y_pred.shape :
        raise ValueError(f"Shapes of y_true ({y_true.shape}) and y_pred ({y_pred.shape}) do not match")

    return np.mean(y_true == y_pred)





