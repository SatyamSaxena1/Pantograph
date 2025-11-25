from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class PantographClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        # Fit the model to the training data
        self.model.fit(X, y)
        return self

    def predict(self, X):
        # Predict the class labels for the input data
        return self.model.predict(X)

    def predict_proba(self, X):
        # Predict the class probabilities for the input data
        return self.model.predict_proba(X)

    def score(self, X, y):
        # Return the mean accuracy on the given test data and labels
        return self.model.score(X, y)