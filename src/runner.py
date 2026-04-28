from sklearn.model_selection import train_test_split

from src.preprocessing import *
from src.pipelines import *
from src.evaluation import *


def run_titanic():
    df, target = preprocess_titanic("data/titanic.csv")

    X = df.drop(target, axis=1)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = classification_pipelines()
    return evaluate_classification(models, X_train, X_test, y_train, y_test)


def run_iris():
    df, target = preprocess_iris("data/iris.csv")

    X = df.drop(target, axis=1)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = classification_pipelines()
    return evaluate_classification(models, X_train, X_test, y_train, y_test)


def run_housing():
    df, target = preprocess_housing("data/housing.csv")

    X = df.drop(target, axis=1)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = regression_pipelines()
    return evaluate_regression(models, X_train, X_test, y_train, y_test)