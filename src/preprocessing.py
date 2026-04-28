import pandas as pd


def preprocess_titanic(path):
    df = pd.read_csv(path)

    df = df[[
        "Survived", "Pclass", "Sex", "Age",
        "SibSp", "Parch", "Fare", "Embarked"
    ]]

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    return df, "Survived"


def preprocess_iris(path):
    df = pd.read_csv(path)
    return df, "species"


def preprocess_housing(path):
    df = pd.read_csv(path)
    return df, "medv"