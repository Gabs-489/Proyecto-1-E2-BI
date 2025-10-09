import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import spacy
import nltk
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd


nltk.download('punkt')
class Preprocesador(BaseEstimator, TransformerMixin):
    def __init__(self, nlp=None):
        self.tfidf = TfidfVectorizer()
        self.nlp = nlp  

    def preprocessing(self, tokens):
        return [t.lower() for t in tokens if t.isalpha()]

    def lemmatize(self, words):
        doc = self.nlp(" ".join(words))
        return [token.lemma_ for token in doc]

    def fit(self, X, y=None):
        if isinstance(X, pd.Series):
            df = pd.DataFrame(X, columns=["textos"])
        elif isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            raise TypeError("X debe ser un DataFrame o Serie de pandas")

        df["words"] = df["textos"].fillna("").apply(word_tokenize)
        df["words1"] = df["words"].apply(self.preprocessing)
        df["words2"] = df["words1"].apply(self.lemmatize)
        df["words3"] = df["words2"].apply(lambda x: " ".join(map(str, x)))

        self.tfidf.fit(df["words3"])
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            df = pd.DataFrame(X, columns=["textos"])
        elif isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            raise TypeError("X debe ser un DataFrame o Serie de pandas")

        df["words"] = df["textos"].fillna("").apply(word_tokenize)
        df["words1"] = df["words"].apply(self.preprocessing)
        df["words2"] = df["words1"].apply(self.lemmatize)
        df["words3"] = df["words2"].apply(lambda x: " ".join(map(str, x)))

        return self.tfidf.transform(df["words3"])