# importing library 

import numpy as np

import matplotlib.pyplot as plt

import pandas as pd 

# Impot dataset 

dataset = pd.read_csv(r"E:\Learn DataSci\Machine Larning and NLP/Data.csv")

# Split dataset into independent  & dependent Variable 
X = dataset.iloc[:, :-1].values

Y = dataset.iloc[:,3].values

# Missing Value by Transformer
from sklearn.impute import SimpleImputer

imputer = SimpleImputer()

# Imputation from indepndent varialbe  --- number
imputer = imputer.fit(X[:,1:3])

X[:,1:3] = imputer.transform(X[:,1:3])

# imputer dev (n-0 & y-1)
from sklearn.preprocessing import LabelEncoder

labelencoder_X = LabelEncoder()

labelencoder_X.fit_transform(X[:,0])

X[:,0] = labelencoder_X.fit_transform(X[:,0])

labelencoder_Y = LabelEncoder()

Y= labelencoder_Y.fit_transform(Y)

# Split the data 

from sklearn.model_selection import train_test_split

X_train,X_test,Y_train,Y_test = train_test_split(X,Y, test_size = 0.2, train_size =0.8, random_state=0)

