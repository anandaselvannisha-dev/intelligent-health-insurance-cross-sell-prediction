import pandas as pd
train=pd.read_csv("train.csv")
test=pd.read_csv("test.csv")
print("Training Data:")
print("train.head())
print("Test Data:")
print("test.head())
print("Dataset shape:",train.shape)
print("Columns:",train.colums)
