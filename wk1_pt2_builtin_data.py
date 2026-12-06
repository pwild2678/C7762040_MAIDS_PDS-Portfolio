import pandas as pd
import seaborn as sns

iris = sns.load_dataset("iris")

shape = iris.shape
columns = iris.columns
dtypes = iris.dtypes
info = iris.info

print(shape)
print(columns)
print(dtypes)
print(info)

toprow = iris.iloc[0]
row1020 = iris.iloc[10:21] #changed to 21 to count for attribute row
svp = iris[['sepal_length', 'petal_length']]

print('Top Row:\n',toprow) #\n for line spacing
print('\n Rows 10 - 20:\n',row1020)
print(svp)

setosa = iris[iris['species'] == 'setosa'] # filter all rows with setosa under species column.
sepal_5 = iris[iris['sepal_length'] > 5.0] #filters all rows with a sepal length more than 5
ss_both = iris[(iris['sepal_length'] > 5.0) & (iris['species'] == 'setosa')] #Filter 2x conditions with AND (&)

print(setosa)
print('\n',sepal_5)

print('\n',ss_both)

missing = iris.isna().sum()

print(missing)
'''Understanding data before modelling is required to be aware of what the results are actually going to offer.
If the integrity of the data is correct and whether or not it needs cleaning.

Filtering and selecting depends how precise you wish to be.

Pre-questioning source of the data, validity before analysis.'''