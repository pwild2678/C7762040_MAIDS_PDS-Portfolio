import pandas as pd
import numpy as np
'''
# using list
product_data=[['e-book', 2000], ['plants', 6000], ['Pencil', 3000]] # 2d list, similar to 2d array
indexes=[1,2,3]
columns_name=['product', 'unit_sold']
product_df = pd.DataFrame(data=product_data, index=indexes, columns=columns_name)
print(product_df)


product_data={'product': ['e-book', 'plants', 'Pencil'], 'unit_sold': [2000, 5000, 3000]}
product_df = pd.DataFrame(data=product_data)
print(product_df)


# using numpy array
products = np.array([['','product','unit_sold'], [1, 'E-book',2000],
                     [2, 'Plants', 6000], [3, 'Pencil', 3000]])

product_pf = pd.DataFrame(data=products[1:,1:],index=products[1:,0 ],
                          columns=products[0,1:])
print(product_pf) # output is same as of first case


df = pd.read_csv('dirtydata.csv')
print(df.head(10))

#Print information about the data:
print(df.info())
print(df.isna().sum())
print(df.duplicated())


df = pd.read_csv('dirtydata.csv')

new_df = df.dropna()

print(new_df.to_string())


df = pd.read_csv('dirtydata.csv')

df_new = df.fillna(130)

print(df_new.to_string())


df = pd.read_csv('dirtydata.csv')
df_new = df["Calories"].fillna(130)

print(df_new.to_string())

#mean
df = pd.read_csv('dirtydata.csv')

x = df["Calories"].mean()

df["Calories"] = df["Calories"].fillna(x) #corrected fillna code
print(x) #show the mean
print ("") #line break
print(df.to_string())


#median
df = pd.read_csv('dirtydata.csv')

x = df["Calories"].median()

df["Calories"] = df["Calories"].fillna(x)
print(x) #show the median
print ("") #line break
print(df.to_string())


#mode
df = pd.read_csv('dirtydata.csv')
x = df["Calories"].mode()[0]
df["Calories"] = df["Calories"].fillna(x)
print(x) #show the mode
print ("") #line break
print(df.to_string())


'''
df = pd.read_csv('../data/dirtydata.csv')
df['Date'] = pd.to_datetime(df['Date'], format='mixed') #add format mixed to show correctly.
df.dropna(subset=['Date'], inplace = True) # remove nat line
df.loc[7, 'Duration'] = 45
for x in df.index:
  if df.loc[x, "Duration"] > 120: # changed from 120 to allow for the data set.
    df.drop(x, inplace = True)
df.drop_duplicates(inplace = True)
print(df.to_string())


