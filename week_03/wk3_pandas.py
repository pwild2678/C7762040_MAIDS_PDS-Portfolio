import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import pandas as pd
import seaborn as sns

df = sns.load_dataset('tips')
print(df.to_string()) #to_string bypasses the truncation rule
print(df.head())

print(df.shape) #244 rows, 7 columns
print(df.columns)
print(df.dtypes) # total_bill, tip, and size columns are numeric. sex, smoker, day, and time are all categorical
print(df.info())

print(df[['total_bill', 'tip', 'day', 'time']].head())

print(df.iloc[0])

print(df.loc[10:20])

print(df.loc[2:5, ['total_bill', 'tip', 'size']])

print(df.loc[239:244]) #last 5 rows
print(df.tail(5)) #also last 5 rows

print(df.loc[20:30, ['total_bill', 'size']]) #Select rows 20 to 30 and columns total_bill and size

print(df[df['day'] == 'Sat'])
print(df[(df['day'] == 'Sun') & (df['total_bill'] > 20)])

print(df.query("day == 'Sun' and total_bill > 20"))

print(df.query("time == 'Dinner' and total_bill > 25")) #Find all Dinner records where total_bill > 25
print(df[(df['time'] == 'Dinner') & (df['total_bill'] > 25)]) #Find all Dinner records where total_bill > 25


match_male = len(df[(df['sex'] == 'Male')]) #count male
match_female = len(df[(df['sex'] == 'Female')]) #count female
match_lunch = len(df[df['time'] == 'Lunch']) #count lunch
print(match_male, "tipping customers where Male")
print(match_female, "tipping customers where Female")
print(match_lunch, "tipping customers where eating Lunch")

lunching_males = len(df[(df['time'] == 'Lunch') & (df['sex'] == 'Male')]) #how many rows match males at lunch
print(lunching_males, "tipping customers where Male and eating Lunch")

print(df.describe()) #totals, means, max, mins etc

print(df.groupby('day')['tip'].mean()) #list day tips and average each day
print(df.groupby('sex')[['total_bill', 'tip']].mean())

high_tip_day = (df.groupby('day')['tip'].mean().idxmax())
print(high_tip_day, "is the day with the highest average tips.") #highest average tip day

print(df.groupby('time')['total_bill'].mean().idxmax(), "is the time with the highest average bill.") #group of meal by total average bill

high_avg_bill = (df.groupby('time')['total_bill'].mean().idxmax()) #same thing but to create a variable
print(high_avg_bill, "is the time with the highest average bill.")
