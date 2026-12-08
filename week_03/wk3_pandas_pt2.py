import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import pandas as pd
import seaborn as sns

df = sns.load_dataset('titanic')
print(df.head())

#task 1
shape = df.shape
columns = df.columns

print(shape)
print(columns)
print(df.head()) #print first 5 rows

#task 2
# 1) Check missing values per column
missing_counts = df.isna().sum()
print("Missing values per column:")
print(missing_counts)

# 2) Identify which columns contain missing values
cols_with_missing = df.columns[df.isna().any()].tolist()
print("\nColumns with missing values:", cols_with_missing)

# 3. Fill missing ages with the median
df['age'] = df['age'].fillna(df['age'].median())

# 3b. Drop rows where selected critical columns have missing values
df = df.dropna(subset=['embarked'])  # Replace 'Embarked' with your selected column(s)
df = df.drop(columns=['deck']) #Drop the 'deck' column (688 missing - too sparse to keep)

# 3b. Preview the first 5 rows of the cleaned data
print(df.head())

# 3b. Verify that missing values have been handled
print("\nRemaining missing values per column:")
print(df.isna().sum())

# 3b. Check the new shape (rows, columns) of the dataset
print("\nNew dataset shape:", df.shape)

#task 3
survived_sex = df.groupby('sex')['survived'].mean()
survived_class = df.groupby('class')['survived'].mean()
survived_town = df.groupby('embark_town')['survived'].mean()

print(survived_sex)
print(survived_class)
print(survived_town)

#task 4
all_females = df[df['sex'] == 'female']
first_female = df[(df['sex'] == 'female') & (df['class'] == 'First')]
pct_of_females = (len(first_female) / len(all_females)) * 100

print(first_female.head())
print("Females in First Class:", len(first_female))
print(f"First-class females: {len(first_female)} out of {len(all_females)} females onboard ({pct_of_females:.2f}%)")

under16 = df[(df['age'] <16 ) & (df['alive'] == 'yes')]
print("Survivors under 16 years old:", len(under16))
print(under16)

all_males = df[df['sex'] == 'male']
third_alive_male = df[(df['sex'] == 'male') & (df['class'] == 'Third') & (df['alive'] == 'yes')]
pct_of_males = (len(third_alive_male) / len(all_males)) * 100

print(third_alive_male.head())
print("Males in Third Class survivors:", len(third_alive_male))
print(f"Third-class surviving males: {len(third_alive_male)} out of {len(all_males)} males onboard ({pct_of_males:.2f}%)")

#task 5
df['age_group'] = 'adult'
df.loc[df['age'] < 16, 'age_group'] = 'child'

print(df.columns)

# View the first 5 rows of df (scroll right to see 'age_group')
print(df.head())

survival_rate = df.groupby('age_group')['survived'].mean()
print(survival_rate)

# Survival rate formatted as a percentage
survival_pct = df.groupby('age_group')['survived'].mean() * 100
print("\nSurvival rate (%):", survival_pct.round(2))

#Task6
summary = (
    df.groupby(['class', 'sex'], observed=False)['survived']
    .agg(passenger_count='count', survival_rate='mean')
    .sort_values(by='survival_rate', ascending=False)
)

# Convert survival_rate to a clean percentage
summary['survival_rate (%)'] = (summary['survival_rate'] * 100).round(2)

print(summary)

#task7

final_df = (
    df.groupby(['sex', 'class'], observed=False)['survived']
    .agg(passenger_count='count', survival_rate='mean')
    .reset_index()
    .sort_values(by='survival_rate', ascending=False)
    .reset_index(drop=True)
)

# Format survival_rate as a clean percentage (e.g., 96.7%) for presentation
final_df['survival_rate'] = (final_df['survival_rate'] * 100).round(1)

print(final_df)
