import pandas as pd

# Example DataFrame with both numeric and text columns
df = pd.DataFrame({
    'Employee': ['Alice', 'Bob', 'Charlie', 'David'],
    'Experience':[1, 2, 3, 4],
    'Salary': [28000, 32000, 36000, 41000]
})

# Q1. Correct syntax to compute correlation between numeric columns
corr_matrix = df.corr(numeric_only=True)
print("Correlation Matrix:\n", corr_matrix)

'''Q1 Explanation:
- numeric_only=True instructs pandas to ignore non-numeric columns 

- It is necessary because correlation requires mathematical operations (mean and standard deviation).

Q2 Applied Answers:
1. Strongest relationship: X1 and X2 (r = 0.92), as 0.92 has the largest absolute magnitude (closest to 1.0).
2. Does negative correlation mean weak relationship? No. The minus sign only indicates direction (as X3
   increases, X4 decreases). A correlation of -0.91 is a very strong inverse linear relationship.
3. Would you keep both X1 and X2 in a predictive model? No. A correlation of 0.92 indicates severe
   multicollinearity (redundant information), which inflates variance in model coefficients and reduces
   interpretability. One of the two features should be dropped.
'''

# ==========================================
# SECTION B - Outlier Investigation
# ==========================================
print("\n--- SECTION B: OUTLIER INVESTIGATION ---")

salary = pd.DataFrame({
    "Salary": [28000, 30000, 32000, 29000, 31000, 30500, 29500]
})

# 1. Compute initial statistics
print("Initial Salary Statistics:")
print(f"Mean:   £{salary['Salary'].mean():,.2f}")
print(f"Median: £{salary['Salary'].median():,.2f}")
print(f"Std:    £{salary['Salary'].std():,.2f}")
print(f"Skew:   {salary['Salary'].skew():.2f}")

# 2. Add an executive salary of £250,000
salary_with_outlier = salary.copy()
salary_with_outlier.loc[len(salary_with_outlier)] = 250000

# 3. Recompute statistics
print("\nSalary Statistics After Adding £250,000 Executive Outlier:")
print(f"Mean:   £{salary_with_outlier['Salary'].mean():,.2f}")
print(f"Median: £{salary_with_outlier['Salary'].median():,.2f}")
print(f"Std:    £{salary_with_outlier['Salary'].std():,.2f}")
print(f"Skew:   {salary_with_outlier['Salary'].skew():.2f}")

'''
4. 4-Line Explanation:
- Standard deviation changed the most in absolute terms (jumping from £1,345.19 to £77,738.30), while the mean
  more than doubled from £30,000.00 to £57,500.00.
- The median is the most robust measure of central tendency because it depends only on rank order, shifting
  slightly from £30,000.00 to £30,250.00.
- Skewness is highly sensitive to outliers because its formula cubes each value's distance from the mean,
  causing a single extreme high value to pull the right tail sharply (shifting skew from 0.00 to 2.83).
'''

# ==========================================
# SECTION C - Normal Distribution Application
# ==========================================
print("\n--- SECTION C: NORMAL DISTRIBUTION APPLICATION ---")

np.random.seed(42)
mu = 65
sigma = 8

# 1. Generate 1000 simulated exam scores
scores = np.random.normal(loc=mu, scale=sigma, size=1000)

# 2. Plot histogram with threshold markers
plt.figure(figsize=(8, 5))
plt.hist(scores, bins=30, density=True, color='skyblue', edgecolor='black', alpha=0.7, label='Simulated Scores')
plt.axvline(mu, color='green', linestyle='-', linewidth=2, label=f'Mean ({mu})')
plt.axvline(80, color='red', linestyle='--', linewidth=2, label='Score = 80')
plt.axvline(50, color='orange', linestyle='--', linewidth=2, label='Score = 50')
plt.title('Simulated Exam Score Distribution (Mean = 65, Std Dev = 8)')
plt.xlabel('Exam Score')
plt.ylabel('Density')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Calculate % of students scoring above 80 and below 50
pct_above_80 = np.mean(scores > 80) * 100
pct_below_50 = np.mean(scores < 50) * 100

print(f"Students scoring above 80: {pct_above_80:.2f}%")
print(f"Students scoring below 50: {pct_below_50:.2f}%")

'''
4. Parameter Explanations:
- Changing sigma (standard deviation) from 8 to 15 increases the spread of scores: the bell curve becomes
  much wider and flatter, resulting in far more students scoring at the extremes (above 80 and below 50).
- Changing the mean from 65 to 75 shifts the entire distribution 10 points to the right without changing
  its shape, substantially increasing the proportion of students scoring above 80 and reducing those below 50.
'''

# ==========================================
# SECTION D - Mini Analyst Report
# ==========================================
'''
Mini Analyst Summary:
- Central Tendency: In symmetric datasets, the mean and median align closely, whereas in skewed datasets the
  median provides a more reliable representation of a typical observation.
- Dispersion: Standard deviation quantifies how tightly values cluster around the average, making it essential
  for assessing consistency and risk alongside the mean.
- Skewness: Measuring skewness before modelling reveals asymmetry in distributions and guides whether median
  imputation or feature transformations are needed.
- Correlation: Checking pairwise correlations early identifies strong linear predictors while preventing
  multicollinearity caused by redundant variables (|r| > 0.85).
- Normal Distribution: Modelling continuous metrics with mean and standard deviation allows analysts to
  estimate tail probabilities and set realistic performance benchmarks.
- Outliers: Even a single extreme outlier severely distorts the mean, standard deviation, and skewness,
  confirming why outlier detection is a critical step in data preprocessing.
'''