import numpy as np

scores = np.array([
[55, 62, 71, 68],
[78, 85, 88, 90],
[45, 50, 48, 52],
[90, 92, 94, 96],
[60, 65, 70, 75]
])

#Task 1
shape = scores.shape
print(shape)
#5 students
#4 assessments

#Task 2
print("Students", np.average(scores, axis=1))
print("Assessments", np.average(scores, axis=0))

#Task 3
print(np.sum(scores[1] >= 40))
print(np.sum(scores >= 40, axis=1))

#Task 4
print(np.sum(scores[1] >= 70), np.average(scores[1]))
print(np.sum(scores >= 70, axis=1))

passed = scores[scores >= 70]
print("Scores >= 70:", passed)
print("Average of passed scores:", np.average(passed))

for i, row in enumerate(scores):
    count = np.sum(row >= 70)
    if count > 0:
        print(f"Student {i + 1}: {count} tests >= 70 | Average: {np.average(row):.2f}")

#counts the individual scores for each student - change to 40
# would show all students details as everyone scored more than 40.

#task 5 - normalisation
#basically reversing the percentage calulation.
norm_scores = (scores - np.min(scores)) / (np.max(scores) - np.min(scores))
print(np.round(norm_scores, 2))

#task 6
# 1. Extract all scores above the overall mean
overall_mean = np.mean(scores)
above_mean_scores = scores[scores > overall_mean]

# 2. Count how many such scores exist
count = len(above_mean_scores)  # or np.sum(scores > overall_mean)

print(f"Overall mean: {overall_mean}")
print(f"Scores above mean: {above_mean_scores}")
print(f"Count: {count}")

#task 7
#python lists require nested loops to inspect rows and columns individually.
#Numpy allows for vectorisation and can apply math to the whole grid at once.
#Numpy also allows for axis control making it much faster than python lists.

#min-max normalisation would be very error prone using standard lists. this would be the most tedious.