import numpy as np
from numpy.ma.extras import average

#a = np.array([2, 3, 4])
#print(a)
#print(a.dtype)
#b = np.array([1.2, 3.5, 5.1])
#print(b.dtype)
#c = np.array ([[1,2], [3,4]], dtype=int) #can be any dtype such as complex, float, int
#print(c)

#zeros = np.zeros((3,4))
#print(zeros)

#ones = np.ones((2, 3), dtype=np.int16)
#print(ones)

#x = np.empty((2, 3))
#print(x)

#x = np.arange(10, 40, 5) 
#y = np.linspace(0, 90, 9)

#print(x)
#print(y)


#from numpy import pi
#x = np.linspace(0, 2*pi, 100)
#y = np.sin(x)

#print(y)

#a = 6 * 3


#print(a)

scores = np.array([
[55, 62, 71, 68],
[78, 85, 88, 90],
[45, 50, 48, 52],
[90, 92, 94, 96],
[60, 65, 70, 75]
])

#print(scores.shape) #.shape shows rows x columns
#print("Assessments", np.average(scores, axis=0))
#print("Students", np.average(scores, axis=1))

#print(np.sum(scores[1] >= 70))
print(np.sum(scores >= 70, axis=1))
#print(np.sum(scores >= 40, axis=1))