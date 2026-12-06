print('Week 1 - Code Quality Lab')

'''Code will work without correct indentation syntax 
but best practice and for unforced errors keep to the set format'''

#All variables have been renamed into an understandable code, although individual letters work its harder to read.
def calc(Sector1, Sector2, AllSectors=[]):
    Result = 0
    for Room in Sector1:
        if (Room > 10):
            Result = Result + Room
        else:
            Result = Result - 1
    if Sector2 == True: print("Result is:", Result)
    return Result


data = [1, 5, 12, 20, 3]
result = calc(data, True)
print(result)
