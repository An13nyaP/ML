#3d
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

df=sns.load_dataset('iris')
print(df.columns)
x=df['sepal_length']
y=df['petal_length']
z=df['petal_width']

ax=plt.axes(projection='3d')
ax.plot_trisurf(x, y, z, cmap="jet")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("3D PLOT")
plt.show()

#scatter
plt.scatter(x, y, c=z, cmap="jet")
plt.show()

#contour
import seaborn as sns 
import matplotlib.pyplot as plt

df=sns.load_dataset('iris')
x=df['sepal_length']
y=df['petal_length']
z=df['petal_width']

contour=plt.tricontour(x, y, z, levels=20, cmap="jet")
plt.colorbar(contour, label="colors encoded")
plt.show

#heatmap
import seaborn as sns 
import numpy as np 
import matplotlib.pyplot as plt

df=sns.load_dataset('iris')
plt.figure(figsize=(6,4))
sns.heatmap(df[['sepal_length', 'petal_length', 'sepal_width', 'petal_width']].corr(), annot=True, cmap="Blues")
plt.show()

#boxplot
import seaborn as sns 
import numpy as np 
import matplotlib.pyplot as plt

df=sns.load_dataset('iris')
plt.boxplot([df['sepal_length'], df['sepal_width'], df['petal_length']])
plt.xticks([1,2,3], ['SL', 'SW', 'PL'])
plt.show()
