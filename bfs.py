#bfs 
import numpy as np
import pandas as pd

def best_first_search(graph,start,goal,heuristic,path=[]):
  ol=[(0,start)]
  cl=set()
  cl.add(start)
  while ol:
    ol.sort(key=lambda x:heuristic[x[1]],reverse=True)
    cost,node=ol.pop()
    path.append(node)

    if node==goal:
      return cost,path

    cl.add(node)
    for nb,nb_cost in graph[node]:
      if nb not in cl:
        cl.add(nb)
        ol.append((cost+nb_cost,nb))

  return None

graph={
    'A':[('B',11),('C',14),('D',7)],
    'B': [('A', 11), ('E', 15)],
    'C': [('A', 14), ('E', 8), ('D',18), ('F',10)],
    'D': [('A', 7), ('F', 25), ('C',18)],
    'E': [('B', 15), ('C', 8), ('H',9)],
    'F': [('G', 20), ('C', 10), ('D',25)],
    'G': [],
    'H': [('E',9), ('G',10)]
}

start='A'
goal='G'

heuristic={
    'A':40,
    'B':32,
    'C': 25,
    'D': 35,
    'E': 19,
    'F': 17,
    'G': 0,
    'H': 10
}

result=best_first_search(graph,start,goal,heuristic)
if result:
  print(f"Minimum cost path is {result[1]} with cost {result[0]}")
else:
  print(f"No pth found")


#a*

import numpy as np
import pandas as pd

def a_star(graph,start,goal,h):
  ol=[start]
  cl=set()
  g={start:0}
  parents={start:start}

  while ol:
    ol.sort(key=lambda v:g[v]+h[v])
    n=ol.pop(0)

    if n==goal:
      pr=[]
      while(parents[n]!=n):
        pr.append(n)
        n=parents[n]
      pr.append(start)
      pr.reverse()

      print(f"The cost is {g[goal]} and path is {pr}")
      return pr

    for (m,weight) in graph[n]:
      if m not in ol and m not in cl:
        ol.append(m)
        parents[m]=n
        g[m]=g[n]+weight
      else:
        if g[m] > g[n] + weight:
              g[m] = g[n] + weight
              parents[m] = n
        if m in cl:
          cl.remove(m)
          ol.append(m)

    cl.add(n)

  print("Path not found")
  return None

graph = {
    'S': [('A', 1), ('G', 10)],
    'A': [('B', 2), ('C', 1)],
    'B': [('D', 5)],
    'C': [('D', 3),('G', 4)],
    'D': [('G', 2)]
}

h = {'A': 3, 'B': 4, 'C': 2, 'D': 6, 'G': 0, 'S': 5}

a_star(graph,'S','G',h)


#minmax alpha beta

def alphabeta(depth,nI,maxPlay,values,alpha,beta):
  if depth==3:
    return values[nI]

  if maxPlay:
    best=float('-inf')
    for i in range(2):
      val=alphabeta(depth+1,nI*2+i,False,values,alpha,beta)
      best=max(val,best)
      alpha=max(best,alpha)
      if beta<=alpha:
        break
    return best

  else:
     best=float('inf')
     for i in range(2):
      val=alphabeta(depth+1,nI*2+i,True,values,alpha,beta)
      best=min(val,best)
      beta=min(best,beta)
      if beta<=alpha:
        break
     return best

values=[3,5,2,9,12,5,23,23]

result=alphabeta(0,0,True,values,float('-inf'),float('inf'))
print(f"Optimal value is {result}")

#hill climbing
import random

# Define the objective function
def objective_function(x):
    return -x**2 + 5

# Hill Climbing Algorithm
def hill_climb(max_iterations=1000, step_size=0.1):
    # Start at a random point
    current_x = random.uniform(-10, 10)
    current_value = objective_function(current_x)

    print(f"Start: x = {current_x:.4f}, f(x) = {current_value:.4f}")

    for i in range(max_iterations):
        # Generate a neighboring solution
        neighbor_x = current_x + random.uniform(-step_size, step_size)
        neighbor_value = objective_function(neighbor_x)

        print(f"Iteration {i+1}: Current x = {current_x:.4f}, f(x) = {current_value:.4f} | "
              f"Neighbor x = {neighbor_x:.4f}, f(x) = {neighbor_value:.4f}")

        # If the neighbor is better, move to it
        if neighbor_value > current_value:
            print("  --> Moving to better neighbor")
            current_x = neighbor_x
            current_value = neighbor_value
        else:
            print("  --> Staying at current")

    return current_x, current_value

# Run the algorithm
best_x, best_value = hill_climb(max_iterations=20, step_size=0.5)  # reduced iterations for visibility

print("\nBest solution found:")
print(f"x = {best_x:.4f}")
print(f"f(x) = {best_value:.4f}")
