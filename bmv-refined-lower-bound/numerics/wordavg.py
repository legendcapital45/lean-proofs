import numpy as np
def word_avg(X,Y,p,q):
    """Average of Tr W over all words with p letters X and q letters Y (stable normalized recursion)."""
    d=X.shape[0]; I=np.eye(d,dtype=complex)
    row=[I]
    for j in range(1,q+1): row.append(Y@row[-1])          # avg_{0,j} = Y^j
    for i in range(1,p+1):
        new=[X@row[0]]                                     # avg_{i,0} = X^i
        for j in range(1,q+1):
            new.append((i/(i+j))*(X@row[j])+(j/(i+j))*(Y@new[j-1]))
        row=new
    return np.trace(row[q]).real
