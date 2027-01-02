"""Changing volume and breaking the symmetry of the initial field."""
from shape_law import save


if __name__=='__main__':
    save('docs/shape_controls.csv',
         [(n,L,p,0.) for n,L in [(40,8),(32,8),(32,12)]
          for p in (.75,.8,.85,.9)]
         +[(32,16,p,.01) for p in (.75,.8,.85,.9,1.)])
