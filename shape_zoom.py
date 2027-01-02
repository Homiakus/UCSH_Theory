"""Resolution probe near the critical exponent, in a smaller box."""
from shape_law import save


if __name__=='__main__':
    save('docs/shape_zoom.csv',[(n,4,p,0.) for n in (32,40) for p in (.75,.8,.825)])
