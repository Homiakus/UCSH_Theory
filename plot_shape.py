"""Display continuum lower-bound scaling separately from finite lattice data."""
import csv
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'shape','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,(a,b) = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
v = np.geomspace(1,.001,60)
for p,color in zip((.75,.8,.85,.9,1.),('#6c7380','#b65727','#a54176','#175594','#008571')):
    a.plot(1/v,v**(1-4*p/3),color=color,label=f'p = {p:g}',lw=2)
a.set(xscale='log',xlabel='Во сколько раз уменьшен объём',ylabel='Рост нижней границы, раз')
a.set_title('Гладкое поле при фиксированном заряде',loc='left')
a.legend(frameon=False,ncol=2)
with open('docs/shape_law.csv') as f:
    rows = list(csv.DictReader(f))
states = [('ok','#008571','Q = 1, малый градиент'),('grad','#b65727','Большой градиент'),
          ('zero','#175594','Q = 0'),('missing','#a6acb6','Заряд не определён')]
for r in rows:
    x = round((float(r['p'])-.7)/.05)
    y = (int(r['n'])-24)//8
    key = ('missing' if not r['q'] else 'grad' if float(r['gradient'])>=1e-4
           else 'zero' if r['q']=='0' else 'ok')
    color = dict((k,c) for k,c,_ in states)[key]
    b.add_patch(plt.Rectangle((x-.47,y-.46),.94,.92,color=color))
    if key=='ok':
        b.text(x,y,format(float(r['radius']),'.2f'),color='white',ha='center',va='center')
b.set(xlim=(-.5,5.5),ylim=(-.5,2.5),xticks=range(6),xticklabels=['0.70','0.75','0.80','0.85','0.90','1'],
      yticks=range(3),yticklabels=['24³','32³','40³'],xlabel='Показатель p')
b.set_title('Свободная форма · радиус при L = 16',loc='left')
b.legend(handles=[plt.Rectangle((0,0),1,1,color=c,label=l) for k,c,l in states],
         loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,fontsize=9)
fig.savefig('docs/shape_law.svg',metadata={'Date':None})
