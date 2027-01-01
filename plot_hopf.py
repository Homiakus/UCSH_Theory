"""Optional visualization of the two charge diagnostics."""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'hopf','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
x = np.loadtxt('docs/hopf_scale.csv',delimiter=',',skiprows=1)
d = np.loadtxt('docs/hopf_dynamic.csv',delimiter=',',skiprows=1)[:13]
for ax in axes:
    ax.grid(color='#e3e9ee')
    ax.set_xlabel('Время, усл. ед.')
    ax.set_axisbelow(True)
    ax.set_ylim(-.04,1.08)
a,b = axes
a.set_title('Одинаковый радиус R = 15',loc='left')
a.set_ylabel('Оценка заряда Хопфа')
a.plot(d[:,5],d[:,8],'o-',color='#175594',label='Интеграл, шаг 1',ms=4)
s = x[x[:,2]<1]
a.plot(s[:,4],s[:,8],'s-',color='#008271',label='Интеграл, шаг 2/3',ms=4)
a.scatter(s[:,4],s[:,5],marker='x',color='#b44b23',label='Степень, обе сетки')
a.axvspan(64,72,color='#e8edf1',zorder=-1)
b.set_title('Увеличенный радиус R = 23',loc='left')
s = x[x[:,2]==1]
b.plot(s[:,4],s[:,8],'o-',color='#175594',label='Интеграл, шаг 1',ms=3)
b.scatter(s[:,4],s[:,5],marker='x',color='#b44b23',label='Степень, шаг 1')
b.axvspan(160,168,color='#e8edf1',zorder=-1)
for ax in axes:
    ax.legend(loc='lower left',frameon=False)
fig.savefig('docs/hopf.svg',metadata={'Date':None})
