"""Optional scale and perturbation charts."""
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'skyrme','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,(a,b) = plt.subplots(1,2,figsize=(11,4),layout='constrained')
x = np.loadtxt('docs/skyrme_scale.csv',delimiter=',',skiprows=1)
x = x[x[:,0]==1]
for i,label,color in [(2,'Градиентный член','#c34b24'),(3,'Член Скирма','#008271'),(4,'Сумма','#175594')]:
    a.plot(x[:,1],x[:,i],'.-',color=color,label=label)
a.set_title('Заряд 1 до релаксации',loc='left')
a.set_xlabel('Радиус начального профиля')
a.set_ylabel('Энергия, усл. ед.')
a.legend(frameon=False,loc='center right')
x = np.loadtxt('docs/skyrme_motion.csv',delimiter=',',skiprows=1)
x = x[(x[:,0]==.5)&(x[:,1]==42)&(x[:,2]==.125)]
b.plot(x[:,3],x[:,11],'o-',color='#175594',label='Степень после выбора фазы',ms=4)
b.plot(x[:,3],x[:,10],'.-',color='#008271',label='Интегральная оценка')
b.scatter(x[:,3],x[:,8],color='#c34b24',marker='x',label='Без сглаживания фазы')
b.set_title('Толчок с энергией 50% от исходной',loc='left')
b.set_xlabel('Время, усл. ед.')
b.set_ylabel('Оценка заряда')
b.legend(loc='lower left',frameon=False)
for ax in (a,b):
    ax.grid(color='#e3e9ee')
    ax.set_axisbelow(True)
fig.savefig('docs/skyrme.svg',metadata={'Date':None})
