"""Optional plot using the last axial relaxation for each charge."""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'charges','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#b8c5cc','axes.titleweight':'bold'})
fig,(a,b) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
x = np.vstack([np.loadtxt('docs/'+p+'.csv',delimiter=',',skiprows=1)
               for p in ('charge_scan','charge_high')])
charges = np.arange(1,9)
rows = np.stack([x[x[:,2]==q][-1] for q in charges])
a.bar(charges,rows[:,4],label='Градиентный член',color='#175594')
a.bar(charges,rows[:,5],bottom=rows[:,4],label='Член Скирма',color='#089582')
a.set_title('Энергия после релаксации',loc='left')
a.legend(frameon=False)
b.errorbar(charges,rows[:,17],yerr=[rows[:,17]-rows[:,14],rows[:,16]-rows[:,17]],
           fmt='o',color='#175594',capsize=5,label='Среднее и диапазон по осям')
b.set_title('Инерция жёсткого переноса',loc='left')
b.set_ylim(bottom=0)
b.legend(frameon=False)
for ax in (a,b):
    ax.set_xticks(charges)
    ax.set_xlabel('Заряд Q')
    ax.grid(axis='y',color='#e3e9ee')
    ax.set_axisbelow(True)
fig.savefig('docs/charges.svg',metadata={'Date':None})
