"""One row per initial condition, using the finest completed run."""
from collections import Counter
import csv
from itertools import groupby

with open('docs/pulse_results.csv') as f:
    rows = {}
    for r in csv.DictReader(f):
        key = tuple(float(r[k]) for k in 'energy radius width k tilt node'.split())
        if '!' not in r['timeline'] and (key not in rows or float(r['dt'])<float(rows[key]['dt'])):
            rows[key] = r
assert len(rows)==96
print(Counter(''.join(r['timeline'] for r in rows.values())))
colors = {'N':'#d6e7ee','B':'#c56629','Z':'#006e65','P':'#822594','?':'#999','O':'#111'}
with open('docs/pulse_map.svg','w') as f:
    def emit(s):
        print(s,file=f)
    emit('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="750" viewBox="0 0 900 750">')
    emit('<rect width="900" height="750" fill="white"/><g font-family="sans-serif" font-size="15" fill="#152b42">')
    emit('<text x="24" y="32" font-size="22" font-weight="bold">96 кольцевых импульсов · каждый ряд — один опыт</text>')
    for x,c,title in [(24,'N','Северная полусфера'),(252,'B','Разрез занят'),(440,'Z','Заряды (0, 0)'),(630,'P','Пара (+1, −1) или (−1, +1)')]:
        emit(f'<rect x="{x}" y="53" width="15" height="15" fill="{colors[c]}"/><text x="{x+21}" y="66">{title}</text>')
    for i,(key,r) in enumerate(sorted(rows.items())):
        y = 94+6*i+12*(i//32)
        if i%32==0:
            emit(f'<text x="16" y="{y+98}">E = {key[0]:g}</text>')
        x = 112
        for c,g in groupby(r['timeline']):
            w = 30*len(list(g))
            emit(f'<rect x="{x}" y="{y}" width="{w}" height="5.6" fill="{colors[c]}"/>')
            x += w
    for t in range(13):
        emit(f'<text x="{127+60*t}" y="715" text-anchor="middle">{t}</text>')
    emit('<text x="455" y="741">Время</text></g></svg>')
