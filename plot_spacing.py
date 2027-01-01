"""Plot the same 306 timestamps at three spatial resolutions."""
import csv
from collections import defaultdict

colors = {'B':'#526782','S':'#087b72','Z':'#cf6128'}
with open('docs/spacing.svg','w') as f:
    def emit(s):
        print(s,file=f)

    emit('<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="802" viewBox="0 0 1040 802">')
    emit('<rect width="1040" height="802" fill="white"/><g font-family="sans-serif" font-size="14" fill="#192e45">')
    emit('<text x="30" y="34" font-size="22" font-weight="bold">306 снимков при разном пространственном шаге</text>')
    for x,k,title in [(30,'B','Заряд не определён'),(246,'S','Южный полюс исключён'),(485,'Z','Нулевые заряды групп')]:
        emit(f'<rect x="{x}" y="55" width="13" height="13" fill="{colors[k]}"/><text x="{x+19}" y="67">{title}</text>')
    emit('<text x="735" y="67">Белый фон — вне выборки</text>')
    for i,(n,step) in enumerate([(24,'1'),(36,'2/3'),(48,'1/2')]):
        x = 56+328*i
        emit(f'<text x="{x}" y="110" font-size="17" font-weight="bold">{n}³    ·    h = {step}</text>')
        with open(f'docs/spacing_{n}.csv') as source:
            rows = list(csv.DictReader(source))
        for t in range(0,13,2):
            a = x+24*t
            emit(f'<path d="M{a} 128v624" stroke="#e2e8ee"/><text x="{a}" y="772" text-anchor="middle">{t}</text>')
        for j in range(0,97,8):
            b = 128+6.5*j
            emit(f'<path d="M{x} {b}h288" stroke="#dae2eb"/>')
            if not i and j:
                emit(f'<text x="42" y="{b}" text-anchor="end">{j}</text>')
        marks = defaultdict(list)
        for r in rows:
            a = x+24*float(r['t'])-5
            b = 128+6.5*(int(r['id'])-1)
            marks[r['state']].append(f'M{a:g} {b:g}h10v5.5h-10z')
        for k,parts in marks.items():
            emit(f'<path fill="{colors[k]}" d="{"".join(parts)}"/>')
    emit('<text x="20" y="116">ID</text><text x="484" y="795">Время</text></g></svg>')
