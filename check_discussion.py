"""Verify the values quoted in Section VIII from the stored results."""
import csv, math
def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))
a=read('scaling')[-1]
p=float(a['local_accuracy_h3'])
info=1+p*math.log2(p)+(1-p)*math.log2(1-p)
assert int(a['L'])==2048 and round(100*p,2)==97.17
assert round(100*float(a['local']),3)==.106 and info>.814
print('Fano lower bound in bits:',info)
for name,n,expected in [('local',4096,74.47),('uniform',49,80.06)]:
    row=next(x for x in read('recovery') if x['drive']==name and int(x['count'])==n)
    assert round(float(row['accuracy'])*100,2)==expected
r=next(x for x in read('camera_theory') if float(x['h'])==4)
assert float(r['repeat'])==.5 and round(float(r['two_rates'])*100,2)==99.53
print('All discussion checks passed.')
