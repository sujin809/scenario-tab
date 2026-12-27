from tasks import *
from scipy.optimize import linear_sum_assignment
import json
def link(d):
    # One different event per group, maximizing geometric mean of relative historical frequency;
    # skipping is allowed when there is no event with lift >1, or <100 historical cases.
    score=d.pivot(index='group',columns='task',values='lift').reindex(columns=tasks).values
    sup=d.pivot(index='group',columns='task',values='people').reindex(columns=tasks).values
    gain=np.where((sup>=100)&(score>1),np.log(np.maximum(score,1.e-8)), -np.inf)
    i,j=linear_sum_assignment(np.c_[gain,np.zeros((5,5))],maximize=True)
    return {int(g):tasks[t] for g,t in zip(i,j) if t<5}
if __name__=='__main__':
    d=pd.read_csv('audit/history.csv')
    mapping=link(d)
    print(mapping)
    Path('audit/mapping.json').write_text(json.dumps(mapping))
