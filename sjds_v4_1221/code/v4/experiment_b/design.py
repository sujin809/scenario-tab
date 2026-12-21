from v4.experiment_a.setup import *
D=Path(__file__).parent
spec={'adult':('age','income','>50K',58),'default':('AGE','default','yes',49),'shoppers':('Administrative','Revenue','True',7)}
def loc(m,s):return D/m/str(s)
def mask(x,c):return x[list(c)].eq(pd.Series(c)).all(axis=1)
