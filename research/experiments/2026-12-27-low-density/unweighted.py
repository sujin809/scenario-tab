"""A companion that does not use UMAP to choose generated rows."""
from figures_20k import *
from scipy.spatial import cKDTree
if __name__=='__main__':
    t=pd.read_csv(ROOT/'results/coverage.csv')
    sheet=plt.figure(figsize=(14,16.25))
    for i,n in enumerate(['Credit','Adult','Shoppers']):
        row=t[(t.dataset==n)&(t.arm=='absent')].iloc[0]
        a=read(n)
        a['type2']=np.load(LOW/n/'absent.npy')
        a['unseen']=cKDTree(a['type1']).query(a['type2'],k=[30])[0].ravel()>=row.radius
        assert a['unseen'].sum()==row.low_count
        render(row,split=True,sheet=sheet,index=i,arrays=a,labels=tags)
    sheet.text(.5,.928,'Sampled without UMAP selection',ha='center',va='center',fontsize=13,color=INK)
    sheet.savefig(ROOT/'No_density_selection.pdf',dpi=300)
    sheet.savefig(FIG/'No_density_selection.png',dpi=210)
    plt.close(sheet)
