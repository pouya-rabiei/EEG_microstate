"""Draw polarity-aligned group maps. Keep the manual pooled labels fixed."""
from backfit_run1 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

def normalize(x):
    x=x-x.mean(axis=1,keepdims=True)
    return x/np.linalg.norm(x,axis=1,keepdims=True)

out=BASE/'Results'
figs=BASE/'Figures'
figs.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
pooled={}
for k in ORDERS:
    model=joblib.load(P/'pooled_model_k5_final.joblib' if k==5 else destination(k)/'pooled_labeled.joblib')
    maps=model.cluster_centers_
    np.testing.assert_array_equal(maps,np.load(P/f'pooled_microstates_k{k}.npy').T[ORDERS[k]])
    channels=list(model.info['ch_names'])
    assert channels==pd.read_csv(P/'pooled_common_channels.csv').channel.to_list()
    pooled[k]=normalize(maps)
    if k==5:continue
    folder=out/f'k{k}';folder.mkdir(exist_ok=True)
    states=list('ABCDEF'[:k])
    rows=[];data=[]
    for g in ['Pooled']+list(GROUPS):
        if g=='Pooled':
            p=P;prefix='pooled'
            ordered=pooled[k]
            order=ORDERS[k]; cor=np.ones(k)
        else:
            p=groupdir(g);prefix='group'
            names=joblib.load(p/'group_level_info.joblib')['ch_names']
            x=np.load(p/f'group_microstates_k{k}.npy').T[:,[names.index(c) for c in channels]]
            x=normalize(x)
            r=pooled[k]@x.T
            ii,order=linear_sum_assignment(-np.abs(r))
            assert np.array_equal(ii,np.arange(k))
            cor=r[ii,order]
            ordered=x[order]*np.sign(cor)[:,None]
        fit=pd.read_csv(p/f'{prefix}_GEV_elbow_selection_table.csv')
        gev=fit.loc[fit.k==k,'GEV'].item()
        name=g.replace('CBPCE','CBPEC').replace('CBPOE','CBPEO')
        data.append((name,ordered,gev))
        for state,idx,c in zip(states,order,cor):rows.append([name,state,idx,c,abs(c),gev])
    pd.DataFrame(rows,columns=['Group','Microstate','Original_cluster','Signed_r','Abs_r','GEV']).to_csv(folder/'map_matching.csv',index=False)
    fig,axes=plt.subplots(9,k,figsize=(2.05+1.38*k,12.96))
    fig.subplots_adjust(left=1.97/(2.05+1.38*k),right=.994,bottom=.005,top=.959,hspace=.03,wspace=.025)
    for i,(name,grid,gev) in enumerate(data):
        for j,ax in enumerate(axes[i]):
            mne.viz.plot_topomap(grid[j],model.info,axes=ax,sensors=False,contours=0,show=False,cmap='RdBu_r')
            if not i:ax.set_title(states[j],weight='bold',fontsize=17,pad=5)
            if not j:
                ax.text(-.08,.59,name,ha='right',va='center',fontsize=15,weight='bold',transform=ax.transAxes)
                ax.text(-.08,.38,f'GEV {100*gev:.2f}%',ha='right',va='center',fontsize=12,transform=ax.transAxes)
    for ext in ('png','pdf'):
        fig.savefig(figs/f'Fig_S{15 if k==4 else 16}_k{k}.{ext}',dpi=320,bbox_inches='tight',pad_inches=.05,facecolor='white')
    plt.close(fig)
rows=[]
for k,l in [(4,5),(4,6),(5,6)]:
    matrix=pooled[k]@pooled[l].T
    for i,j in np.ndindex(matrix.shape):
        rows.append([k,l,'ABCDEF'[i],'ABCDEF'[j],matrix[i,j],abs(matrix[i,j]),i==j,j==np.argmax(abs(matrix[i]))])
pd.DataFrame(rows,columns=['k1','k2','state1','state2','r','abs_r','same_label','best_match']).to_csv(out/'pooled_correlations.csv',index=False)
