from history_fit import *
def main():
    d,gs=data();a=prepare.verify()
    ix=gs['eval'];y=d['y'][ix]
    jj=np.flatnonzero(a['role']==3)
    np.testing.assert_array_equal(a['ids'][jj],d['ids'][ix])
    np.testing.assert_array_equal(a['y'][jj],y)
    label=read(prepare.B/'labels.json')
    assert len(label)==345
    r=replay(d,ix,frozen(5512)[0])
    with np.load(H/'private5512.npz') as f:
        t0=f['3_Mori'].astype(int);t1=f['3_HistoryMori'].astype(int)
    p,q=[r['pred'][r['start']+t-1] for t in (t0,t1)]
    a0,a1=p==y,q==y
    assert (a1.sum()-a0.sum())==140
    groups=[('wait_fix',(t1==t0+1)&(~a0)&a1),('save_right',(t1==t0-1)&a0&a1),
            ('early_miss',(t1==t0-1)&a0&~a1),('wait_miss',(t1==t0+1)&a0&~a1)]
    sample=[];pix=[]
    for key,m in groups:
        eligible=np.flatnonzero(m&(r['n']>np.maximum(t0,t1)))
        assert len(eligible)>0
        i=eligible[len(eligible)//2]
        sk=prepare.drawing(a,jj[i])
        sample.append(dict(type=key,eligible=len(eligible),eval_row=int(i),n=len(sk),true=label[y[i]],
             mori_t=int(t0[i]),mori=label[p[i]],new_t=int(t1[i]),new=label[q[i]]))
        pix.append([prepare.render(sk,k) for k in [t0[i],t1[i],len(sk)]])
    print(sample)
    dumpx('cases.json',sample)
    np.save(E/'case_pixels_private.npy',np.array(pix))
if __name__=='__main__':main()
