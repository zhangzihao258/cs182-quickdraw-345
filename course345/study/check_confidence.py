"""Audit saved decisions at the primary threshold against every preceding prefix."""
import csv
from fixed_confidence import np,O,read,load_predictions,sha,MAIN
def main():
    folder=O/'fixed_confidence'
    meta=read(folder/'manifest.json');q=meta['primary'];hashes={}
    assert sha(folder/'primary_traces.npz')==meta['trace_sha256']
    with (folder/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows={r['model']:r for r in csv.DictReader(f) if float(r['threshold'])==q}
    with np.load(folder/'primary_traces.npz') as z:
        n=z['n'];y=z['y'];end=n.cumsum()-1
        assert len(np.unique(z['ids']))==len(n)
        pos=np.arange(n.sum())-np.repeat(end+1-n,n)+1
        for k,label,p in load_predictions(O,hashes):
            t=z[k+'_stop'];cross=z[k+'_cross'];pred=z[k+'_label'];j=end+t-n
            assert np.all((t>=1)&(t<=n))
            assert np.all(p[pos<np.repeat(t,n)]<q)
            assert np.array_equal(p[j]>=q,cross) and np.all(t[~cross]==n[~cross])
            assert np.array_equal(z[k+'_confidence'],p[j]) and np.array_equal(pred,label[j])
            r=rows[k];assert (pred==y).sum()==int(r['correct']) and np.isclose(t.mean(),float(r['mean_strokes']))
            if k==MAIN:
                for key,mask in [('early',t<n),('last',(t==n)&cross),('fallback',~cross),('reached',cross),('all',t>=1)]:
                    print(key,int(mask.sum()),int((pred[mask]==y[mask]).sum()),round(t[mask].mean(),5),round((pred[mask]==y[mask]).mean(),6))
                print('full',n.mean(),(label[end]==y).mean())
    assert hashes==meta['source_sha256']
    print('confirmed',len(rows),'models,',len(n),'drawings per model')
if __name__=='__main__':main()
