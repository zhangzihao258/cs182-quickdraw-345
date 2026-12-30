"""CPU-only checks on masks, order, heads, and saved optimizer state. Run from long50."""
from study.af52_train import *
from study.af52_eval import features,stop
@torch.no_grad()
def check():
    torch.set_num_threads(2)
    u=torch.tensor([[[1.,1,0],[3.,1,1],[4.,2,0],[4.,5,1],[98.,54,1]]])
    n=torch.tensor([4]);v=u.clone();v[0,4]=torch.tensor([-65.,-91.,0])
    expect,_=seq.point_features(u,n)
    for arm in ['B','B_no_number','B_no_heading','B_no_both']:
        net=net_for('transformer',arm).eval()
        observed=[]
        net.embed.register_forward_pre_hook(lambda m,args:observed.append(args[0]))
        y=net(u,n)
        torch.testing.assert_close(y,net(v,n))
        x=expect.clone()
        if arm in ('B_no_number','B_no_both'):x[:,:,11]=0
        if arm in ('B_no_heading','B_no_both'):x[:,:,2:4]=0;x[:,:,6:8]=0
        torch.testing.assert_close(x,observed[0])
    flipped=False
    for i in range(20):
        w=permute(u,n,i)
        flipped |= torch.equal(w,u[:,[2,3,0,1,4]])
        assert torch.equal(w,u) or torch.equal(w,u[:,[2,3,0,1,4]])
    assert flipped
    x=torch.randn(1,1,128,128)
    y=net_for('resnet18','B').eval()(x.expand(-1,2,-1,-1).contiguous())
    for a in EXTRAS['resnet18']:
        extra=planes(u,n,a)
        torch.testing.assert_close(extra,planes(v,n,a))
        assert bool(extra[:,0].abs().sum())==(a in ('B_order','B_both'))
        assert bool(extra[:,1:].abs().sum())==(a in ('B_heading','B_both'))
        q=net_for('resnet18',a).eval()(torch.cat([x,extra],1))
        torch.testing.assert_close(q,y,atol=.0002,rtol=.0002)
    t=np.array([1,2,3,1,2])
    c=np.arange(5)[None,:].repeat(5,0)
    p=np.array([[.4,.2,.1,.05,.02]]*5)
    z=features(t,c,p)
    assert not z[[0,3],8:].any()
    p[2]=[.8,.05,.03,.01,.01];c[2]=[1,2,4,3,0]
    np.testing.assert_array_equal(z[[0,1,3,4]],features(t,c,p)[[0,1,3,4]])
    ix,h=stop(np.array([3,2,1]),np.array([.1,.8,.91,.55,.75,.8]),.8)
    assert ix.tolist()==[1,4,5] and h.tolist()==[True,False,True]
    checked=[]
    for m,a in JOBS:
        f=ROOT/m/a/'state.pt'
        if not f.exists():continue
        state=torch.load(f,map_location='cpu',weights_only=True)
        if not state['history']:
            assert state['partial']['seen']==12*BS and state['spec']['code']==code()
            assert all(float(z['step'])==12 for z in state['opt']['state'].values())
            model=net_for(m,a);model.load_state_dict(state['net'])
            assert all(torch.isfinite(w).all() for w in model.parameters())
            checked.append([m,a])
        del state
    print('Masks, invariance, shuffle, heads, thresholds, and checkpoints passed',len(checked),flush=True)
if __name__=='__main__':check()