"""Read-only download of the existing course test predictions. No training."""
from pathlib import Path
import sys
from audit32 import O,REMOTE,digest
PATHS={'runs/aug29/geometry':O/'aug29/geometry',**{'long50/runs/'+k:O/'l40s_128_long'/k for k in ['resnet18','vit','densenet','convnext','gru','transformer']}}
def main():
    sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
    import l40s_exec as client
    files={key+'/test.npz':dest/'test.npz' for key,dest in PATHS.items()}
    ans=client.run_remote('cd '+REMOTE+' && sha256sum '+' '.join(files),timeout=45)
    sums={line.split()[1]:line.split()[0] for line in ans.splitlines() if line.strip()}
    assert set(files)==set(sums)
    for key,dst in files.items():
        if not dst.exists():
            dst.parent.mkdir(exist_ok=True,parents=True)
            tmp=dst.with_suffix('.confidence.partial')
            client.download_file(REMOTE+'/'+key,tmp,timeout=210)
            assert digest(tmp)==sums[key]
            tmp.replace(dst)
        assert digest(dst)==sums[key]
        print(key,'verified',flush=True)
if __name__=='__main__':main()
