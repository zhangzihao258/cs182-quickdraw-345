"""Fetch and verify read-only cached scores from the user's L40S. Run the
corresponding *_export.py on the server once before calling this helper."""
from fetch45 import fetch,O,sys,Path,read,digest
def main():
    sys.path.insert(0,str(Path(sys.argv[1]).resolve().parent))
    import l40s_exec as l
    for name in ('saver50','pace50','transfer50'):
        tags=['cal','test'] if name=='transfer50' else ['calibration','validation','clean','second','third','iid','cluster']
        dest=O/name
        files=[tag+'.npz' for tag in tags]+['export.json']
        code=digest(Path(__file__).with_name(name+'_export.py'))
        if (dest/'frozen.json').exists():
            # Do not overwrite a locked experiment if the server subsequently changes.
            assert all((dest/p).exists() for p in files)
            assert read(dest/'export.json')['code']==code
            from fetch45 import REMOTE
            remote=l.run_remote('cd '+REMOTE+'/runs/'+name+' && sha256sum '+' '.join(files),timeout=60)
            sig={line.split()[1]:line.split()[0] for line in remote.splitlines() if line.strip()}
            assert sig=={k:digest(dest/k) for k in files}
        else:
            fetch(l,name,dest,files)
            assert read(dest/'export.json')['code']==code
        print(name,'verified',len(files))
if __name__=='__main__':main()
