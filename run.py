"""From the extracted folder: python run.py [verify|weights|tables|train]."""
import argparse
from pathlib import Path
import subprocess, sys, os, shutil
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('mode',nargs='?',default='verify',choices=['verify','weights','tables','train'])
p.add_argument('--out',type=Path,default=root/'rerun')
args=p.parse_args()
if args.mode in ['verify','weights']:
    subprocess.run([sys.executable,'src/verify.py']+(['--weights'] if args.mode=='weights' else []),cwd=root,check=True)
else:
    dst=args.out.resolve()
    dst.mkdir(parents=True,exist_ok=False)
    for part in ['data','src']+(['models','results'] if args.mode=='tables' else []):
        shutil.copytree(root/part,dst/part,ignore=shutil.ignore_patterns('__pycache__'))
    scripts=['audit']
    if args.mode=='train':
        scripts+=['classic','deep','extend','supplement','secondary','rules']
    scripts+=['evaluate','figures','verify']
    for step in scripts:
        print('Running',step,flush=True)
        subprocess.run([sys.executable,'-u',f'src/{step}.py'],cwd=dst,check=True)
    print('Results saved in',dst)
