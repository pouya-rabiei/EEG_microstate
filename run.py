"""CLI for the five-state study. Usage: python run.py reproduce"""
from pathlib import Path
import sys,os,subprocess,argparse

def call(script,*args,run=1,k=5):
    env=dict(os.environ,EEG_RUN=str(run),EEG_K=str(k),PYTHONUTF8='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    print(f'Running {script} (k={k}, run {run})',flush=True)
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'Scripts'/(script+'.py')),*args],check=True,env=env)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['preprocess','cluster','backfit','statistics','figures','reproduce','check','overview','tables'])
    args=parser.parse_args()
    if args.stage=='preprocess':
        call('01_preprocessing')
    if args.stage=='cluster':
        for i in range(1,6):
            for s in ['02_recording_maps','03_group_maps','04_pooled_maps']:
                call(s,run=i)
        print('Inspect pooled maps and confirm ORDERS in Scripts/labels.py before backfitting.')
    if args.stage=='backfit':
        for i in range(1,6):
            call('05_label_maps',run=i)
            call('06_subject_topographies',run=i)
        call('backfit','batch',os.getenv('EEG_JOBS','4'))
        for i in range(1,6):call('07_recording_metrics',run=i)
        call('backfit_run1')
        for k in (4,6):
            call('topographies',k=k)
            call('collect',k=k)
    if args.stage in ('statistics','reproduce'):
        for s in ['stability','balance']:call(s)
        for i in range(1,6):
            call('permutation_tests',run=i)
            call('gee_tests',run=i)
        for k in (4,6):
            for s in ['permutation_tests','gee_tests','verify_export']:
                call(s,k=k)
    if args.stage in ('figures','reproduce'):
        for i in range(1,6):call('diagnostics',run=i)
        for s in ['effects','rainclouds','summarize','maps','main_figure_2','reference_heatmaps','export_tiff']:call(s)
    if args.stage in ('tables','figures','reproduce'):call('paper_tables')
    if args.stage=='overview':
        call('fig1_data')
        call('fig1_overview')
    if args.stage=='check':call('validate')

if __name__=='__main__':main()
