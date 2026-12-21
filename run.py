"""Analyze your dataset or reproduce the EEG microstate study."""
from pathlib import Path
import sys,os,subprocess,argparse

def call(script,*args,run=1,k=5):
    env=dict(os.environ,EEG_RUN=str(run),EEG_K=str(k),PYTHONUTF8='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    message = "Analyzing project" if script == "analyze" else f"Running {script} (k={k}, run {run})"
    print(message, flush=True)
    subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'Scripts'/(script+'.py')),*args],check=True,env=env)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['analyze','preprocess','cluster','backfit','statistics','figures','reproduce','overview'])
    parser.add_argument("project", nargs="?", help="TOML file for your own dataset")
    args=parser.parse_args()
    if args.stage == "analyze":
        if not args.project:
            parser.error("Use python run.py analyze path/to/project.toml")
        os.environ["EEG_CONFIG"] = str(Path(args.project).expanduser().resolve())
        call("analyze")
        return
    if args.project:
        parser.error("A project file is only used with analyze.")
    os.environ.pop("EEG_CONFIG", None)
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
            for s in ['permutation_tests','gee_tests']:
                call(s,k=k)
    if args.stage in ('figures','reproduce'):
        for i in range(1,6):call('diagnostics',run=i)
        for s in ['effects','summarize','maps','main_figure_2','main_heatmaps','export_tiff']:call(s)
    if args.stage=='overview':
        call('fig1_data')
        call('fig1_overview')

if __name__=='__main__':main()
