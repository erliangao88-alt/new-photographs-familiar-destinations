"""Build four-heading results and the paired, stratified native supplement."""
from pathlib import Path
import shutil
from analyze import HERE,run, read, write
from audit import run as audit
from controller_pairs import run as contrast
from opposite import run as opposite
from attainability import main
if __name__=='__main__':
    for mode in ('native','cardinal'):
        for algo in ('actor','sf'):
            run(mode,algo)
            audit(mode,algo)
    for kind in ('summary','audit'):
        shutil.copyfile(HERE/f'native.sf.{kind}.json',HERE/f'native.sf.paired640.{kind}.json')
    write(HERE/'paired_controller_contrasts.json',{p:contrast(p) for p in ('native','cardinal')})
    opposite()
    main()
