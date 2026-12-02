"""Exact quantiles for disk-backed float64 samples."""
from pathlib import Path
import numpy as np

class DiskValues:
    def __init__(self,path):
        self.path=Path(path);self.count=0
    def append(self,values):
        values=np.asarray(values,dtype=np.float64)
        if not values.size:return
        if not np.isfinite(values).all():raise ValueError('Nonfinite constraint values')
        with self.path.open('ab') as out:values.tofile(out)
        self.count+=values.size
    def describe(self):
        if not self.count:raise ValueError('No observed constraint values')
        values=np.memmap(self.path,dtype=np.float64,mode='r+',shape=(self.count,))
        try:
            positions=[q*(self.count-1) for q in (.01,.99)]
            indices=sorted({0,self.count-1,*[int(np.floor(x)) for x in positions],*[int(np.ceil(x)) for x in positions]})
            values.partition(indices)
            quantiles=[]
            for position in positions:
                low=int(np.floor(position)); high=int(np.ceil(position)); frac=position-low
                a=float(values[low]);b=float(values[high]); delta=b-a
                quantiles.append(b-delta*(1-frac) if frac>=.5 else a+delta*frac)
            return {'min':float(values[0]),'max':float(values[-1]),'q01':quantiles[0],'q99':quantiles[1],'observed_values':int(self.count)}
        finally:
            values._mmap.close()
