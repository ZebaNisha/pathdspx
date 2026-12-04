"""Run the existing attribution suite with file-backed evaluation arrays on E:."""

import argparse
import gc
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import ex_attribution as ex
from src.freeze_ex_eval import verify_protected
from src.train import _assemble_features


def mapped_table(raw: Path, *, scratch: Path) -> pd.DataFrame:
    """Read the same validated cache as load_table, mapping the wide numeric block."""
    cache = raw.parents[1] / "processed/table.parquet"
    if not cache.exists() or cache.stat().st_mtime < raw.stat().st_mtime:
        raise ValueError(f"MISSING: current table cache {cache}")
    parquet = pq.ParquetFile(cache)
    drug, cell, *features, response = parquet.schema_arrow.names
    values = np.memmap(scratch/"table.bin", mode="w+", dtype="float32", order="F",
                       shape=(parquet.metadata.num_rows,len(features)))
    for start in range(0,len(features),16):
        cols = features[start:start+16]
        block = parquet.read(columns=cols,use_threads=False)
        for i,name in enumerate(cols,start):
            column = block[name].to_numpy()
            if column.dtype != values.dtype:
                raise ValueError(f"Unexpected cached dtype: {name}: {column.dtype}")
            values[:,i] = column
    labels = parquet.read(columns=[drug,cell,response],use_threads=False).to_pandas()
    frame = pd.DataFrame(values,columns=features,copy=False)
    frame.insert(0,cell,labels[cell])
    frame.insert(0,drug,labels[drug])
    frame[response] = labels[response]
    if not np.shares_memory(frame[features[0]].to_numpy(), values):
        raise MemoryError("Dataset is not using the disk-backed buffer")
    return frame


def assemble_mapped(df, row_ids, *args, scratch: Path):
    """Use the original row-local assembly on bounded slices in original order."""
    # Training rows are never assembled here. Background and test buffers must
    # coexist, and previous fold arrays may still be referenced during assignment.
    import tempfile
    handle = tempfile.TemporaryFile(dir=scratch)
    try:
        for start in range(0,len(row_ids),256):
            part,dims = _assemble_features(df,row_ids[start:start+256],*args)
            if start==0:
                result = np.memmap(handle,mode="w+",dtype=part.dtype,shape=(len(row_ids),part.shape[1]),
                                   order="F" if np.isfortran(part) else "C")
            result[start:start+len(part)] = part
        return result,dims
    finally:
        handle.close()


def permute_mapped(predict_fn,x_scaled,y_true,col_groups,n_repeats,rng,*,scratch: Path):
    """Apply the same row permutations, gathering only the requested columns."""
    from tempfile import TemporaryFile
    base = ex.rmse(y_true,predict_fn(x_scaled))
    result = {}
    with TemporaryFile(dir=scratch) as handle:
        # Match NumPy copy()'s C order used for prediction in the original routine.
        work = np.memmap(handle,mode="w+",shape=x_scaled.shape,dtype=x_scaled.dtype)
        work[:] = x_scaled
        for group,cols in col_groups.items():
            if not cols or len(work)<=1:
                result[group] = (0.,0.)
                continue
            deltas = []
            for _ in range(n_repeats):
                order = rng.permutation(len(work))
                for col in cols:
                    work[:,col] = x_scaled[order,col]
                deltas.append(float(ex.rmse(y_true,predict_fn(work))-base))
            result[group] = (float(np.mean(deltas)),float(np.std(deltas,ddof=0)))
            for col in cols:
                work[:,col] = x_scaled[:,col]
        del work
    return result


def run(scratch: Path) -> None:
    """Keep scientific settings and the CLI's output layout unchanged."""
    if not verify_protected():
        raise SystemExit("FAIL: protected files changed before evaluation")
    scratch.mkdir(parents=True,exist_ok=True)
    original_scaler = ex.scale_with_saved_stats
    with TemporaryDirectory(dir=scratch) as directory:
        root = Path(directory)

        def scaled(raw,*args):
            from tempfile import TemporaryFile
            with TemporaryFile(dir=root) as handle:
                output = np.memmap(handle,mode="w+",shape=raw.shape,dtype="float32",
                                   order="F" if np.isfortran(raw) else "C")
                for start in range(0,len(raw),256):
                    output[start:start+256] = original_scaler(raw[start:start+256],*args)
                return output

        def permute(*args,**kwargs):
            print(f"Evaluating {len(args[3])} groups on {len(args[1])} rows",flush=True)
            return permute_mapped(*args,**kwargs,scratch=root)

        try:
            with ExitStack() as stack:
                for name,implementation in [
                    ("load_table",partial(mapped_table,scratch=root)),
                    ("_assemble_features",partial(assemble_mapped,scratch=root)),
                    ("scale_with_saved_stats",scaled),
                    ("permutation_importance",permute),
                ]:
                    stack.enter_context(patch.object(ex,name,implementation))
                ex.run_explainability(ex_dir_path="results_ex")
        finally:
            gc.collect()
            if not verify_protected():
                raise SystemExit("FAIL: protected files changed after evaluation")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch",required=True,type=Path)
    run(parser.parse_args().scratch)
