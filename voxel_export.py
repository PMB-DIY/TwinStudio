"""Disk-backed global voxel deduplication for memory-bounded exports."""
import sqlite3
import numpy as np

class VoxelExportFilter:
    def __init__(self, spacing_m):
        spacing_m = float(spacing_m)
        if not np.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("Voxel size must be greater than zero")
        self.spacing = spacing_m
        self.db = sqlite3.connect("")  # SQLite temporary database; removed when closed.
        self.db.execute("CREATE TABLE voxels (x INTEGER, y INTEGER, z INTEGER, batch INTEGER, row_index INTEGER, PRIMARY KEY (x,y,z)) WITHOUT ROWID")
        self.batch = 0

    def select(self, xyz):
        if not len(xyz):
            return np.empty(0, dtype=np.int64)
        cells = np.floor(np.asarray(xyz, dtype=np.float64) / self.spacing).astype(np.int64)
        # Keep the first source point in each voxel within this chunk before disk deduplication.
        _, first = np.unique(cells, axis=0, return_index=True)
        first.sort()
        unique = cells[first]
        self.batch += 1
        batch = self.batch
        rows = ((int(c[0]), int(c[1]), int(c[2]), batch, int(i)) for c, i in zip(unique, first))
        with self.db:
            self.db.executemany("INSERT OR IGNORE INTO voxels VALUES (?,?,?,?,?)", rows)
            selected = [r[0] for r in self.db.execute("SELECT row_index FROM voxels WHERE batch=? ORDER BY row_index", (batch,))]
        return np.asarray(selected, dtype=np.int64)

    def close(self):
        self.db.close()
