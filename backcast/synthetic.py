"""Write the SYNTHETIC ledger to data/SYNTHETIC (`make synthetic`; `make results` calls it).

Every file name carries SYNTHETIC and every table an is_synthetic column. MANIFEST.json holds
a content hash per table (sha256 of a canonical CSV rendering, independent of the Parquet
writer), the seed, and the generator parameters, so a test can regenerate the ledger and
compare.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backcast.generator.config import DEFAULT_SEED, GeneratorConfig
from backcast.generator.ledger import Ledger, generate
from backcast.provenance import SIG_DIGITS
from backcast.public import PublicData

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "SYNTHETIC"
MANIFEST = "MANIFEST.json"


def file_name(table: str) -> str:
    return f"{table}_SYNTHETIC.parquet"


def content_hash(df: pd.DataFrame) -> str:
    """sha256 of a canonical CSV rendering (10 significant digits for floats)."""
    text = df.to_csv(
        index=False, float_format="%.10g", date_format="%Y-%m-%dT%H:%M:%S.%fZ", lineterminator="\n"
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def manifest(led: Ledger) -> dict:
    tables = led.tables()
    return {
        "label": "SYNTHETIC",
        "seed": led.cfg.seed,
        "generator": led.cfg.summary(),
        "tables": {
            name: {"file": file_name(name), "rows": int(len(df)), "sha256": content_hash(df)}
            for name, df in tables.items()
        },
    }


def round_sig(df: pd.DataFrame, sig: int = SIG_DIGITS) -> pd.DataFrame:
    """Float columns rounded to `sig` significant digits, so a last-bit difference between
    platforms does not change the committed Parquet bytes."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            x = out[col].to_numpy(dtype=float, na_value=np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                mag = np.floor(np.log10(np.abs(x)))
                mag = np.where(np.isfinite(mag), mag, 0.0)
                scale = 10.0 ** (sig - 1 - mag)
                r = np.round(x * scale) / scale
            out[col] = np.where(np.isfinite(x) & (x != 0), r, x)
    return out


def write(pub: PublicData | None = None, out: Path = OUT, seed: int = DEFAULT_SEED) -> dict:
    led = generate(GeneratorConfig(seed=seed), pub)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in led.tables().items():
        round_sig(df).to_parquet(out / file_name(name), index=False)
    man = manifest(led)
    (out / MANIFEST).write_text(json.dumps(man, indent=2) + "\n", "utf-8")
    return man


def main() -> int:
    man = write()
    print(f"wrote data/SYNTHETIC: {', '.join(man['tables'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
