"""
Generate 100,000 synthetic UPI transactions with a 1% fraud rate.

Run standalone from project root:
    python src/generate_upi_data.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Allow running directly as `python src/generate_upi_data.py` from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RANDOM_SEED,
    UPI_DATA_PATH,
    UPI_FRAUD_RATE,
    UPI_N_SAMPLES,
    ensure_directories,
)


def generate_upi_dataset(
    n_samples: int = UPI_N_SAMPLES,
    fraud_rate: float = UPI_FRAUD_RATE,
    seed: int = RANDOM_SEED,
    output_path: Path = UPI_DATA_PATH,
) -> pd.DataFrame:
    """
    Create a realistic synthetic UPI transaction dataset with class imbalance.

    Normal and fraudulent transactions intentionally overlap across features
    so that detection models face a realistic, non-trivial classification task.
    """
    ensure_directories()
    rng = np.random.default_rng(seed)

    n_fraud = int(round(n_samples * fraud_rate))
    n_normal = n_samples - n_fraud

    # ------------------------------------------------------------------
    # 1. Normal Transactions (99%)
    # ------------------------------------------------------------------
    # Most normal UPI payments are small-to-medium, with occasional high-value bills
    normal_amount = np.exp(rng.normal(loc=6.2, scale=1.05, size=n_normal))
    high_value_mask = rng.random(n_normal) < 0.05
    normal_amount[high_value_mask] = rng.uniform(5000, 45000, size=high_value_mask.sum())
    normal_amount = np.clip(np.round(normal_amount, 2), 10.0, 100000.0)

    # Normal hours peak during daytime/evening (8 AM - 10 PM), ~12% late night
    day_hours = np.arange(7, 23)
    night_hours = np.array([0, 1, 2, 3, 4, 5, 6, 23])
    is_night_normal = rng.random(n_normal) < 0.14
    normal_hour = np.where(
        is_night_normal,
        rng.choice(night_hours, size=n_normal),
        rng.choice(day_hours, size=n_normal),
    )

    normal_new_payee = (rng.random(n_normal) < 0.18).astype(int)
    normal_device_changed = (rng.random(n_normal) < 0.03).astype(int)

    # Usually local, with ~4% travel jumps
    normal_loc_jump = rng.exponential(scale=8.0, size=n_normal)
    travel_mask = rng.random(n_normal) < 0.04
    normal_loc_jump[travel_mask] = rng.uniform(60, 850, size=travel_mask.sum())
    normal_loc_jump = np.clip(np.round(normal_loc_jump, 2), 0.0, 3000.0)

    normal_txns_1hr = np.clip(rng.poisson(lam=1.1, size=n_normal) + 1, 1, 15)

    # Spend relative to user's historical average (~1.0x, occasional spikes)
    normal_amt_vs_avg = np.clip(
        np.round(np.exp(rng.normal(loc=0.0, scale=0.55, size=n_normal)), 2),
        0.1,
        15.0,
    )

    normal_df = pd.DataFrame(
        {
            "amount": normal_amount,
            "hour": normal_hour,
            "is_new_payee": normal_new_payee,
            "device_changed": normal_device_changed,
            "location_jump_km": normal_loc_jump,
            "txns_last_1hr": normal_txns_1hr,
            "amount_vs_avg": normal_amt_vs_avg,
            "is_fraud": 0,
        }
    )

    # ------------------------------------------------------------------
    # 2. Fraudulent Transactions (1%) - realistic with overlap
    # ------------------------------------------------------------------
    # Mix of large drain attempts (~75%) and smaller probe transactions (~25%)
    fraud_amount = np.exp(rng.normal(loc=8.35, scale=0.95, size=n_fraud))
    probe_mask = rng.random(n_fraud) < 0.25
    fraud_amount[probe_mask] = rng.uniform(250, 2200, size=probe_mask.sum())
    fraud_amount = np.clip(np.round(fraud_amount, 2), 50.0, 100000.0)

    # Fraud skews toward late-night hours (~55%), with ~45% during daytime
    is_night_fraud = rng.random(n_fraud) < 0.55
    fraud_hour = np.where(
        is_night_fraud,
        rng.choice(np.array([0, 1, 2, 3, 4, 5, 23]), size=n_fraud),
        rng.choice(np.arange(6, 23), size=n_fraud),
    )

    fraud_new_payee = (rng.random(n_fraud) < 0.72).astype(int)
    fraud_device_changed = (rng.random(n_fraud) < 0.42).astype(int)

    # ~55% show a large geographic jump, ~45% look local (same city / spoofed)
    fraud_loc_jump = rng.exponential(scale=12.0, size=n_fraud)
    jump_mask = rng.random(n_fraud) < 0.55
    fraud_loc_jump[jump_mask] = rng.exponential(scale=240.0, size=jump_mask.sum()) + 40.0
    fraud_loc_jump = np.clip(np.round(fraud_loc_jump, 2), 0.0, 3000.0)

    # ~60% rapid burst transactions, ~40% low velocity to stay stealthy
    burst_mask = rng.random(n_fraud) < 0.60
    fraud_txns_1hr = np.where(
        burst_mask,
        rng.poisson(lam=4.8, size=n_fraud) + 2,
        rng.poisson(lam=1.4, size=n_fraud) + 1,
    )
    fraud_txns_1hr = np.clip(fraud_txns_1hr, 1, 25)

    # Larger ratio vs historical average, with overlap down into 0.5x-1.5x
    fraud_amt_vs_avg = np.clip(
        np.round(np.exp(rng.normal(loc=1.15, scale=0.75, size=n_fraud)), 2),
        0.2,
        25.0,
    )

    fraud_df = pd.DataFrame(
        {
            "amount": fraud_amount,
            "hour": fraud_hour,
            "is_new_payee": fraud_new_payee,
            "device_changed": fraud_device_changed,
            "location_jump_km": fraud_loc_jump,
            "txns_last_1hr": fraud_txns_1hr,
            "amount_vs_avg": fraud_amt_vs_avg,
            "is_fraud": 1,
        }
    )

    # Combine, shuffle, and assign sequential transaction IDs
    df = pd.concat([normal_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "txn_id", [f"UPI{i:06d}" for i in range(1, len(df) + 1)])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    actual_fraud_pct = df["is_fraud"].mean() * 100
    print(f"[Data Generator] Saved {len(df):,} UPI transactions to {output_path}")
    print(
        f"[Data Generator] Fraud cases: {df['is_fraud'].sum():,} "
        f"({actual_fraud_pct:.2f}%)"
    )
    return df


if __name__ == "__main__":
    generate_upi_dataset()
