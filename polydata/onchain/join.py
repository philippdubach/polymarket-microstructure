"""Block-level tx-aggregated fuzzy match — primary calibration unit.

Per pre-registered protocol (docs/preregistration_2c.md):
- Match unit: (token_id, block_number, exact price).
- On-chain aggregation: group by transaction and active token, with
  volume-weighted price and one contribution per maker execution.
- Inferred is already block-aggregated by `aggregate_trades_to_blocks`.
- A block-bucket with >=1 on-chain tx AND >=1 inferred trade = 1 TP.
- FP: inferred bucket with no on-chain tx at same (block, token, price).
- FN: on-chain bucket with no inferred trade at same (block, token, price).
- Size-MAE computed over TPs on summed size per bucket.

Price is required EXACT (after USDC/token 6-decimal normalization).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

USDC_ASSET_ID = 0
SCALE = 10**6
# The two Polygon CTF Exchange V1 deployments share the OrderFilled ABI.
V1_EXCHANGES = (
    "0x4bfb41d5b3570defd03c39a9a4d8de6bd8b8982e",
    "0xc5d563a36ae78145c45a50134d48a1215220f80a",
)
_TX_KEY = ["block_number", "tx_hash"]
_TRADE_SCHEMA = {
    "block_number": pl.UInt64, "tx_hash": pl.Utf8, "token_id": pl.Utf8,
    "price": pl.Float64, "size": pl.Float64, "sign": pl.Int8,
}


def decode_fill_to_trade(fill: dict) -> dict:
    """Decode one native fill. A taker summary quotes the active order itself.

    The summary ratio can include surplus or pre-refund amounts. To measure
    executions, use an aggregator with the maker fills as well.
    """
    mid = int(fill["maker_asset_id"])
    tid = int(fill["taker_asset_id"])
    m_amt = int(fill["maker_amount_filled"])
    t_amt = int(fill["taker_amount_filled"])
    summary = (fill.get("taker") or "").lower() in V1_EXCHANGES
    if tid == USDC_ASSET_ID and mid != USDC_ASSET_ID and m_amt > 0:
        token_id, collateral, shares, sign = mid, t_amt, m_amt, 1
    elif mid == USDC_ASSET_ID and tid != USDC_ASSET_ID and t_amt > 0:
        token_id, collateral, shares, sign = tid, m_amt, t_amt, -1
    else:
        token_id, collateral, shares, sign = mid, 0, 0, 0
    return {
        "block_number": fill["block_number"], "tx_hash": fill["tx_hash"],
        "token_id": str(token_id),
        "price": (collateral / SCALE) / (shares / SCALE) if shares else float("nan"),
        "size": shares / SCALE, "sign": -sign if summary else sign,
    }


def aggregate_onchain_by_block_tx(fills: list[dict]) -> pl.DataFrame:
    raw = [{**fill, **{field: str(fill[field]) for field in (
        "maker_asset_id", "taker_asset_id", "maker_amount_filled", "taker_amount_filled",
    )}} for fill in fills]
    return aggregate_onchain_df(pl.DataFrame(raw))


def _maker_executions(decoded: pl.DataFrame) -> pl.DataFrame:
    """Use the next same-participant summary inside each ordered V1 transaction."""
    by = [*_TX_KEY, "_participant"]
    is_summary = pl.col("taker").str.to_lowercase().is_in(V1_EXCHANGES).fill_null(False)
    summaries = decoded.filter(is_summary)
    if summaries.is_empty():
        return decoded
    active = summaries.select(
        *_TX_KEY,
        pl.col("maker").str.to_lowercase().alias("_participant"),
        pl.col("log_index").alias("_summary_index"),
        pl.col("token_id").alias("_active_token"),
        (-pl.col("sign")).alias("_active_sign"),
    )
    legs = decoded.filter(~is_summary).with_columns(
        pl.col("taker").str.to_lowercase().alias("_participant"),
    ).sort("log_index").join_asof(
        active.sort("_summary_index"), left_on="log_index", right_on="_summary_index",
        by=by, strategy="forward", allow_exact_matches=False, check_sortedness=False,
    )
    # The exchange validates that same-side orders match complementary tokens.
    # Express that leg in the active token: a share of X costs 1 - price(other X).
    complement = (pl.col("token_id") != pl.col("_active_token")) & (
        pl.col("sign") == -pl.col("_active_sign")
    )
    return legs.with_columns(
        pl.when(complement).then(pl.col("_active_token")).otherwise(pl.col("token_id"))
          .alias("token_id"),
        pl.when(complement).then(pl.col("_active_sign")).otherwise(pl.col("sign"))
          .alias("sign"),
        pl.when(complement).then(pl.col("_shares") - pl.col("_collateral"))
          .otherwise(pl.col("_collateral")).alias("_collateral"),
    )


def aggregate_onchain_df(raw: pl.DataFrame) -> pl.DataFrame:
    """Aggregate V1 maker executions by block, tx, active token and sign.

    Pass complete transactions in the scraper schema. For matchOrders, each
    resting fill supplies the quantity and price, projected into the active
    order's token for mint/merge. Its summary supplies orientation only. Direct
    fillOrder rows retain their native token and direction. Address-less rows
    retain the original asset-only interpretation.
    """
    if raw.is_empty():
        return pl.DataFrame(schema=_TRADE_SCHEMA)
    maker_usdc = pl.col("maker_asset_id") == "0"
    taker_usdc = pl.col("taker_asset_id") == "0"
    maker_amount = pl.col("maker_amount_filled").cast(pl.Float64)
    taker_amount = pl.col("taker_amount_filled").cast(pl.Float64)
    decoded = raw.filter(maker_usdc != taker_usdc).with_columns(
        pl.when(taker_usdc).then(1).otherwise(-1).cast(pl.Int8).alias("sign"),
        pl.when(taker_usdc).then(pl.col("maker_asset_id"))
          .otherwise(pl.col("taker_asset_id")).alias("token_id"),
        pl.when(taker_usdc).then(maker_amount).otherwise(taker_amount).alias("_shares"),
        pl.when(taker_usdc).then(taker_amount).otherwise(maker_amount).alias("_collateral"),
    ).filter(pl.col("_shares") > 0)
    if {"maker", "taker", "log_index"}.issubset(raw.columns):
        decoded = _maker_executions(decoded)
    s = float(SCALE)
    return (
        decoded.with_columns(
            (pl.col("_shares") / s).alias("size"),
            (pl.col("_collateral") / s).alias("_value"),
        )
        .group_by([*_TX_KEY, "token_id", "sign"])
        .agg(
            pl.col("size").sum(),
            (pl.col("_value").sum() / pl.col("size").sum()).alias("price"),
        )
        .select(pl.col(k).cast(v) for k, v in _TRADE_SCHEMA.items())
    )


def load_onchain_token_fills(files: list[Path], token_ids: list[str]) -> pl.DataFrame:
    """Load complete V1 transactions touching any of the requested tokens."""
    raw = pl.scan_parquet(files)
    transactions = raw.filter(
        pl.col("maker_asset_id").is_in(token_ids) | pl.col("taker_asset_id").is_in(token_ids)
    ).select(_TX_KEY).unique()
    return raw.join(transactions, on=_TX_KEY, how="semi").collect(engine="streaming")


@dataclass(frozen=True)
class JoinResult:
    n_inferred: int
    n_onchain: int
    n_true_positive: int
    n_false_positive: int
    n_false_negative: int
    size_mae: float
    sign_agreement: float


def block_level_match(
    inferred: pl.DataFrame, onchain: pl.DataFrame,
) -> JoinResult:
    if inferred.height == 0 and onchain.height == 0:
        return JoinResult(0, 0, 0, 0, 0, 0.0, 1.0)

    inf_agg = (
        inferred
        .group_by(["block_number", "token_id", "price"])
        .agg([
            pl.col("size").sum().alias("inferred_size"),
            pl.col("sign").first().alias("inferred_sign"),
            pl.len().alias("inferred_n"),
        ])
    )
    oc_agg = (
        onchain
        .group_by(["block_number", "token_id", "price"])
        .agg([
            pl.col("size").sum().alias("onchain_size"),
            pl.col("sign").first().alias("onchain_sign"),
            pl.col("tx_hash").n_unique().alias("onchain_n_tx"),
        ])
    )
    joined = inf_agg.join(
        oc_agg, on=["block_number", "token_id", "price"], how="full",
    )
    if "block_number_right" in joined.columns:
        joined = joined.with_columns([
            pl.coalesce([pl.col("block_number"),
                         pl.col("block_number_right")]).alias("block_number"),
            pl.coalesce([pl.col("token_id"), pl.col("token_id_right")]).alias("token_id"),
            pl.coalesce([pl.col("price"), pl.col("price_right")]).alias("price"),
        ]).drop(["block_number_right", "token_id_right", "price_right"])

    tp_mask = joined["inferred_size"].is_not_null() & joined["onchain_size"].is_not_null()
    fp_mask = joined["inferred_size"].is_not_null() & joined["onchain_size"].is_null()
    fn_mask = joined["inferred_size"].is_null() & joined["onchain_size"].is_not_null()

    tp = joined.filter(tp_mask)
    n_tp = int(tp.height)
    n_fp = int(joined.filter(fp_mask).height)
    n_fn = int(joined.filter(fn_mask).height)

    if n_tp > 0:
        size_mae = float((tp["inferred_size"] - tp["onchain_size"]).abs().mean())
        sign_agreement = float(
            (tp["inferred_sign"] == tp["onchain_sign"]).sum() / n_tp
        )
    else:
        size_mae = 0.0
        sign_agreement = 1.0

    return JoinResult(
        n_inferred=int(inf_agg.height), n_onchain=int(oc_agg.height),
        n_true_positive=n_tp, n_false_positive=n_fp, n_false_negative=n_fn,
        size_mae=size_mae, sign_agreement=sign_agreement,
    )


def compute_metrics(result: JoinResult) -> dict:
    tp, fp, fn = result.n_true_positive, result.n_false_positive, result.n_false_negative
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "size_mae": result.size_mae, "sign_agreement": result.sign_agreement,
        "n_inferred": result.n_inferred, "n_onchain": result.n_onchain,
        "n_tp": tp, "n_fp": fp, "n_fn": fn,
    }
