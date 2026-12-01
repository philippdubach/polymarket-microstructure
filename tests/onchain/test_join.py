import polars as pl
import pytest

from polydata.onchain.join import (
    JoinResult,
    aggregate_onchain_by_block_tx,
    aggregate_onchain_df,
    block_level_match,
    compute_metrics,
    decode_fill_to_trade,
)


def _fill(block, maker_aid, taker_aid, m_amt, t_amt, tx):
    return {
        "block_number": block, "tx_hash": tx, "log_index": 0,
        "order_hash": "0x" + "aa" * 32, "maker": "0x" + "bb" * 20,
        "taker": "0x" + "cc" * 20,
        "maker_asset_id": str(maker_aid), "taker_asset_id": str(taker_aid),
        "maker_amount_filled": str(m_amt), "taker_amount_filled": str(t_amt),
        "fee": "0",
    }


def test_decode_fill_buyer_aggressor():
    fill = _fill(1, maker_aid=12345, taker_aid=0,
                 m_amt=1000 * 10**6, t_amt=600 * 10**6, tx="0x" + "1" * 64)
    t = decode_fill_to_trade(fill)
    assert t["token_id"] == "12345"
    assert abs(t["price"] - 0.6) < 1e-9
    assert abs(t["size"] - 1000.0) < 1e-9
    assert t["sign"] == 1


def test_decode_fill_seller_aggressor():
    fill = _fill(1, maker_aid=0, taker_aid=98765,
                 m_amt=600 * 10**6, t_amt=1000 * 10**6, tx="0x" + "1" * 64)
    t = decode_fill_to_trade(fill)
    assert t["token_id"] == "98765"
    assert abs(t["price"] - 0.6) < 1e-9
    assert t["sign"] == -1


def test_aggregate_onchain_by_block_tx_sums_size_and_keeps_vw_price():
    fills = [
        _fill(10, 12345, 0, 1000 * 10**6, 600 * 10**6, "0x" + "1" * 64),
        _fill(10, 12345, 0, 500 * 10**6, 300 * 10**6, "0x" + "1" * 64),
    ]
    df = aggregate_onchain_by_block_tx(fills)
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["block_number"] == 10
    assert row["tx_hash"] == "0x" + "1" * 64
    assert row["token_id"] == "12345"
    assert abs(row["price"] - 0.6) < 1e-9
    assert abs(row["size"] - 1500.0) < 1e-9


def test_block_level_match_tp_fp_fn():
    inferred = pl.DataFrame([
        {"market_id": "m", "block_number": 10, "token_id": "t1",
         "price": 0.6, "size": 1500.0, "sign": 1},
        {"market_id": "m", "block_number": 11, "token_id": "t1",
         "price": 0.7, "size": 500.0, "sign": 1},
    ], schema={
        "market_id": pl.Utf8, "block_number": pl.UInt64,
        "token_id": pl.Utf8, "price": pl.Float64,
        "size": pl.Float64, "sign": pl.Int8,
    })
    onchain = pl.DataFrame([
        {"block_number": 10, "tx_hash": "0x1", "token_id": "t1",
         "price": 0.6, "size": 800.0, "sign": 1},
        {"block_number": 10, "tx_hash": "0x2", "token_id": "t1",
         "price": 0.6, "size": 700.0, "sign": 1},
        {"block_number": 12, "tx_hash": "0x3", "token_id": "t1",
         "price": 0.8, "size": 100.0, "sign": 1},
    ], schema={
        "block_number": pl.UInt64, "tx_hash": pl.Utf8,
        "token_id": pl.Utf8, "price": pl.Float64,
        "size": pl.Float64, "sign": pl.Int8,
    })
    result = block_level_match(inferred, onchain)
    assert result.n_true_positive == 1
    assert result.n_false_positive == 1
    assert result.n_false_negative == 1
    assert result.size_mae == 0.0


def test_metrics_f1_perfect():
    r = JoinResult(n_inferred=10, n_onchain=10,
                   n_true_positive=10, n_false_positive=0, n_false_negative=0,
                   size_mae=0.0, sign_agreement=1.0)
    m = compute_metrics(r)
    assert m["precision"] == 1.0 and m["recall"] == 1.0 and m["f1"] == 1.0


EXCHANGE = "0x4Bfb41d5B3570DeFd03C39a9A4D8dE6Bd8B8982E"
BUYER = "0x" + "cc" * 20


def _v1_match(legs, summary, tx="0x1", exchange=EXCHANGE, start_index=0):
    # V1 emits the resting legs first and then the active order's own fill.
    rows = []
    for i, (maker_asset, taker_asset, maker_amount, taker_amount) in enumerate(legs):
        rows.append(dict(
            _fill(10, maker_asset, taker_asset, maker_amount * 10**6,
                  taker_amount * 10**6, tx),
            log_index=start_index + 2 * i,
        ))
    maker_asset, taker_asset, maker_amount, taker_amount = summary
    rows.append(dict(
        _fill(10, maker_asset, taker_asset, maker_amount * 10**6, taker_amount * 10**6, tx),
        maker=BUYER, taker=exchange, log_index=start_index + 2 * len(legs),
    ))
    return rows


@pytest.mark.parametrize(("legs", "summary", "expected"), [
    pytest.param([(100, 0, 100, 60)], (0, 100, 65, 100), (100, 1, 100, 0.60),
                 id="buy-with-collateral-refund"),
    pytest.param([(0, 100, 60, 100)], (100, 0, 100, 60), (100, -1, 100, 0.60),
                 id="sell"),
    pytest.param([(100, 0, 20, 12), (100, 0, 80, 56)],
                 (0, 100, 68, 100), (100, 1, 100, 0.68), id="two-resting-prices"),
    pytest.param([(0, 101, 40, 100)], (0, 100, 60, 100), (100, 1, 100, 0.60),
                 id="mint"),
    pytest.param([(101, 0, 100, 40)], (100, 0, 100, 60), (100, -1, 100, 0.60),
                 id="merge"),
    pytest.param([(101, 0, 80, 32), (0, 100, 10, 20)],
                 (100, 0, 100, 58), (100, -1, 100, 0.58), id="mixed-direct-and-merge"),
])
def test_v1_match_counts_resting_executions_once(legs, summary, expected):
    fills = _v1_match(legs, summary)
    token, sign, size, price = expected
    assert decode_fill_to_trade(fills[-1])["sign"] == sign
    for result in (aggregate_onchain_by_block_tx(fills), aggregate_onchain_df(pl.DataFrame(fills))):
        assert result.height == 1
        row = result.row(0, named=True)
        assert (row["token_id"], row["sign"]) == (str(token), sign)
        assert (row["size"], row["price"]) == pytest.approx((size, price))


def test_v1_separates_two_matches_in_one_transaction():
    negative_risk = "0xC5d563A36AE78145C45a50134d48A1215220f80a"
    first = _v1_match([(0, 101, 40, 100)], (0, 100, 60, 100), exchange=negative_risk)
    second = _v1_match([(101, 0, 10, 7)], (100, 0, 10, 3),
                       exchange=negative_risk, start_index=10)
    actual = aggregate_onchain_by_block_tx(second + first).sort("sign")
    assert actual["token_id"].to_list() == ["100", "100"]
    assert actual["sign"].to_list() == [-1, 1]
    assert actual["size"].to_list() == [10, 100]
    assert actual["price"].to_list() == pytest.approx([0.3, 0.6])


def test_v1_summary_without_resting_execution_is_not_a_trade():
    fills = _v1_match([], (0, 100, 60, 100))
    assert aggregate_onchain_by_block_tx(fills).is_empty()
