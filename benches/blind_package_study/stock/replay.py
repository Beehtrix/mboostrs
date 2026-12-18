"""Repeat the reported diagnostics from the three CSV tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def paired_change(banks, column, first_year, last_year):
    wide = banks.pivot(index="bank_id", columns="year", values=column)
    change = (wide[last_year] - wide[first_year]).dropna()
    return {
        "pairs": len(change),
        "up": int(change.gt(0).sum()),
        "down": int(change.lt(0).sum()),
        "median_pp": change.median(),
    }


def bank_checks(data_dir):
    reports = pd.read_csv(data_dir / "institution_reports.csv")
    reports["year"] = pd.to_datetime(reports.report_date).dt.year
    years = sorted(reports.year.unique())
    first_year, last_year = years[0], years[-1]
    complete_ids = reports.groupby("bank_id").year.nunique().eq(len(years))
    banks = reports[reports.bank_id.isin(complete_ids[complete_ids].index)].copy()
    denominator = banks.deposits.where(banks.deposits.gt(0))
    measures = {
        "expense": "deposit_interest_expense",
        "free_deposits": "noninterest_bearing_deposits",
        "loans": "net_loans",
        "brokered": "brokered_deposits",
    }
    for name, column in measures.items():
        banks[name + "_pct"] = 100 * banks[column] / denominator

    def aggregate_percent(group, column):
        valid = group[group.deposits.gt(0) & group[column].notna()]
        return percent(valid[column].sum(), valid.deposits.sum())

    yearly = {}
    for year, group in banks.groupby("year"):
        largest = group.nlargest(5, "deposits")
        smaller = group.drop(largest.index)
        with_components = group[
            group.deposits.gt(0)
            & group[["interest_bearing_deposits", "deposit_interest_expense"]].notna().all(axis=1)
        ]
        yearly[int(year)] = {
            "expense": aggregate_percent(group, measures["expense"]),
            "expense_over_interest_bearing_pct": percent(
                with_components.deposit_interest_expense.sum(),
                with_components.interest_bearing_deposits.sum(),
            ),
            "free_deposits": aggregate_percent(group, measures["free_deposits"]),
            "loans": aggregate_percent(group, measures["loans"]),
            "without_top5_loans": aggregate_percent(smaller, measures["loans"]),
            "median_loans": group.loans_pct.median(),
            "brokered": aggregate_percent(group, measures["brokered"]),
            "brokered_positive": int(group.brokered_deposits.gt(0).sum()),
            "brokered_pct_p95": group.brokered_pct.quantile(0.95),
            "top5_deposit_pct": percent(largest.deposits.sum(), group.deposits.sum()),
        }

    def by_year(column):
        return {year: metrics[column] for year, metrics in yearly.items()}

    summed = banks.groupby("year")[["deposits", "net_loans"]].sum()
    growth = 100 * (summed.loc[last_year] / summed.loc[first_year] - 1)
    return {
        "B1": {
            "balanced_banks": int(complete_ids.sum()),
            "expense_to_deposits_pct": by_year("expense"),
            "expense_to_interest_bearing_deposits_pct": by_year("expense_over_interest_bearing_pct"),
            "paired_change": paired_change(banks, "expense_pct", first_year, last_year),
        },
        "B2": {
            "noninterest_deposit_pct": by_year("free_deposits"),
            "paired_change": paired_change(banks, "free_deposits_pct", first_year, last_year),
        },
        "B3": {
            "net_loans_to_deposits_pct": by_year("loans"),
            "paired_change": paired_change(banks, "loans_pct", first_year, last_year),
            "loan_growth_pct": growth["net_loans"],
            "deposits_growth_pct": growth["deposits"],
        },
        "B4": {
            "brokered_deposit_pct": by_year("brokered"),
            "banks_with_positive_brokered": by_year("brokered_positive"),
            "bank_pct_p95": by_year("brokered_pct_p95"),
        },
        "B5": {
            "top_five_deposit_pct": by_year("top5_deposit_pct"),
            "aggregate_loans_to_deposits_pct": by_year("loans"),
            "aggregate_without_top5_loans_to_deposits_pct": by_year("without_top5_loans"),
            "median_loans_to_deposits_pct": by_year("median_loans"),
        },
    }


def service_checks(data_dir):
    requests = pd.read_csv(data_dir / "service_requests.csv")
    duplicates = int(requests.duplicated().sum())
    unique_records = ~requests.duplicated()
    created = pd.to_datetime(requests.created_date, format="mixed")
    closed = pd.to_datetime(requests.closed_date, format="mixed")
    hours = (closed - created).dt.total_seconds() / 3600
    requests["within_24h"] = hours.between(0, 24)
    requests["within_30d"] = hours.between(0, 720)
    officially_closed = requests.status.eq("Closed")
    police = requests.agency.eq("NYPD")
    parks = requests.agency.eq("DPR")
    building = requests.agency.eq("DOB")
    park_tree_types = parks & requests.complaint_type.isin(
        ["Overgrown Tree/Branches", "Damaged Tree", "Root/Sewer/Sidewalk Condition"]
    )
    near_60_days = hours.between(59.5 * 24, 60.5 * 24)
    health_cluster = near_60_days & requests.agency.eq("DOHMH")

    def horizon(group):
        return {
            "rows": len(group),
            "within_24h": int(group.within_24h.sum()),
            "within_30d": int(group.within_30d.sum()),
            "without_30d": int((~group.within_30d).sum()),
        }

    channels = requests[requests.open_data_channel_type.isin(["MOBILE", "PHONE"])]
    keys = ["agency", "complaint_type", "open_data_channel_type"]
    grouped = channels.groupby(keys).within_24h.agg(["size", "mean"])
    sizes = grouped["size"].unstack(fill_value=0)
    # Use both channels' pooled case mix in strata with at least five rows per channel.
    in_common = sizes.min(axis=1).ge(5)
    weights = sizes.loc[in_common].sum(axis=1)
    rates = grouped["mean"].unstack().loc[in_common].mul(weights, axis=0)
    channels_out = {}
    for channel, group in channels.groupby("open_data_channel_type"):
        other = group[group.agency.ne("NYPD")]
        channels_out[channel] = {
            "rows": len(group),
            "pct_within_24h": percent(group.within_24h.sum(), len(group)),
            "pct_police": percent(group.agency.eq("NYPD").sum(), len(group)),
            "non_police_rows": len(other),
            "non_police_pct_within_24h": percent(other.within_24h.sum(), len(other)),
            "standardized_pct_within_24h": percent(rates[channel].sum(), weights.sum()),
        }

    return {
        "S1": {
            "creation_days": int(created.dt.normalize().nunique()),
            "observed_span_from_last_creation_days": (closed.max() - created.max()).total_seconds() / 86400,
            "all": horizon(requests),
            "police": horizon(requests[police]),
            "other_agencies": horizon(requests[~police]),
        },
        "S2": {
            "parks": horizon(requests[parks]),
            "parks_exact_dedup_sensitivity": horizon(requests[parks & unique_records]),
            "parks_without_date": int((parks & closed.isna()).sum()),
            "three_park_tree_categories": horizon(requests[park_tree_types]),
            "all_not_within_30d": int((~requests.within_30d).sum()),
        },
        "S3": {
            "common_strata": len(weights),
            "common_rows": int(weights.sum()),
            "channels": channels_out,
        },
        "S4": {
            "missing_close_date": int(closed.isna().sum()),
            "negative_elapsed": int(hours.lt(0).sum()),
            "dated_with_status_other_than_closed": int((closed.notna() & ~officially_closed).sum()),
            "exact_duplicate_rows": duplicates,
            "building_rows": int(building.sum()),
            "building_30d_date_rule": int((building & requests.within_30d).sum()),
            "building_30d_status_and_date_rule": int((building & requests.within_30d & officially_closed).sum()),
        },
        "S5": {
            "near_60d_total": int(near_60_days.sum()),
            "near_60d_health": int(health_cluster.sum()),
            "health_rows": int(requests.agency.eq("DOHMH").sum()),
            "health_cluster_hours_min": hours[health_cluster].min(),
            "health_cluster_hours_max": hours[health_cluster].max(),
            "health_cluster_food_establishment": int((health_cluster & requests.complaint_type.eq("Food Establishment")).sum()),
            "health_cluster_mobile_food_vendor": int((health_cluster & requests.complaint_type.eq("Mobile Food Vendor")).sum()),
            "health_cluster_smoking_or_vaping": int((health_cluster & requests.complaint_type.eq("Smoking or Vaping")).sum()),
        },
    }


def trip_checks(data_dir):
    trips = pd.read_csv(data_dir / "trip_records.csv")
    pickup = pd.to_datetime(trips.pickup_time, format="mixed")
    dropoff = pd.to_datetime(trips.dropoff_time, format="mixed")
    minutes = (dropoff - pickup).dt.total_seconds() / 60
    distance = trips.trip_distance
    extreme_distance = distance.gt(100)
    missing_fields = [
        "store_and_fwd_flag",
        "RatecodeID",
        "passenger_count",
        "payment_type",
        "trip_type",
        "congestion_surcharge",
    ]
    all_missing = trips[missing_fields].isna().all(axis=1)
    any_missing = trips[missing_fields].isna().any(axis=1)
    positive_tip = trips.tip_amount.gt(0)
    components = [
        "fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount", "ehail_fee",
        "improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee",
    ]
    recorded_sum = trips[components].sum(axis=1)
    residual = (trips.total_amount - recorded_sum).round(2)
    omitted_vendor_1 = ["improvement_surcharge", "congestion_surcharge", "cbd_congestion_fee"]
    residual_reduced = residual + trips[omitted_vendor_1].sum(axis=1)
    vendor_missing = {}
    vendor_recon = {}
    for vendor, group in trips.groupby("VendorID"):
        idx = group.index
        vendor_missing[int(vendor)] = {
            "rows": len(group),
            "all_six_missing": int(all_missing.loc[idx].sum()),
            "positive_recorded_tips": int(positive_tip.loc[idx].sum()),
        }
        vendor_recon[int(vendor)] = {
            "rows": len(group),
            "within_cent": int(residual.loc[idx].abs().le(0.01).sum()),
            "median_residual": residual.loc[idx].median(),
            "within_cent_omitting_three_surcharges": int(residual_reduced.loc[idx].abs().le(0.01).sum()),
        }

    def codes_summary(mask):
        return {"rows": int(mask.sum()), "positive_tips": int((mask & positive_tip).sum())}

    def fees_summary(mask):
        sub = trips[mask]
        return {
            "rows": len(sub),
            "congestion_surcharge_known": int(sub.congestion_surcharge.notna().sum()),
            "congestion_surcharge_positive": int(sub.congestion_surcharge.gt(0).sum()),
            "cbd_fee_positive": int(sub.cbd_congestion_fee.gt(0).sum()),
        }

    april = pickup.dt.month.eq(4)
    top_origins = trips.PULocationID.value_counts().head(2)
    from_top_origins = trips.PULocationID.isin(top_origins.index)
    return {
        "T1": {
            "rows": len(trips),
            "distance_over_100": int(extreme_distance.sum()),
            "extreme_distance_values": [float(v) for v in distance[extreme_distance].sort_values(ascending=False)],
            "extreme_trip_minutes": [float(v) for v in minutes[extreme_distance].sort_values()],
            "extreme_distance_share_pct": percent(distance[extreme_distance].sum(), distance.sum()),
            "raw_mean_distance": distance.mean(),
            "mean_distance_at_most_100": distance[~extreme_distance].mean(),
            "median_distance": distance.median(),
            "zero_distance": int(distance.eq(0).sum()),
            "nonpositive_minutes": int(minutes.le(0).sum()),
        },
        "T2": {
            "all_six_fields_missing": int(all_missing.sum()),
            "partially_missing_field_block": int((any_missing & ~all_missing).sum()),
            "missing_ehail_fee": int(trips.ehail_fee.isna().sum()),
            "vendor": vendor_missing,
        },
        "T3": {
            "vendors": vendor_recon,
        },
        "T4": {
            "code_1": codes_summary(trips.payment_type.eq(1)),
            "code_2": codes_summary(trips.payment_type.eq(2)),
            "unknown_code": codes_summary(trips.payment_type.isna()),
        },
        "T5": {
            "april_pickups": int(april.sum()),
            "non_april_pickups": int((~april).sum()),
            "pickup_zones": int(trips.PULocationID.nunique()),
            "top_origin_counts": {int(zone): int(n) for zone, n in top_origins.items()},
            "top_origin_rows": fees_summary(from_top_origins),
            "other_origin_rows": fees_summary(~from_top_origins),
        },
    }


def encode(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"Unsupported diagnostic value: {type(value)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args()
    diagnostics = {}
    for checks in (bank_checks, service_checks, trip_checks):
        diagnostics.update(checks(args.data_dir))
    print(json.dumps(diagnostics, default=encode, allow_nan=False))
