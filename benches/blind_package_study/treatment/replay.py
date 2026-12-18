"""Replay the audit with one argument, the directory containing its three CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bank_checks(data):
    frame = pd.read_csv(data / 'institution_reports.csv')
    annual = frame.assign(year=frame.report_date.str[:4])
    start = annual[annual.year.eq('2021')].set_index('bank_id')
    end = annual[annual.year.eq('2024')].set_index('bank_id')
    common = start.index.intersection(end.index)
    n_reports = annual.groupby('bank_id').size()

    def expense_metrics(reports):
        deposits = reports.deposits.where(reports.deposits.gt(0))
        bearing = reports.interest_bearing_deposits.where(reports.interest_bearing_deposits.gt(0))
        return pd.DataFrame({
            'total_cost': 10_000 * reports.deposit_interest_expense / deposits,
            'bearing_cost': 10_000 * reports.deposit_interest_expense / bearing,
            'bearing_share': bearing / deposits,
        })

    before, after = expense_metrics(start), expense_metrics(end)
    pair = before.join(after, how='inner', lsuffix='_before', rsuffix='_after').dropna()
    total_change = pair.total_cost_after - pair.total_cost_before
    mix_effect = ((pair.bearing_share_after - pair.bearing_share_before)
                  * (pair.bearing_cost_after + pair.bearing_cost_before) / 2)
    cost_effect = ((pair.bearing_cost_after - pair.bearing_cost_before)
                   * (pair.bearing_share_after + pair.bearing_share_before) / 2)

    eligible_cost = end[end.deposits.gt(0) & end.deposit_interest_expense.notna()]
    ordered_assets = end.assets.sort_values(ascending=False)
    asset_total = ordered_assets.sum()
    brokered_share = annual.brokered_deposits / annual.deposits.where(annual.deposits.gt(0))
    eligible_brokered = brokered_share.groupby([annual.bank_id, annual.year]).first().unstack()
    brokered_pair = eligible_brokered[['2021', '2024']].dropna()
    positive_start = brokered_pair['2021'].gt(0)
    positive_end = brokered_pair['2024'].gt(0)

    residual = annual.deposits - annual.interest_bearing_deposits - annual.noninterest_bearing_deposits
    return {
        'bank-cost': {
            'endpoint_banks': len(common),
            'eligible_pairs': len(pair),
            'increased': total_change.gt(0).sum(),
            'median_change_bp': total_change.median(),
            'median_mix_contribution_bp': mix_effect.median(),
            'median_interest_bearing_cost_contribution_bp': cost_effect.median(),
            'max_decomposition_residual_bp': (total_change - mix_effect - cost_effect).abs().max(),
        },
        'bank-weight': {
            'largest_bank_id_2024': ordered_assets.index[0],
            'largest_asset_share_2024': ordered_assets.iloc[0] / asset_total,
            'top_five_asset_share_2024': ordered_assets.head(5).sum() / asset_total,
            'deposit_weighted_expense_bp_2024': 10_000 * eligible_cost.deposit_interest_expense.sum() / eligible_cost.deposits.sum(),
            'bank_median_expense_bp_2024': after.total_cost.median(),
        },
        'bank-brokered': {
            'eligible_pairs': len(brokered_pair),
            'positive_2021': positive_start.sum(),
            'positive_2024': positive_end.sum(),
            'switched_to_positive': (~positive_start & positive_end).sum(),
            'switched_to_zero': (positive_start & ~positive_end).sum(),
            'eligible_2024': eligible_brokered['2024'].count(),
            'brokered_share_p90_2024': eligible_brokered['2024'].quantile(.90),
        },
        'bank-panel': {
            'rows': len(annual),
            'distinct_bank_date_pairs': len(annual[['bank_id', 'report_date']].drop_duplicates()),
            'distinct_bank_ids': len(n_reports),
            'reported_all_four_years': n_reports.eq(4).sum(),
            'rows_by_year': annual.year.value_counts().sort_index().to_dict(),
            'names_shared_by_ids': annual.groupby('bank_name').bank_id.nunique().gt(1).sum(),
            'ids_with_multiple_names': annual.groupby('bank_id').bank_name.nunique().gt(1).sum(),
        },
        'bank-components': {
            'complete_rows': residual.count(),
            'exact_rows': residual.eq(0).sum(),
            'within_one_unit_rows': residual.abs().le(1).sum(),
            'missing_component_rows': residual.isna().sum(),
            'zero_total_deposits_rows': annual.deposits.eq(0).sum(),
        },
    }


def service_checks(data):
    frame = pd.read_csv(data / 'service_requests.csv', parse_dates=['created_date', 'closed_date'])
    hours = (frame.closed_date - frame.created_date).dt.total_seconds() / 3600
    closed = frame.status.eq('Closed')
    valid_closure = closed & hours.ge(0)
    hit = closed & hours.between(0, 24)
    agency = frame.assign(hit=hit).groupby('agency').hit.agg(['size', 'sum'])
    non_nypd = frame.agency.ne('NYPD')

    channel_rows = frame.assign(hit=hit)
    channel_rows = channel_rows[channel_rows.open_data_channel_type.isin(['MOBILE', 'ONLINE'])]
    raw_channel = channel_rows.groupby('open_data_channel_type').hit.agg(['size', 'sum'])
    queue = channel_rows.groupby(['agency', 'complaint_type', 'open_data_channel_type']).hit
    queue_sizes = queue.size().unstack().reindex(columns=['MOBILE', 'ONLINE']).fillna(0)
    eligible = queue_sizes.min(axis=1).ge(20)
    weights = queue_sizes.loc[eligible].sum(axis=1)
    queue_rates = queue.mean().unstack().reindex(columns=['MOBILE', 'ONLINE']).loc[eligible]
    adjusted = queue_rates.mul(weights, axis=0).sum() / weights.sum()

    dpr_rows = frame.agency.eq('DPR')
    tree_queues = frame[dpr_rows & frame.complaint_type.isin(
        ['Overgrown Tree/Branches', 'Root/Sewer/Sidewalk Condition']
    )]
    tree_counts = tree_queues.assign(active=~closed.loc[tree_queues.index]).groupby('complaint_type').active.agg(['size', 'sum'])
    duplicate = frame.duplicated()
    return {
        'service-cohort': {
            'intake_rows': len(frame),
            'intake_days': frame.created_date.dt.normalize().nunique(),
            'intake_date_yyyymmdd': int(frame.created_date.min().strftime('%Y%m%d')),
            'last_close_date_yyyymmdd': int(frame.closed_date.max().strftime('%Y%m%d')),
            'missing_closed_date': frame.closed_date.isna().sum(),
            'timestamp_without_closed_status': (~closed & frame.closed_date.notna()).sum(),
            'negative_elapsed': hours.lt(0).sum(),
            'valid_closures': valid_closure.sum(),
            'closed_24_hours': hit.sum(),
        },
        'service-agency': {
            'pooled_rate': hit.mean(),
            'pooled_successes': hit.sum(),
            'agency_counts': agency.loc[['NYPD', 'HPD', 'DOT']].rename(
                columns={'size': 'requests', 'sum': 'closed_24_hours'}
            ).to_dict('index'),
            'nypd_share_of_timely_closures': agency.loc['NYPD', 'sum'] / hit.sum(),
            'rate_excluding_nypd': hit[non_nypd].mean(),
        },
        'service-channel': {
            'raw_counts': raw_channel.rename(columns={'size': 'requests', 'sum': 'closed_24_hours'}).to_dict('index'),
            'nypd_mobile_requests': (channel_rows.agency.eq('NYPD') & channel_rows.open_data_channel_type.eq('MOBILE')).sum(),
            'common_queues': eligible.sum(),
            'common_queue_rows': weights.sum(),
            'standardized_rates': adjusted.to_dict(),
            'standardized_difference_pp': 100 * (adjusted['MOBILE'] - adjusted['ONLINE']),
        },
        'service-tree': {
            'dpr_intake': dpr_rows.sum(),
            'dpr_without_closed_status': (dpr_rows & ~closed).sum(),
            'dpr_valid_closed': (dpr_rows & valid_closure).sum(),
            'dpr_timely_closed': (dpr_rows & hit).sum(),
            'tree_queues': tree_counts.rename(columns={'size': 'requests', 'sum': 'without_closed_status'}).to_dict('index'),
        },
        'service-key': {
            'intake_rows': len(frame),
            'unique_creation_timestamps': frame.created_date.nunique(),
            'repeat_rows': duplicate.sum(),
            'full_rate': hit.mean(),
            'rate_after_removing_repeats': hit[~duplicate].mean(),
        },
    }


def trip_checks(data):
    frame = pd.read_csv(data / 'trip_records.csv', parse_dates=['pickup_time', 'dropoff_time'])
    minutes = (frame.dropoff_time - frame.pickup_time).dt.total_seconds() / 60
    sorted_distances = frame.trip_distance.sort_values(ascending=False)
    top = sorted_distances.head(2)
    fields = ['store_and_fwd_flag', 'RatecodeID', 'passenger_count', 'payment_type',
              'trip_type', 'congestion_surcharge']
    missing = frame[fields].isna()
    block = missing.all(axis=1)
    vendor6 = frame.VendorID.eq(6)
    vendor2 = frame.VendorID.eq(2)
    missing_by_vendor = frame.assign(block=block).groupby('VendorID').block.agg(['size', 'sum'])
    amount_fields = ['fare_amount', 'extra', 'mta_tax', 'tip_amount', 'tolls_amount',
                     'improvement_surcharge', 'congestion_surcharge', 'cbd_congestion_fee']
    residual = (frame.total_amount - frame[amount_fields].sum(axis=1)).round(2)
    reconciled = residual.abs().le(.01)
    by_vendor = frame.assign(reconciled=reconciled).groupby('VendorID').reconciled.agg(['size', 'sum'])
    full_vendor1 = frame.VendorID.eq(1) & frame.congestion_surcharge.notna()
    revised_residual = (frame.total_amount - frame[amount_fields[:5]].sum(axis=1)).round(2)
    payment = frame.payment_type.map(lambda x: str(int(x)) if pd.notna(x) else 'missing')
    payment_stats = frame.groupby(payment).tip_amount.agg(
        rows='size', positive=lambda s: s.gt(0).sum(), median='median'
    )

    def fare_correlation(mask):
        part = frame.loc[mask, ['trip_distance', 'fare_amount']]
        return part.trip_distance.corr(part.fare_amount, method='spearman')

    return {
        'trip-distance': {
            'largest_two_distances': top.to_list(),
            'duration_minutes_for_largest_two': minutes.loc[top.index].to_list(),
            'third_largest_distance': sorted_distances.iloc[2],
            'share_of_distance_from_top_two': top.sum() / sorted_distances.sum(),
            'raw_mean': sorted_distances.mean(),
            'mean_without_top_two': sorted_distances.iloc[2:].mean(),
            'raw_median': sorted_distances.median(),
        },
        'trip-missing': {
            'rows': len(frame),
            'rows_missing_any_of_six': missing.any(axis=1).sum(),
            'rows_missing_all_six': block.sum(),
            'missing_by_vendor': missing_by_vendor.rename(columns={'size': 'rows', 'sum': 'all_six_missing'}).to_dict('index'),
            'median_distance_vendor_6': frame.loc[vendor6, 'trip_distance'].median(),
            'median_distance_other_vendors': frame.loc[~vendor6, 'trip_distance'].median(),
        },
        'trip-ledger': {
            'component_sum_by_vendor': by_vendor.rename(columns={'size': 'rows', 'sum': 'reconciled'}).to_dict('index'),
            'vendor_1_with_recorded_congestion_surcharge': full_vendor1.sum(),
            'vendor_1_reconciled_with_reduced_sum': revised_residual[full_vendor1].abs().le(.01).sum(),
            'median_residual_vendor_6': residual[vendor6].median(),
        },
        'trip-tip': payment_stats.loc[['1', '2', 'missing']].to_dict('index'),
        'trip-fare': {
            'spearman_vendor_2_type_1': fare_correlation(vendor2 & frame.trip_type.eq(1)),
            'spearman_vendor_2_type_2': fare_correlation(vendor2 & frame.trip_type.eq(2)),
            'spearman_vendor_6': fare_correlation(vendor6),
            'vendor_6_rows': vendor6.sum(),
            'vendor_6_fare_3_count': (vendor6 & frame.fare_amount.eq(3)).sum(),
            'vendor_6_median_fare': frame.loc[vendor6, 'fare_amount'].median(),
            'vendor_6_median_total': frame.loc[vendor6, 'total_amount'].median(),
        },
    }


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported JSON value {type(value).__name__}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    findings = bank_checks(args.directory)
    findings.update(service_checks(args.directory))
    findings.update(trip_checks(args.directory))
    print(json.dumps(findings, default=json_scalar, allow_nan=False, sort_keys=True))
