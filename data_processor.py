import pandas as pd
import numpy as np
from config import get_accuracy_color

DIAG_VERSION = "diag_v8_2026-12-23"


def clean_numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype(str)
    s = s.str.replace(r'\s+', '', regex=True).str.replace(',', '.', regex=False)
    s = s.str.replace(r'[^\d.-]', '', regex=True)
    return pd.to_numeric(s, errors='coerce').fillna(0)


def compute_fa_agg(df_sub, subtract_rec, clip_upper=False):
    if df_sub is None or len(df_sub) == 0:
        return pd.DataFrame(columns=['*DmdUnit', 'FA_TC', 'FA_TC_adj'])
    d = df_sub.copy()
    if subtract_rec:
        d['BaseFcst_TC_S'] = d['TotFcst'] - d['FcstOverride'] - d['ReconciledFcst']
    else:
        d['BaseFcst_TC_S'] = d['TotFcst'] - d['FcstOverride']
    d['BaseError_TC_S'] = d['BaseFcst_TC_S'] - d['TotHist']
    d['Max_Base_TC_S'] = np.maximum(d['BaseFcst_TC_S'], d['TotHist']).replace(0, 1)
    d['Max_Tot_S'] = np.maximum(d['TotFcst'], d['TotHist']).replace(0, 1)
    agg = d.groupby('*DmdUnit').agg(
        AbsBase=('BaseError_TC_S', lambda x: x.abs().sum()),
        AbsTot=('TotError', lambda x: x.abs().sum()),
        SumMaxBase=('Max_Base_TC_S', 'sum'),
        SumMaxTot=('Max_Tot_S', 'sum')
    ).reset_index()
    agg['FA_TC'] = (1 - agg['AbsBase'] / agg['SumMaxBase'].replace(0, 1)) * 100
    agg['FA_TC_adj'] = (1 - agg['AbsTot'] / agg['SumMaxTot'].replace(0, 1)) * 100
    if clip_upper:
        agg['FA_TC_adj'] = agg['FA_TC_adj'].clip(upper=100)
    agg['FA_TC_adj'] = agg['FA_TC_adj'].clip(lower=0).round(1)
    agg['FA_TC'] = agg['FA_TC'].clip(lower=0).round(1)
    return agg[['*DmdUnit', 'FA_TC', 'FA_TC_adj']]


def load_and_clean_data(file_path_or_buffer, subtract_reconciled=False):
    # 1. Чтение файла
    try:
        df = pd.read_csv(file_path_or_buffer, sep=';', decimal=',', encoding='utf-8-sig')
    except Exception:
        if hasattr(file_path_or_buffer, 'seek'):
            file_path_or_buffer.seek(0)
        df = pd.read_csv(file_path_or_buffer, sep=';', decimal=',', encoding='cp1251')

    # 2. Фильтр Lag=0
    if '*FcstDate' in df.columns and '*StartDate' in df.columns:
        df['*StartDate_str'] = df['*StartDate'].astype(str).str.strip()
        df['*FcstDate_str'] = df['*FcstDate'].astype(str).str.strip()
        df = df[df['*StartDate_str'] == df['*FcstDate_str']].copy()
        df.drop(columns=['*StartDate_str', '*FcstDate_str'], inplace=True)

    # 3. Очистка чисел
    numeric_cols = [
        'TotError', 'BaseError', 'NonBaseError',
        'TotFcst', 'TotHist', 'FcstOverride', 'ReconciledFcst',
        'AbsTotError', 'MaxTotFcstHist', 'AbsBaseError', 'MaxBaseFcstHist', 'AbsPctTotError',
        'MaxNonBaseFcstHist'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = clean_numeric(df[col])

    if 'ReconciledFcst' not in df.columns:
        df['ReconciledFcst'] = 0.0

    # 4. Восстанавливаем Чистую Базу для RU
    df['BaseFcst_Clean'] = df['TotFcst'] - df['FcstOverride']
    df['BaseError_Clean'] = df['BaseFcst_Clean'] - df['TotHist']

    df['Max_Base'] = np.maximum(df['BaseFcst_Clean'], df['TotHist']).replace(0, 1)
    df['Max_Tot'] = np.maximum(df['TotFcst'], df['TotHist']).replace(0, 1)

    # 5. РАСЧЕТ НА УРОВНЕ МАГАЗИНОВ (TC)
    df_tc = df[df['*Loc'] != 'RU'].copy()

    if subtract_reconciled:
        df_tc['BaseFcst_TC'] = df_tc['TotFcst'] - df_tc['FcstOverride'] - df_tc['ReconciledFcst']
    else:
        df_tc['BaseFcst_TC'] = df_tc['TotFcst'] - df_tc['FcstOverride']

    df_tc['BaseError_TC'] = df_tc['BaseFcst_TC'] - df_tc['TotHist']
    df_tc['Max_Base_TC'] = np.maximum(df_tc['BaseFcst_TC'], df_tc['TotHist']).replace(0, 1)
    df_tc['Max_Base_TC_Raw'] = np.maximum(df_tc['BaseFcst_TC'], df_tc['TotHist'])

    # --- Диагностика 1 ---
    if len(df_tc) > 0 and {'TotError', 'TotFcst', 'TotHist'}.issubset(df_tc.columns):
        check = df_tc['TotError'] - (df_tc['TotFcst'] - df_tc['TotHist'])
        check_diag = {
            'rows_df_tc': int(len(df_tc)),
            'nan_counts': df_tc[['TotError', 'TotFcst', 'TotHist']].isna().sum().to_dict(),
            'check_nan': int(check.isna().sum()),
            'check_max_abs': float(check.abs().max(skipna=True)) if check.notna().any() else None,
            'share_close_0_01': float((check.abs() < 0.01).mean()) if len(check) > 0 else None,
            'check_describe': {k: float(v) for k, v in check.describe().to_dict().items()} if len(check) > 0 else None,
        }
    else:
        check_diag = {
            'rows_df_tc': int(len(df_tc)),
            'error': 'Нет строк df_tc или отсутствуют колонки TotError / TotFcst / TotHist'
        }

    # --- Диагностика 2 ---
    if len(df_tc) > 0 and {'TotFcst', 'TotHist'}.issubset(df_tc.columns):
        zero_rows = df_tc[(df_tc['TotFcst'] == 0) & (df_tc['TotHist'] == 0)].copy()
        zero_zero_total = int(len(zero_rows))
        zero_zero_share = float(zero_zero_total / len(df_tc)) if len(df_tc) > 0 else 0.0

        if zero_zero_total > 0:
            vc = zero_rows['*DmdUnit'].value_counts().head(10).reset_index()
            vc.columns = ['*DmdUnit', 'zero_zero_count']
            zero_zero_top10_df = vc
            zero_zero_per_sku = zero_rows['*DmdUnit'].value_counts()
        else:
            zero_zero_top10_df = pd.DataFrame(columns=['*DmdUnit', 'zero_zero_count'])
            zero_zero_per_sku = pd.Series(dtype=int)
    else:
        zero_zero_total = 0
        zero_zero_share = 0.0
        zero_zero_top10_df = pd.DataFrame(columns=['*DmdUnit', 'zero_zero_count'])
        zero_zero_per_sku = pd.Series(dtype=int)

    # Агрегация по ТЦ
    if len(df_tc) > 0:
        tc_agg = df_tc.groupby('*DmdUnit').agg(
            Sum_Abs_BaseErr_TC=('BaseError_TC', lambda x: x.abs().sum()),
            Sum_Abs_TotErr_TC=('TotError', lambda x: x.abs().sum()),
            Sum_Max_Base_TC=('Max_Base_TC', 'sum'),
            Sum_Max_Tot_TC=('Max_Tot', 'sum'),
            Sum_Max_Base_Raw_TC=('Max_Base_TC_Raw', 'sum'),
            Sum_BaseErr_TC=('BaseError_TC', 'sum'),
            Sum_TotErr_TC=('TotError', 'sum'),
            Sum_Hist_TC=('TotHist', 'sum'),
            Sum_Fcst_TC=('TotFcst', 'sum'),
        ).reset_index()

        tc_agg['FA_TC'] = (
            (1 - (tc_agg['Sum_Abs_BaseErr_TC'] / tc_agg['Sum_Max_Base_TC'])) * 100
        ).clip(lower=0).round(1)

        tc_agg['FA_TC_adj'] = (
            (1 - (tc_agg['Sum_Abs_TotErr_TC'] / tc_agg['Sum_Max_Tot_TC'])) * 100
        ).clip(lower=0).round(1)

        tc_agg['FA_TC_no_fix'] = (
            (1 - (
                tc_agg['Sum_Abs_BaseErr_TC'] / tc_agg['Sum_Max_Base_Raw_TC'].replace(0, 1)
            )) * 100
        ).clip(lower=0).round(1)

        safe_hist = tc_agg['Sum_Hist_TC'].replace(0, np.nan)
        safe_fcst = tc_agg['Sum_Fcst_TC'].replace(0, np.nan)
        safe_max_of_sums = np.maximum(tc_agg['Sum_Hist_TC'], tc_agg['Sum_Fcst_TC']).replace(0, np.nan)

        tc_agg['FA_wmape_hist'] = ((1 - (tc_agg['Sum_Abs_TotErr_TC'] / safe_hist)) * 100).round(1)
        tc_agg['FA_wmape_fcst'] = ((1 - (tc_agg['Sum_Abs_TotErr_TC'] / safe_fcst)) * 100).round(1)
        tc_agg['FA_max_of_sums'] = ((1 - (tc_agg['Sum_Abs_TotErr_TC'] / safe_max_of_sums)) * 100).clip(lower=0).round(1)

        df_tc['FA_row_max'] = ((1 - (df_tc['TotError'].abs() / df_tc['Max_Tot'].replace(0, 1))) * 100)
        df_tc['FA_row_hist'] = ((1 - (df_tc['TotError'].abs() / df_tc['TotHist'].replace(0, np.nan))) * 100)
        df_tc['FA_row_max_clipped'] = df_tc['FA_row_max'].clip(0, 100)

        simple_avg_max = df_tc.groupby('*DmdUnit')['FA_row_max'].mean().rename('FA_simple_avg')
        simple_avg_hist = df_tc.groupby('*DmdUnit')['FA_row_hist'].mean().rename('FA_simple_avg_hist')
        simple_avg_clipped = df_tc.groupby('*DmdUnit')['FA_row_max_clipped'].mean().rename('FA_simple_avg_clipped')

        tc_agg = tc_agg.merge(simple_avg_max, on='*DmdUnit', how='left')
        tc_agg = tc_agg.merge(simple_avg_hist, on='*DmdUnit', how='left')
        tc_agg = tc_agg.merge(simple_avg_clipped, on='*DmdUnit', how='left')

        df_tc_hist_pos = df_tc[df_tc['TotHist'] > 0]
        if len(df_tc_hist_pos) > 0:
            agg_nz_hist = df_tc_hist_pos.groupby('*DmdUnit').agg(
                AbsErr=('TotError', lambda x: x.abs().sum()),
                SumMax=('Max_Tot', 'sum'),
            ).reset_index()
            agg_nz_hist['FA_no_zero_hist'] = ((1 - (agg_nz_hist['AbsErr'] / agg_nz_hist['SumMax'].replace(0, 1))) * 100).round(1)
            tc_agg = tc_agg.merge(agg_nz_hist[['*DmdUnit', 'FA_no_zero_hist']], on='*DmdUnit', how='left')
        else:
            tc_agg['FA_no_zero_hist'] = np.nan

        df_tc_fcst_pos = df_tc[df_tc['TotFcst'] > 0]
        if len(df_tc_fcst_pos) > 0:
            agg_nz_fcst = df_tc_fcst_pos.groupby('*DmdUnit').agg(
                AbsErr=('TotError', lambda x: x.abs().sum()),
                SumMax=('Max_Tot', 'sum'),
            ).reset_index()
            agg_nz_fcst['FA_no_zero_fcst'] = ((1 - (agg_nz_fcst['AbsErr'] / agg_nz_fcst['SumMax'].replace(0, 1))) * 100).round(1)
            tc_agg = tc_agg.merge(agg_nz_fcst[['*DmdUnit', 'FA_no_zero_fcst']], on='*DmdUnit', how='left')
        else:
            tc_agg['FA_no_zero_fcst'] = np.nan

        tc_agg['bias_TC'] = ((tc_agg['Sum_BaseErr_TC'] / tc_agg['Sum_Hist_TC'].replace(0, 1)) * 100).round(1)
        tc_agg['bias_TC_adj'] = ((tc_agg['Sum_TotErr_TC'] / tc_agg['Sum_Hist_TC'].replace(0, 1)) * 100).round(1)
    else:
        tc_agg = pd.DataFrame(columns=[
            '*DmdUnit', 'FA_TC', 'FA_TC_adj', 'FA_TC_no_fix',
            'FA_wmape_hist', 'FA_wmape_fcst', 'FA_max_of_sums',
            'FA_simple_avg', 'FA_simple_avg_hist', 'FA_simple_avg_clipped',
            'FA_no_zero_hist', 'FA_no_zero_fcst',
            'bias_TC', 'bias_TC_adj'
        ])

    # 6. РАСЧЕТ НА УРОВНЕ СТРАНЫ (RU)
    df_ru = df[df['*Loc'] == 'RU'].copy()

    if len(df_ru) > 0:
        df_ru['FA_RU'] = ((1 - (df_ru['BaseError_Clean'].abs() / df_ru['Max_Base'])) * 100).clip(lower=0).round(1)
        df_ru['FA_RU_adj'] = ((1 - (df_ru['TotError'].abs() / df_ru['Max_Tot'])) * 100).clip(lower=0).round(1)
        df_ru['bias'] = ((df_ru['BaseError_Clean'] / df_ru['TotHist'].replace(0, 1)) * 100).round(1)
        df_ru['bias_adj'] = ((df_ru['TotError'] / df_ru['TotHist'].replace(0, 1)) * 100).round(1)
    else:
        df_ru = pd.DataFrame(columns=['*DmdUnit', 'FA_RU', 'FA_RU_adj', 'bias', 'bias_adj'])

    # 7. СКЛЕИВАЕМ RU и TC
    df_final = pd.merge(df_ru, tc_agg, on='*DmdUnit', how='left')

    for col in ['FA_TC', 'FA_TC_no_fix']:
        if col in df_final.columns:
            df_final[col] = df_final[col].fillna(df_final['FA_RU'])
    for col in ['FA_TC_adj']:
        if col in df_final.columns:
            df_final[col] = df_final[col].fillna(df_final['FA_RU_adj'])

    if 'art_name' not in df_final.columns:
        df_final['art_name'] = df_final['*DmdUnit'].astype(str)

    # 8. FA_dashboard
    if 'FA_original' in df_final.columns:
        df_final['FA_dashboard'] = clean_numeric(df_final['FA_original'])
        if df_final['FA_dashboard'].max() <= 1.0:
            df_final['FA_dashboard'] = (df_final['FA_dashboard'] * 100).round(1)
    else:
        df_final['FA_dashboard'] = np.nan

    # 9. FVA, штрафы
    df_final['FVA_Planned'] = (df_final['FA_RU_adj'] - df_final['FA_RU']).round(1)
    df_final['FVA_Actual'] = (df_final['FA_TC_adj'] - df_final['FA_TC']).round(1)
    df_final['Incorrect_Split'] = (df_final['FA_RU_adj'] - df_final['FA_TC_adj']).round(1)

    df_final['diff_tc'] = (df_final['FA_dashboard'] - df_final['FA_TC_adj']).round(1)
    df_final['diff_ru'] = (df_final['FA_dashboard'] - df_final['FA_RU_adj']).round(1)

    diff_tc_mae = float(df_final['diff_tc'].abs().mean()) if df_final['diff_tc'].notna().any() else np.nan
    diff_ru_mae = float(df_final['diff_ru'].abs().mean()) if df_final['diff_ru'].notna().any() else np.nan

    # MAE кандидатов
    candidate_cols = [
        'FA_TC_adj', 'FA_wmape_hist', 'FA_wmape_fcst', 'FA_max_of_sums',
        'FA_simple_avg', 'FA_simple_avg_hist', 'FA_simple_avg_clipped',
        'FA_no_zero_hist', 'FA_no_zero_fcst'
    ]
    candidate_maes = {}
    if df_final['FA_dashboard'].notna().any():
        valid_mask = df_final['FA_dashboard'].notna()
        for col in candidate_cols:
            if col in df_final.columns:
                both = valid_mask & df_final[col].notna()
                if both.any():
                    candidate_maes[col] = float((df_final.loc[both, 'FA_dashboard'] - df_final.loc[both, col]).abs().mean())
    candidate_maes_df = (
        pd.DataFrame([{'candidate': k, 'MAE_vs_dashboard': v} for k, v in candidate_maes.items()])
        .sort_values('MAE_vs_dashboard')
        if candidate_maes else pd.DataFrame(columns=['candidate', 'MAE_vs_dashboard'])
    )

    # 10. avg_price
    if 'avg_price' not in df_final.columns:
        df_final['avg_price'] = 1.0
    else:
        df_final['avg_price'] = clean_numeric(df_final['avg_price'])

    # 11. Размеры и цвета
    df_final['volume'] = df_final['TotHist']
    max_volume = df_final['volume'].max()
    df_final['size_factor'] = ((df_final['volume'] / max_volume).round(2) if max_volume > 0 else 0)

    df_final['color_planned'] = df_final['FA_RU_adj'].apply(get_accuracy_color)
    df_final['color_actual'] = df_final['FA_TC_adj'].apply(get_accuracy_color)
    df_final['color_base'] = df_final['FA_RU'].apply(get_accuracy_color)

    top_5_threshold = (df_final['size_factor'].nlargest(5).min() if len(df_final) >= 5 else 0)
    df_final['is_top_5'] = df_final['size_factor'] >= top_5_threshold

    # --- Таблица топ-10 по расхождению ---
    if df_final['diff_tc'].notna().any():
        top_diff = df_final.assign(abs_diff=df_final['diff_tc'].abs()).nlargest(10, 'abs_diff').copy()
        top_diff['zero_zero_count'] = top_diff['*DmdUnit'].map(zero_zero_per_sku).fillna(0).astype(int)
        cols_to_show = [
            '*DmdUnit', 'FA_TC_adj', 'FA_dashboard', 'diff_tc',
            'FA_wmape_hist', 'FA_wmape_fcst', 'FA_max_of_sums',
            'FA_simple_avg', 'FA_simple_avg_hist', 'FA_simple_avg_clipped',
            'FA_no_zero_hist', 'FA_no_zero_fcst', 'zero_zero_count'
        ]
        cols_to_show = [c for c in cols_to_show if c in top_diff.columns]
        top_diff_table = top_diff[cols_to_show].reset_index(drop=True)
    else:
        top_diff_table = pd.DataFrame(columns=['*DmdUnit', 'FA_TC_adj', 'FA_dashboard', 'diff_tc'])

    # =========================================================
    # ГИПОТЕЗЫ (H1–H10)
    # =========================================================
    hypotheses = []

    if 'check_max_abs' in check_diag and check_diag['check_max_abs'] is not None:
        status = '✅ OK' if check_diag['check_max_abs'] < 0.01 else '❌ Issue'
        detail = f"max|TotError - (TotFcst - TotHist)| = {check_diag['check_max_abs']:.3e}"
    else:
        status = 'ℹ️ Info'
        detail = 'Нет данных для проверки'
    hypotheses.append({'id': 'H1', 'hypothesis': 'TotError = TotFcst - TotHist', 'status': status, 'detail': detail})

    status = '✅ OK' if zero_zero_total == 0 else '⚠️ Check'
    detail = f"Строк 0/0: {zero_zero_total} ({zero_zero_share * 100:.2f}%)"
    hypotheses.append({'id': 'H2', 'hypothesis': 'Раздутие знаменателя строками 0/0 (replace(0,1))', 'status': status, 'detail': detail})

    key_cols = ['*DmdUnit', '*Loc', '*StartDate']
    if all(c in df_tc.columns for c in key_cols) and len(df_tc) > 0:
        dups = int(df_tc.duplicated(subset=key_cols).sum())
        status = '✅ OK' if dups == 0 else '⚠️ Check'
        detail = f"Дублей по ключу SKU+Loc+StartDate: {dups}"
    else:
        status = 'ℹ️ Info'
        detail = 'Не хватает колонок для проверки'
    hypotheses.append({'id': 'H3', 'hypothesis': 'Дубли по ключу SKU+Loc+StartDate', 'status': status, 'detail': detail})

    if '*StartDate' in df_tc.columns and len(df_tc) > 0:
        n_dates = int(df_tc['*StartDate'].nunique())
        status = '✅ OK' if n_dates <= 1 else '⚠️ Check'
        detail = f"Уникальных *StartDate: {n_dates}"
    else:
        status = 'ℹ️ Info'
        detail = 'Нет колонки *StartDate'
    hypotheses.append({'id': 'H4', 'hypothesis': 'Несколько дат/снапшотов в файле', 'status': status, 'detail': detail})

    ready_cols = [c for c in ['AbsTotError', 'MaxTotFcstHist', 'AbsBaseError', 'MaxBaseFcstHist', 'AbsPctTotError'] if c in df_tc.columns]
    if ready_cols:
        status = 'ℹ️ Info'
        detail = f"Есть готовые колонки: {ready_cols}"
    else:
        status = '✅ OK'
        detail = 'Готовых колонок Abs*/Max* нет'
    hypotheses.append({'id': 'H5', 'hypothesis': 'Использование готовых колонок Abs*/Max* из выгрузки', 'status': status, 'detail': detail})

    if '*Loc' in df_tc.columns and len(df_tc) > 0:
        non_std = int(df_tc[~df_tc['*Loc'].astype(str).str.match(r'^ST', na=False)]['*Loc'].nunique())
        status = '✅ OK' if non_std == 0 else '⚠️ Check'
        detail = f"Уникальных *Loc, не начинающихся с 'ST': {non_std}"
    else:
        status = 'ℹ️ Info'
        detail = 'Нет колонки *Loc'
    hypotheses.append({'id': 'H6', 'hypothesis': 'Служебные локации (онлайн, DC, тестовые)', 'status': status, 'detail': detail})

    if '*DmdUnit' in df_final.columns:
        dup_sku = int(df_final['*DmdUnit'].duplicated().sum())
        n_fa_nan = int(df_final['FA_dashboard'].isna().sum()) if 'FA_dashboard' in df_final.columns else -1
        status = '✅ OK' if dup_sku == 0 and n_fa_nan <= 0 else '⚠️ Check'
        detail = f"Дублей *DmdUnit в df_final: {dup_sku}; FA_dashboard NaN: {n_fa_nan}"
    else:
        status = 'ℹ️ Info'
        detail = 'Нет *DmdUnit'
    hypotheses.append({'id': 'H7', 'hypothesis': 'VLOOKUP связка FA_original (дубли/пропуски)', 'status': status, 'detail': detail})

    if 'TotHist' in df_tc.columns and len(df_tc) > 0:
        n_neg = int((df_tc['TotHist'] < 0).sum())
        status = '✅ OK' if n_neg == 0 else '⚠️ Check'
        detail = f"Строк с TotHist < 0: {n_neg}"
    else:
        status = 'ℹ️ Info'
        detail = 'Нет TotHist'
    hypotheses.append({'id': 'H8', 'hypothesis': 'Отрицательные продажи / возвраты', 'status': status, 'detail': detail})

    info_cols = [c for c in ['CMA', 'Dur', 'Model', '*Type', '*FcstID'] if c in df_tc.columns]
    if info_cols and len(df_tc) > 0:
        nu = {c: int(df_tc[c].nunique()) for c in info_cols}
        status = 'ℹ️ Info'
        detail = '; '.join([f"{k}: {v}" for k, v in nu.items()])
    else:
        status = 'ℹ️ Info'
        detail = 'Нет доп. колонок'
    hypotheses.append({'id': 'H9', 'hypothesis': 'Множественные CMA/Dur/Model/Type', 'status': status, 'detail': detail})

    if all(c in df_tc.columns for c in ['TotFcst', 'TotHist']) and len(df_tc) > 0:
        frac = bool(((df_tc['TotFcst'] % 1 != 0).any() or (df_tc['TotHist'] % 1 != 0).any()))
        status = '✅ OK' if not frac else 'ℹ️ Info'
        detail = 'Есть дробные части' if frac else 'Все значения целые'
    else:
        status = 'ℹ️ Info'
        detail = 'Нет данных'
    hypotheses.append({'id': 'H10', 'hypothesis': 'Округление до агрегации', 'status': status, 'detail': detail})

    # =========================================================
    # НОВЫЕ ГИПОТЕЗЫ (H11–H15)
    # =========================================================
    new_hypotheses = []
    abs_pct_results = []
    subset_results = []
    alt_results = []

    # H11a: AbsTotError == |TotError|
    if all(c in df_tc.columns for c in ['AbsTotError', 'TotError']) and len(df_tc) > 0:
        diff_abs = (df_tc['AbsTotError'] - df_tc['TotError'].abs()).abs()
        max_diff_abs = float(diff_abs.max())
        share_ok = float((diff_abs < 0.01).mean())
        status = '✅ OK' if max_diff_abs < 0.01 else '⚠️ Check'
        new_hypotheses.append({
            'id': 'H11a', 'hypothesis': 'AbsTotError == |TotError|',
            'status': status,
            'detail': f"max diff = {max_diff_abs:.4g}, share <0.01 = {share_ok:.2%}"
        })
    else:
        new_hypotheses.append({'id': 'H11a', 'hypothesis': 'AbsTotError == |TotError|', 'status': 'ℹ️ Info', 'detail': 'нет колонок'})

    # H11b: MaxTotFcstHist == max(TotFcst, TotHist)
    if all(c in df_tc.columns for c in ['MaxTotFcstHist', 'TotFcst', 'TotHist']) and len(df_tc) > 0:
        calc_max = np.maximum(df_tc['TotFcst'], df_tc['TotHist'])
        diff_max = (df_tc['MaxTotFcstHist'] - calc_max).abs()
        max_diff_max = float(diff_max.max())
        share_ok_max = float((diff_max < 0.01).mean())
        status = '✅ OK' if max_diff_max < 0.01 else '⚠️ Check'
        new_hypotheses.append({
            'id': 'H11b', 'hypothesis': 'MaxTotFcstHist == max(TotFcst, TotHist)',
            'status': status,
            'detail': f"max diff = {max_diff_max:.4g}, share <0.01 = {share_ok_max:.2%}"
        })
    else:
        new_hypotheses.append({'id': 'H11b', 'hypothesis': 'MaxTotFcstHist == max(TotFcst, TotHist)', 'status': 'ℹ️ Info', 'detail': 'нет колонок'})

    # H12: FA_dashboard = 100 - AbsPctTotError (разные агрегации)
    if 'AbsPctTotError' in df_tc.columns and len(df_tc) > 0:
        d12 = df_tc.copy()
        d12['FA_row_abs_pct'] = 100 - d12['AbsPctTotError']
        simple = d12.groupby('*DmdUnit')['FA_row_abs_pct'].mean().rename('FA_simple_abs_pct')
        if 'MaxTotFcstHist' in d12.columns:
            def wavg(g):
                w = g['MaxTotFcstHist']
                return np.average(g['FA_row_abs_pct'], weights=w) if w.sum() > 0 else g['FA_row_abs_pct'].mean()
            weighted = d12.groupby('*DmdUnit').apply(wavg).rename('FA_weighted_abs_pct')
        else:
            weighted = simple.rename('FA_weighted_abs_pct')
        tmp = df_final[['*DmdUnit', 'FA_dashboard']].merge(simple, on='*DmdUnit', how='left').merge(weighted, on='*DmdUnit', how='left')
        mae_simple = float((tmp['FA_dashboard'] - tmp['FA_simple_abs_pct']).abs().mean()) if tmp['FA_simple_abs_pct'].notna().any() else np.nan
        mae_weighted = float((tmp['FA_dashboard'] - tmp['FA_weighted_abs_pct']).abs().mean()) if tmp['FA_weighted_abs_pct'].notna().any() else np.nan
        abs_pct_results.append({'aggregation': 'simple mean (100 - AbsPctTotError)', 'MAE_vs_dashboard': mae_simple})
        abs_pct_results.append({'aggregation': 'weighted mean (100 - AbsPctTotError) by MaxTotFcstHist', 'MAE_vs_dashboard': mae_weighted})
        if d12['AbsPctTotError'].max() <= 1.0:
            d12['FA_row_abs_pct2'] = 1 - d12['AbsPctTotError']
            simple2 = d12.groupby('*DmdUnit')['FA_row_abs_pct2'].mean().rename('FA_simple_abs_pct2')
            tmp2 = df_final[['*DmdUnit', 'FA_dashboard']].merge(simple2, on='*DmdUnit', how='left')
            mae_simple2 = float((tmp2['FA_dashboard'] - tmp2['FA_simple_abs_pct2']).abs().mean()) if tmp2['FA_simple_abs_pct2'].notna().any() else np.nan
            abs_pct_results.append({'aggregation': 'simple mean (1 - AbsPctTotError) [доли]', 'MAE_vs_dashboard': mae_simple2})

    # H13: FA_dashboard = FA_TC или FA_RU_adj
    if 'FA_TC' in df_final.columns and df_final['FA_dashboard'].notna().any():
        mae_fa_tc = float((df_final['FA_dashboard'] - df_final['FA_TC']).abs().mean())
        abs_pct_results.append({'aggregation': 'FA_TC (без оверрайдов)', 'MAE_vs_dashboard': mae_fa_tc})
    if 'FA_RU_adj' in df_final.columns and df_final['FA_dashboard'].notna().any():
        mae_fa_ru = float((df_final['FA_dashboard'] - df_final['FA_RU_adj']).abs().mean())
        abs_pct_results.append({'aggregation': 'FA_RU_adj', 'MAE_vs_dashboard': mae_fa_ru})

    # H14: подмножества строк
    if len(df_tc) > 0:
        subsets = {
            'TotHist>0': df_tc[df_tc['TotHist'] > 0],
            'TotFcst>0': df_tc[df_tc['TotFcst'] > 0],
            'TotHist>0 & TotFcst>0': df_tc[(df_tc['TotHist'] > 0) & (df_tc['TotFcst'] > 0)],
            'FcstOverride!=0': df_tc[df_tc['FcstOverride'] != 0] if 'FcstOverride' in df_tc.columns else pd.DataFrame(),
            'FcstOverride==0': df_tc[df_tc['FcstOverride'] == 0] if 'FcstOverride' in df_tc.columns else pd.DataFrame(),
        }
        for name, sub in subsets.items():
            if len(sub) == 0:
                continue
            d = sub.copy()
            d['Max_Tot_S'] = np.maximum(d['TotFcst'], d['TotHist']).replace(0, 1)
            agg = d.groupby('*DmdUnit').agg(
                AbsTot=('TotError', lambda x: x.abs().sum()),
                SumMax=('Max_Tot_S', 'sum')
            ).reset_index()
            agg['FA_TC_adj_sub'] = ((1 - agg['AbsTot'] / agg['SumMax'].replace(0, 1)) * 100).round(1)
            tmp = df_final[['*DmdUnit', 'FA_dashboard']].merge(agg[['*DmdUnit', 'FA_TC_adj_sub']], on='*DmdUnit', how='left')
            mask = tmp['FA_dashboard'].notna() & tmp['FA_TC_adj_sub'].notna()
            mae = float((tmp.loc[mask, 'FA_dashboard'] - tmp.loc[mask, 'FA_TC_adj_sub']).abs().mean()) if mask.sum() > 0 else np.nan
            subset_results.append({'subset': name, 'rows': len(sub), 'MAE_vs_dashboard': mae})

    # H15: другие Max* и bias-like
    if len(df_tc) > 0:
        if 'MaxTotFcstHist' in df_tc.columns:
            agg = df_tc.groupby('*DmdUnit').agg(
                SumErr=('TotError', 'sum'),
                SumMax=('MaxTotFcstHist', 'sum')
            ).reset_index()
            agg['FA_bias_like'] = ((1 - agg['SumErr'].abs() / agg['SumMax'].replace(0, 1)) * 100).round(1)
            tmp = df_final[['*DmdUnit', 'FA_dashboard']].merge(agg[['*DmdUnit', 'FA_bias_like']], on='*DmdUnit', how='left')
            mask = tmp['FA_dashboard'].notna() & tmp['FA_bias_like'].notna()
            mae = float((tmp.loc[mask, 'FA_dashboard'] - tmp.loc[mask, 'FA_bias_like']).abs().mean()) if mask.sum() > 0 else np.nan
            alt_results.append({'aggregation': 'bias-like: 1 - |sum(TotError)|/sum(MaxTotFcstHist)', 'MAE_vs_dashboard': mae})
        if 'MaxBaseFcstHist' in df_tc.columns:
            agg = df_tc.groupby('*DmdUnit').agg(
                AbsTot=('TotError', lambda x: x.abs().sum()),
                SumMax=('MaxBaseFcstHist', 'sum')
            ).reset_index()
            agg['FA_MaxBase'] = ((1 - agg['AbsTot'] / agg['SumMax'].replace(0, 1)) * 100).round(1)
            tmp = df_final[['*DmdUnit', 'FA_dashboard']].merge(agg[['*DmdUnit', 'FA_MaxBase']], on='*DmdUnit', how='left')
            mask = tmp['FA_dashboard'].notna() & tmp['FA_MaxBase'].notna()
            mae = float((tmp.loc[mask, 'FA_dashboard'] - tmp.loc[mask, 'FA_MaxBase']).abs().mean()) if mask.sum() > 0 else np.nan
            alt_results.append({'aggregation': '1 - sum(|TotError|)/sum(MaxBaseFcstHist)', 'MAE_vs_dashboard': mae})
        if 'MaxNonBaseFcstHist' in df_tc.columns:
            agg = df_tc.groupby('*DmdUnit').agg(
                AbsTot=('TotError', lambda x: x.abs().sum()),
                SumMax=('MaxNonBaseFcstHist', 'sum')
            ).reset_index()
            agg['FA_MaxNonBase'] = ((1 - agg['AbsTot'] / agg['SumMax'].replace(0, 1)) * 100).round(1)
            tmp = df_final[['*DmdUnit', 'FA_dashboard']].merge(agg[['*DmdUnit', 'FA_MaxNonBase']], on='*DmdUnit', how='left')
            mask = tmp['FA_dashboard'].notna() & tmp['FA_MaxNonBase'].notna()
            mae = float((tmp.loc[mask, 'FA_dashboard'] - tmp.loc[mask, 'FA_MaxNonBase']).abs().mean()) if mask.sum() > 0 else np.nan
            alt_results.append({'aggregation': '1 - sum(|TotError|)/sum(MaxNonBaseFcstHist)', 'MAE_vs_dashboard': mae})

    # --- Сценарии ---
    scenarios = []
    base_mae = diff_tc_mae
    scenarios.append({'scenario': 'base (текущий)', 'mae': base_mae, 'improvement': 0.0})

    def _calc_mae(agg_df, fa_col='FA_TC_adj'):
        if agg_df is None or len(agg_df) == 0:
            return np.nan
        temp = df_final[['*DmdUnit', 'FA_dashboard']].copy()
        temp = temp.merge(agg_df[['*DmdUnit', fa_col]], on='*DmdUnit', how='left')
        mask = temp['FA_dashboard'].notna() & temp[fa_col].notna()
        if mask.sum() == 0:
            return np.nan
        return float((temp.loc[mask, 'FA_dashboard'] - temp.loc[mask, fa_col]).abs().mean())

    if len(df_tc) > 0:
        if '*StartDate' in df_tc.columns:
            dates = df_tc['*StartDate'].dropna().unique()
            if len(dates) > 1:
                d = df_tc[df_tc['*StartDate'] == dates[0]].copy()
                agg = compute_fa_agg(d, subtract_reconciled)
                mae = _calc_mae(agg)
                scenarios.append({
                    'scenario': f'date_filter ({dates[0]})',
                    'mae': mae,
                    'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
                })

        if all(c in df_tc.columns for c in ['*DmdUnit', '*Loc', '*StartDate']):
            d = df_tc.drop_duplicates(subset=['*DmdUnit', '*Loc', '*StartDate'], keep='last').copy()
            agg = compute_fa_agg(d, subtract_reconciled)
            mae = _calc_mae(agg)
            scenarios.append({
                'scenario': 'dedup_last',
                'mae': mae,
                'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
            })

        if '*Loc' in df_tc.columns:
            d = df_tc[df_tc['*Loc'].astype(str).str.match(r'^ST', na=False)].copy()
            agg = compute_fa_agg(d, subtract_reconciled)
            mae = _calc_mae(agg)
            scenarios.append({
                'scenario': 'exclude_service_loc',
                'mae': mae,
                'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
            })

        if 'TotHist' in df_tc.columns:
            d = df_tc[df_tc['TotHist'] > 0].copy()
            agg = compute_fa_agg(d, subtract_reconciled)
            mae = _calc_mae(agg)
            scenarios.append({
                'scenario': 'exclude_negative_hist',
                'mae': mae,
                'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
            })

        if all(c in df_tc.columns for c in ['AbsTotError', 'MaxTotFcstHist']):
            d = df_tc.copy()
            agg = d.groupby('*DmdUnit').agg(
                AbsTot=('AbsTotError', 'sum'),
                SumMax=('MaxTotFcstHist', 'sum')
            ).reset_index()
            agg['FA_TC_adj'] = ((1 - agg['AbsTot'] / agg['SumMax'].replace(0, 1)) * 100).round(1)
            mae = _calc_mae(agg)
            scenarios.append({
                'scenario': 'use_ready_cols (AbsTotError/MaxTotFcstHist)',
                'mae': mae,
                'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
            })

        agg = compute_fa_agg(df_tc.copy(), subtract_reconciled, clip_upper=True)
        mae = _calc_mae(agg)
        scenarios.append({
            'scenario': 'clip_upper_100',
            'mae': mae,
            'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
        })

        if all(c in df_tc.columns for c in ['TotFcst', 'TotHist', 'FcstOverride']):
            d = df_tc.copy()
            d['TotFcst'] = d['TotFcst'].round(0)
            d['TotHist'] = d['TotHist'].round(0)
            d['FcstOverride'] = d['FcstOverride'].round(0)
            agg = compute_fa_agg(d, subtract_reconciled)
            mae = _calc_mae(agg)
            scenarios.append({
                'scenario': 'round_before_agg',
                'mae': mae,
                'improvement': (base_mae - mae) if pd.notna(mae) else np.nan
            })

    # 12. Итоговые метрики
    sum_hist = df_final['TotHist'].sum() if 'TotHist' in df_final.columns else 0
    sum_base_err = df_final['BaseError_Clean'].sum() if 'BaseError_Clean' in df_final.columns else 0
    sum_tot_err = df_final['TotError'].sum() if 'TotError' in df_final.columns else 0

    def weighted_avg(series):
        if df_final['volume'].sum() > 0:
            return float(np.average(series.fillna(0), weights=df_final['volume']))
        return float(series.mean()) if len(series) > 0 else 0.0

    totals = {
        'bias_base': float((sum_base_err / sum_hist * 100) if sum_hist > 0 else 0),
        'bias_final': float((sum_tot_err / sum_hist * 100) if sum_hist > 0 else 0),
        'fa_ru_base': weighted_avg(df_final['FA_RU']),
        'fa_ru_adj': weighted_avg(df_final['FA_RU_adj']),
        'fa_tc_base': weighted_avg(df_final['FA_TC']),
        'fa_tc_adj': weighted_avg(df_final['FA_TC_adj']),
        'fva_planned': weighted_avg(df_final['FVA_Planned']),
        'fva_actual': weighted_avg(df_final['FVA_Actual']),
        'avg_split_penalty': weighted_avg(df_final['Incorrect_Split']),
        'diff_tc': diff_tc_mae,
        'diff_ru': diff_ru_mae,
        'diagnostics': {
            'diag_version': DIAG_VERSION,
            'subtract_reconciled': bool(subtract_reconciled),
            'check_diag': check_diag,
            'zero_zero_total': zero_zero_total,
            'zero_zero_share': zero_zero_share,
            'zero_zero_top10': zero_zero_top10_df,
            'top_diff_table': top_diff_table,
            'candidate_maes': candidate_maes_df,
            'hypotheses': hypotheses,
            'scenarios': scenarios,
            'new_hypotheses': new_hypotheses,
            'abs_pct_results': abs_pct_results,
            'subset_results': subset_results,
            'alt_results': alt_results,
        }
    }

    return df_final, totals