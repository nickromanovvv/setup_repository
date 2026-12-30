import pandas as pd
import numpy as np

def clean_numeric(series):
    s = series.astype(str)
    s = s.str.replace(r'\s+', '', regex=True).str.replace(',', '.', regex=False)
    s = s.str.replace(r'[^\d.-]', '', regex=True)
    return pd.to_numeric(s, errors='coerce').fillna(0)

def prepare_perft_data(input_csv, output_file):
    df = pd.read_csv(input_csv, sep=';')
    
    # 1. ФИЛЬТР: Оставляем только Lag=0 (где StartDate == FcstDate)
    # Приводим к строке, чтобы избежать проблем с форматами
    df = df[df['*StartDate'].astype(str) == df['*FcstDate'].astype(str)].copy()
    print(f"Строк после фильтрации (Lag=0): {len(df)}")
    
    # 2. ОЧИСТКА ЧИСЕЛ
    numeric_cols = ['FcstOverride', 'TotFcst', 'TotHist', 'TotError']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = clean_numeric(df[col])
            
    # 3. ПРАВИЛЬНЫЙ РАСЧЕТ МЕТРИК (по вашей формуле)
    # Защита от деления на 0
    df['max_val'] = df[['TotHist', 'TotFcst']].max(axis=1).replace(0, 1)
    df['TotHist_safe'] = df['TotHist'].replace(0, 1)

    # База без оверрайдов = TotFcst - FcstOverride
    df['BaseFcst_Corrected'] = df['TotFcst'] - df['FcstOverride']
    
    # Ошибки
    df['error_base'] = df['BaseFcst_Corrected'] - df['TotHist']
    df['error_adj'] = df['TotError'] # TotFcst - TotHist
    
    # FA (в %)
    df['FA'] = (1 - (df['error_base'].abs() / df['max_val'])) * 100
    df['FA_adj'] = (1 - (df['error_adj'].abs() / df['max_val'])) * 100
    
    # Округляем FA
    df['FA'] = df['FA'].round(1)
    df['FA_adj'] = df['FA_adj'].round(1)
    df['FVA'] = (df['FA_adj'] - df['FA']).round(1)

    # Bias (в %)
    df['bias'] = ((df['error_base'] / df['TotHist_safe']) * 100).round(1)
    df['bias_adj'] = ((df['error_adj'] / df['TotHist_safe']) * 100).round(1)
    df['bias_diff'] = (df['bias_adj'] - df['bias']).round(1)

    # 4. РАЗМЕР И ОБЪЕМ
    df['delta_override'] = df['FcstOverride']
    df['volume'] = df['TotHist']
    max_volume = df['volume'].max()
    df['size_factor'] = (df['volume'] / max_volume).round(2) if max_volume > 0 else 0
    df['avg_price'] = 1.0

    # 5. ФОРМИРОВАНИЕ ИТОГОВОГО ФАЙЛА
    target_columns = [
        '*DmdUnit', '*StartDate', 'AbsBaseError', 'AbsNonBaseError', 'AbsPctTotError', 
        'AbsTotError', 'BaseError', 'BaseFcst', 'BaseHist', 'DataDrivenEvents', 
        'FcstOverride', 'MaxBaseFcstHist', 'MaxNonBaseFcstHist', 'MaxTotFcstHist', 
        'NonBaseError', 'NonBaseFcst', 'NonBaseHist', 'ReconciledFcst', 'TotError', 
        'TotFcst', 'TotHist', 'avg_price', 'volume', 'size_factor', 'delta_override', 
        'FA_adj', 'FA', 'FVA', 'bias', 'bias_adj', 'bias_diff'
    ]
    
    existing_cols = [col for col in target_columns if col in df.columns]
    final_df = df[existing_cols].copy()

    # 6. СОХРАНЕНИЕ
    final_df.to_csv(output_file, index=False, sep=';', decimal=',', encoding='utf-8-sig')
    print(f"✅ Готово! Сохранено строк: {len(final_df)}")
    return final_df

if __name__ == "__main__":
    prepare_perft_data('perf_static_raw.csv', 'pattern_learn_fixed.csv')