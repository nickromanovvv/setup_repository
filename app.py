import numpy as np
import pandas as pd
import streamlit as st
from data_processor import load_and_clean_data
from visualizations import create_ideal_chart, create_actual_chart, create_dumbbell_chart

CACHE_VERSION = "diag_v8_2026-12-23"


@st.cache_data(show_spinner=False)
def get_cached_data(file, version, subtract_reconciled):
    return load_and_clean_data(file, subtract_reconciled=subtract_reconciled)


st.set_page_config(page_title="FVA Dashboard", layout="wide")
st.title("📊 Forecast Quality Audit (RU vs Store Level)")

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload CSV file (with Stores and RU)", type=['csv'])
    if st.button("🔄 Clear cache & reload"):
        st.cache_data.clear()
        st.rerun()
    st.markdown("---")

if uploaded_file is not None:
    with st.sidebar:
        st.header("Filters & Options")
        subtract_reconciled = st.checkbox(
            "Вычитать ReconciledFcst из Base (Store level)",
            value=False,
            help=(
                "Если включено: BaseFcst на уровне ТЦ = TotFcst - FcstOverride - ReconciledFcst. "
                "Если выключено: BaseFcst = TotFcst - FcstOverride. "
                "Подписи и метрики остаются одинаковыми, меняются только значения."
            )
        )

    with st.spinner('Processing data...'):
        df, totals = get_cached_data(uploaded_file, CACHE_VERSION, subtract_reconciled)

    with st.sidebar:
        max_rows = len(df)
        top_n = st.slider(
            "Top-N items (by volume):",
            min_value=1,
            max_value=max(1, max_rows),
            value=min(50, max(1, max_rows)),
            step=10 if max_rows > 10 else 1
        )

        min_bias_val = min(df['bias'].min(), df['bias_adj'].min())
        max_bias_val = max(df['bias'].max(), df['bias_adj'].max())

        if pd.isna(min_bias_val):
            min_bias_val = -100.0
        if pd.isna(max_bias_val):
            max_bias_val = 100.0

        bias_range = st.slider(
            "Bias Range (%)",
            min_value=float(min_bias_val),
            max_value=float(max_bias_val),
            value=(float(min_bias_val), float(max_bias_val)),
            step=1.0
        )

        fva_filter = st.radio(
            "Filter by Planned FVA",
            ["All", "Positive (FVA > 0)", "Negative (FVA < 0)"]
        )

    filtered_df = df.nlargest(top_n, 'volume').copy()
    filtered_df = filtered_df[
        (filtered_df['bias'] >= bias_range[0]) &
        (filtered_df['bias'] <= bias_range[1]) &
        (filtered_df['bias_adj'] >= bias_range[0]) &
        (filtered_df['bias_adj'] <= bias_range[1])
    ]

    if fva_filter == "Positive (FVA > 0)":
        filtered_df = filtered_df[filtered_df['FVA_Planned'] > 0]
    elif fva_filter == "Negative (FVA < 0)":
        filtered_df = filtered_df[filtered_df['FVA_Planned'] < 0]

    # --- МЕТРИКИ СВЕРХУ ---
    st.markdown("### Overall Metrics")

    def metric_html_2val(title, val1, val2, label1="", label2="", color1="gray", color2="green"):
        return f"""
        <div style="background-color: #f9f9f9; padding: 15px; border-radius: 10px; text-align: center; border: 1px solid #e0e0e0; height: 100%;">
            <div style="font-size: 13px; color: #666; margin-bottom: 8px;">{title}</div>
            <div style="font-size: 20px; font-weight: bold;">
                <span style="color: {color1};">{float(val1):.1f}%</span>
                <span style="color: #999; font-size: 16px;">➔</span>
                <span style="color: {color2};">{float(val2):.1f}%</span>
            </div>
            <div style="font-size: 11px; color: #888; margin-top: 5px;">{label1} ➔ {label2}</div>
        </div>
        """

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(metric_html_2val(
            "Bias (Base ➔ Final)",
            totals['bias_base'], totals['bias_final'],
            "RU Base", "RU Final",
            color1="#c62828" if totals['bias_base'] < 0 else "gray",
            color2="#2e7d32" if abs(totals['bias_final']) < abs(totals['bias_base']) else "#c62828"
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(metric_html_2val(
            "RU Accuracy (Base ➔ Planned)",
            totals['fa_ru_base'], totals['fa_ru_adj'],
            "FA_RU", "FA_RU_adj",
            color1="gray", color2="#2e7d32"
        ), unsafe_allow_html=True)

    with col3:
        st.markdown(metric_html_2val(
            "TC Accuracy (Base ➔ Actual)",
            totals['fa_tc_base'], totals['fa_tc_adj'],
            "FA_TC", "FA_TC_adj",
            color1="gray", color2="#c62828"
        ), unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div style="background-color: #f9f9f9; padding: 15px; border-radius: 10px; text-align: center; border: 1px solid #e0e0e0; height: 100%;">
            <div style="font-size: 13px; color: #666; margin-bottom: 8px;">Incorrect Split Penalty</div>
            <div style="font-size: 24px; font-weight: bold; color: #c62828;">
                -{float(totals['avg_split_penalty']):.1f}%
            </div>
            <div style="font-size: 11px; color: #888; margin-top: 5px;">Difference between Planned and Actual</div>
        </div>
        """, unsafe_allow_html=True)

    # --- ДИАГНОСТИКА 1 ---
    with st.expander("🔍 Диагностика (TotError / 0-0 строки / кандидаты формул FA)", expanded=False):
        diag = totals.get('diagnostics', {})
        st.caption(
            f"Версия диагностики: `{diag.get('diag_version', 'unknown')}` | "
            f"subtract_reconciled: `{diag.get('subtract_reconciled', False)}`"
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("MAE diff_tc (текущий расчёт)", f"{totals.get('diff_tc', float('nan')):.2f} п.п.")
        with col_b:
            st.metric("MAE diff_ru", f"{totals.get('diff_ru', float('nan')):.2f} п.п.")

        st.markdown("---")
        st.markdown("#### 1. Проверка формулы `TotError = TotFcst - TotHist` на уровне ТЦ")
        check_diag = diag.get('check_diag', {}) or {}
        st.write("**Строк в df_tc:**", check_diag.get('rows_df_tc'))
        if 'error' in check_diag:
            st.error(check_diag['error'])
        else:
            st.write("**Пропуски (NaN) в TotError / TotFcst / TotHist:**", check_diag.get('nan_counts'))
            st.write("**Сколько NaN в check:**", check_diag.get('check_nan'))
            st.write("**Макс |check|:**", check_diag.get('check_max_abs'))
            st.write("**Доля строк с |check| < 0.01:**", check_diag.get('share_close_0_01'))
            st.write("**Describe check:**", check_diag.get('check_describe'))

        st.markdown("---")
        st.markdown("#### 2. Строки 0/0 (`TotFcst == 0` и `TotHist == 0`) на уровне ТЦ")
        zcol1, zcol2 = st.columns(2)
        with zcol1:
            st.metric("Всего строк 0/0 в df_tc", int(diag.get('zero_zero_total', 0)))
        with zcol2:
            st.metric("Доля от всех строк df_tc", f"{float(diag.get('zero_zero_share', 0.0)) * 100:.2f}%")

        zero_zero_top10 = diag.get('zero_zero_top10', pd.DataFrame())
        st.write("**Топ-10 SKU по количеству строк 0/0:**")
        if isinstance(zero_zero_top10, pd.DataFrame) and len(zero_zero_top10) > 0:
            st.dataframe(zero_zero_top10, width='stretch', hide_index=True)
        else:
            st.info("Строк 0/0 не найдено.")

        st.markdown("---")
        st.markdown("#### 3. Кандидаты формул FA vs FA_dashboard (MAE по всему портфелю)")
        st.caption("Чем меньше MAE у кандидата — тем ближе эта формула к корпоративному дашборду.")
        cand_df = diag.get('candidate_maes', pd.DataFrame())
        if isinstance(cand_df, pd.DataFrame) and len(cand_df) > 0:
            st.dataframe(cand_df, width='stretch', hide_index=True)
        else:
            st.info("Нет данных для сравнения (отсутствует FA_original / FA_dashboard).")

        st.markdown("---")
        st.markdown("#### 4. Топ-10 SKU с максимальным расхождением `FA_dashboard - FA_TC_adj` + альтернативные формулы")
        top_diff_table = diag.get('top_diff_table', pd.DataFrame())
        if isinstance(top_diff_table, pd.DataFrame) and len(top_diff_table) > 0:
            st.dataframe(top_diff_table, width='stretch', hide_index=True)
        else:
            st.info("Нет данных для сравнения.")

    # --- ГИПОТЕЗЫ И СЦЕНАРИИ ---
    with st.expander("🧪 Гипотезы и сценарии расхождения с FA_dashboard", expanded=False):
        diag = totals.get('diagnostics', {})

        st.markdown("#### Гипотезы (H1–H10)")
        st.caption("✅ OK — гипотеза не подтвердилась; ⚠️ Check — возможная причина; ℹ️ Info — справочно.")
        hyp_df = pd.DataFrame(diag.get('hypotheses', []))
        if len(hyp_df) > 0:
            st.dataframe(hyp_df, width='stretch', hide_index=True)
        else:
            st.info("Нет гипотез.")

        st.markdown("---")
        st.markdown("#### Сценарии пересчёта FA и MAE vs FA_dashboard")
        st.caption("`improvement` = base_mae − scenario_mae. Положительное значение — сценарий ближе к дашборду.")
        scen_df = pd.DataFrame(diag.get('scenarios', []))
        if len(scen_df) > 0:
            scen_df = scen_df.sort_values('mae', na_position='last')
            st.dataframe(scen_df, width='stretch', hide_index=True)

            valid = scen_df.dropna(subset=['mae'])
            if len(valid) > 0:
                best = valid.iloc[0]
                if best['mae'] < 1.0:
                    st.success(f"Лучший сценарий: {best['scenario']} с MAE = {best['mae']:.2f} п.п.")
                else:
                    st.warning(f"Лучший сценарий: {best['scenario']} с MAE = {best['mae']:.2f} п.п. (пока далеко от 0)")
        else:
            st.info("Нет сценариев.")

    # --- НОВЫЕ ГИПОТЕЗЫ ---
    with st.expander("🧪 Новые гипотезы: готовые колонки, AbsPctTotError, подмножества", expanded=False):
        diag = totals.get('diagnostics', {})

        st.markdown("#### H11–H15: проверка готовых колонок и альтернативных агрегаций")
        new_hyp = pd.DataFrame(diag.get('new_hypotheses', []))
        if len(new_hyp) > 0:
            st.dataframe(new_hyp, width='stretch', hide_index=True)

        st.markdown("---")
        st.markdown("#### H12–H13: FA_dashboard vs AbsPctTotError / FA_TC / FA_RU_adj")
        abs_pct = pd.DataFrame(diag.get('abs_pct_results', []))
        if len(abs_pct) > 0:
            st.dataframe(abs_pct.sort_values('MAE_vs_dashboard', na_position='last'), width='stretch', hide_index=True)
        else:
            st.info("Нет данных.")

        st.markdown("---")
        st.markdown("#### H14: FA по подмножествам строк")
        subsets = pd.DataFrame(diag.get('subset_results', []))
        if len(subsets) > 0:
            st.dataframe(subsets.sort_values('MAE_vs_dashboard', na_position='last'), width='stretch', hide_index=True)
        else:
            st.info("Нет данных.")

        st.markdown("---")
        st.markdown("#### H15: альтернативные знаменатели и bias-like")
        alt = pd.DataFrame(diag.get('alt_results', []))
        if len(alt) > 0:
            st.dataframe(alt.sort_values('MAE_vs_dashboard', na_position='last'), width='stretch', hide_index=True)
        else:
            st.info("Нет данных.")

    # --- MULTI-SELECT TABLE ---
    selected_skus = []
    if "df_selection" in st.session_state and st.session_state.df_selection:
        sel = st.session_state.df_selection
        if "selection" in sel and len(sel["selection"]["rows"]) > 0:
            row_indices = sel["selection"]["rows"]
            selected_skus = [
                filtered_df.iloc[idx]['*DmdUnit']
                for idx in row_indices
                if idx < len(filtered_df)
            ]

    # --- TABS ---
    tab1, tab2, tab3 = st.tabs([
        "🎯 Planned Projection (RU)",
        "📉 Full Journey (Triangles)",
        "🏋️ Dumbbells (Top-30)"
    ])

    with tab1:
        st.plotly_chart(
            create_ideal_chart(filtered_df, totals, selected_skus),
            width='stretch'
        )

    with tab2:
        st.plotly_chart(
            create_actual_chart(filtered_df, totals, selected_skus),
            width='stretch'
        )

    with tab3:
        dumbbell_df = df[
            (df['bias'] >= bias_range[0]) & (df['bias'] <= bias_range[1])
        ]
        st.plotly_chart(
            create_dumbbell_chart(dumbbell_df),
            width='stretch'
        )

    # --- TABLE ---
    st.markdown("### Data Details (Hold Ctrl/Cmd to select)")
    wanted_cols = [
        '*DmdUnit', 'art_name', 'FA_RU', 'FA_dashboard', 'FA_RU_adj',
        'FA_TC', 'FA_TC_adj', 'FA_wmape_hist', 'FA_simple_avg',
        'FVA_Planned', 'FVA_Actual', 'FcstOverride', 'Incorrect_Split',
        'bias', 'diff_tc', 'diff_ru', 'bias_adj'
    ]
    table_cols = [c for c in wanted_cols if c in filtered_df.columns]

    st.dataframe(
        filtered_df[table_cols],
        width='stretch',
        on_select="rerun",
        selection_mode="multi-row",
        hide_index=True,
        key="df_selection"
    )
else:
    st.info("👈 Please upload a file in the sidebar.")